"""Lightweight isolated runner for analyzer Python tool calls."""
from __future__ import annotations

import inspect
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import textwrap
import time
from typing import Any, Callable

from inference.utils import segmentation as _segmentation
from inference.utils.grid_utils import ARC_COLOR_CHARS


_SANDBOX_BOOTSTRAP = textwrap.dedent(
    r"""
    import builtins
    import contextlib
    import io
    import json
    import os
    import sys
    import traceback

    try:
        import resource
    except ImportError:  # pragma: no cover
        resource = None

    COLOR_CHARS = ""

    __SEGMENTATION_SOURCE__

    HOST_STDOUT = sys.stdout

    SAFE_MODULES = {
        "bisect",
        "collections",
        "copy",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
    }
    SAFE_BUILTINS = {
        "abs",
        "all",
        "any",
        "ascii",
        "bin",
        "bool",
        "bytearray",
        "bytes",
        "callable",
        "chr",
        "complex",
        "dict",
        "dir",
        "divmod",
        "enumerate",
        "Exception",
        "filter",
        "float",
        "format",
        "frozenset",
        "getattr",
        "hasattr",
        "hash",
        "hex",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "oct",
        "ord",
        "pow",
        "print",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "TypeError",
        "type",
        "ValueError",
        "RuntimeError",
        "zip",
    }


    def _send(payload):
        HOST_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
        HOST_STDOUT.flush()


    def _recv():
        line = sys.stdin.readline()
        if not line:
            raise EOFError("sandbox input closed")
        return json.loads(line)


    class FrameView:
        def __init__(self, *, ascii, step, level, shape, grid):
            self.ascii = ascii
            self.step = step
            self.level = level
            self.shape = tuple(shape)
            self._grid = grid
            self._segmentation = None
            self._grid_tuple = None

        @property
        def grid(self):
            # The board as a tuple of tuples of ints.
            #
            # `ascii` is for reading a board; `grid` is for computing on one. A candidate
            # transition function cannot be written -- or checked by `backtest` -- without
            # numeric cell access. Cached: `backtest` walks this over every recorded
            # transition, so rebuilding it per access would dominate the 30 s tool limit.
            if self._grid_tuple is None:
                self._grid_tuple = tuple(
                    tuple(int(cell) for cell in row) for row in (self._grid or ())
                )
            return self._grid_tuple

        @property
        def segmentation(self):
            if self._segmentation is None:
                self._segmentation = segment_layer(self._grid, COLOR_CHARS)
            return self._segmentation

        def __str__(self):
            rows, cols = self.shape
            return f"AsciiFrameView(level={self.level}, step={self.step}, shape={rows}x{cols})"

        __repr__ = __str__


    class HistoryEntryView:
        def __init__(self, *, action, frame):
            self.action = action
            self.frame = frame

        def __str__(self):
            return f"AsciiHistoryEntryView(action={self.action!r}, frame={self.frame})"

        __repr__ = __str__


    class TransitionView:
        def __init__(self, *, action, before_frame, after_frame, result):
            self.action = action
            self.before_frame = before_frame
            self.after_frame = after_frame
            self.frame = after_frame
            self.result = dict(result) if isinstance(result, dict) else {}

        def __str__(self):
            return (
                "ActionTransitionView("
                f"action={self.action!r}, "
                f"before_frame={self.before_frame}, "
                f"after_frame={self.after_frame})"
            )

        __repr__ = __str__


    def _frame_from_payload(payload):
        if not isinstance(payload, dict):
            return None
        return FrameView(
            ascii=str(payload.get("ascii", "")),
            step=int(payload.get("step", 0)),
            level=int(payload.get("level", 0)),
            shape=payload.get("shape", [0, 0]),
            grid=payload.get("grid", []),
        )


    def _history_from_payload(payload):
        items = []
        for entry in payload or []:
            if not isinstance(entry, dict):
                continue
            items.append(
                HistoryEntryView(
                    action=str(entry.get("action", "")),
                    frame=_frame_from_payload(entry.get("frame")),
                )
            )
        return items


    def _transitions_from_history(history, last_action_result):
        transitions = []
        for index, entry in enumerate(history):
            action = str(getattr(entry, "action", "") or "").strip()
            if not action:
                continue
            before_frame = history[index - 1].frame if index > 0 else None
            transitions.append(
                TransitionView(
                    action=action,
                    before_frame=before_frame,
                    after_frame=entry.frame,
                    result={},
                )
            )
        if transitions and isinstance(last_action_result, dict):
            transitions[-1].result = dict(last_action_result)
        return transitions


    # Width of the border band ignored when comparing two boards. The timer/HUD strip lives in a
    # thin band along the edges and ticks on nearly every action, so a transition function that
    # had the gameplay exactly right would still "fail" on every single frame if the band counted.
    # MUST stay equal to solver.py's `_INTERIOR_BORDER`; `_test_backtest.py` asserts the two match.
    HUD_BORDER = 3


    def _interior(grid, border):
        rows = len(grid)
        cols = len(grid[0]) if rows else 0
        if rows <= 2 * border or cols <= 2 * border:
            return grid
        return tuple(row[border:cols - border] for row in grid[border:rows - border])


    def _coerce_grid(value):
        # Accept a FrameView, a tuple/list grid, or anything 2-D and int-able.
        if value is None:
            return None
        rows = getattr(value, "grid", None)
        if rows is not None:
            value = rows
        try:
            grid = tuple(tuple(int(cell) for cell in row) for row in value)
        except (TypeError, ValueError):
            return None
        return grid


    def _mask_hud(grid, border):
        # Zero the outer band INSTEAD OF cropping it. Cropping shifts every row/col index by
        # `border`, so the model's own coordinates -- which it reads off the ascii board and
        # off `segmentation` -- would silently disagree with ours. Zeroing kills the timer tick
        # without moving anything.
        rows = len(grid)
        cols = len(grid[0]) if rows else 0
        if rows <= 2 * border or cols <= 2 * border:
            return grid
        blank = (0,) * cols
        out = []
        for r, row in enumerate(grid):
            if r < border or r >= rows - border:
                out.append(blank)
            else:
                out.append((0,) * border + tuple(row[border:cols - border]) + (0,) * border)
        return tuple(out)


    def _ascii_from_grid(grid):
        # The masked frame needs its own ascii, or `.ascii` would still show the ticking HUD
        # while `.segmentation` and `.grid` no longer did -- the kind of quiet inconsistency
        # that makes a model distrust the whole tool.
        if not COLOR_CHARS:
            return ""
        width = len(COLOR_CHARS)
        return "\n".join(
            "".join(COLOR_CHARS[v] if 0 <= v < width else "?" for v in row)
            for row in grid
        )


    def _masked_frame(frame, border, cache):
        # Frames are reused across transitions (each is one action's `after` and the next one's
        # `before`), so build each masked view once per backtest call.
        if frame is None:
            return None
        key = id(frame)
        if key in cache:
            return cache[key]
        grid = _coerce_grid(frame)
        view = None
        if grid is not None:
            masked = _mask_hud(grid, border)
            view = FrameView(
                ascii=_ascii_from_grid(masked),
                step=getattr(frame, "step", 0),
                level=getattr(frame, "level", 0),
                shape=getattr(frame, "shape", (len(masked), len(masked[0]) if masked else 0)),
                grid=masked,
            )
        cache[key] = view
        return view


    def _state_key(value):
        # States have to be countable and comparable. Most will be hashable; fall back to repr
        # for a model that returns a list or a dict.
        try:
            hash(value)
            return value
        except TypeError:
            return repr(value)


    def _short(value, limit=140):
        text = repr(value)
        return text if len(text) <= limit else text[:limit] + "..."


    def backtest(encode, step, transitions=None, border=HUD_BORDER, max_diffs=8):
        '''Check a candidate world model against everything actually recorded. Costs no actions.

        encode(frame) -> state       your compact abstraction of the board. `frame` is a normal
                                     frame view: `.segmentation`, `.ascii`, `.grid`, `.shape`,
                                     `.level`, `.step`. Pass None to mean "the whole board".
        step(state, action) -> state how you think that state changes.

        For every recorded (before, action, after) this checks
            step(encode(before), action) == encode(after)
        The frame handed to `encode` is full size with the outer HUD/timer band zeroed, so your
        row/col coordinates are unchanged and the ticking timer is not an object any more.

        Returns a compact dict, never a grid:
          n, exact, accuracy, errors, distinct_states, changed_fraction, verdict, why,
          first_mismatch, first_error

        `verdict` is the part that matters, because accuracy alone is trivially gameable:
          degenerate  encode collapses everything to <=2 states -- accuracy 1.0 means nothing
          blind       encode barely moves when actions do -- it is not tracking the dynamics
          inaccurate  it discriminates, but `step` is wrong too often
          usable      accuracy >= 0.95, discriminating and responsive. Plan inside this one.
        '''
        # `main()` rebinds this name to a closure that defaults `transitions` to the live
        # `runtime_globals["transitions"]`; module scope cannot see that dict.
        if transitions is None:
            transitions = ()
        if not callable(step):
            raise TypeError("backtest(encode, step): step must be callable as step(state, action)")
        if encode is not None and not callable(encode):
            raise TypeError("backtest(encode, step): encode must be callable as encode(grid), "
                            "or None for the whole board")

        n = exact = errors = changed = 0
        first_mismatch = None
        first_error = None
        seen_states = set()
        mask_cache = {}

        for index, transition in enumerate(transitions):
            before_frame = getattr(transition, "before_frame", None)
            after_frame = getattr(transition, "after_frame", None)
            before_grid = _coerce_grid(before_frame)
            after_grid = _coerce_grid(after_frame)
            if before_grid is None or after_grid is None:
                continue
            # Skip the action that CLEARED a level. `history_entries` is append-only for the
            # whole game, so it spans level boundaries -- and the board is rebuilt on a level
            # change, so that one transition can never be reproduced by a within-level rule.
            # Left in, it would be a permanent mismatch and `accuracy` could never reach 1.0,
            # which is the exact condition the model is told to iterate towards.
            before_level = getattr(before_frame, "level", None)
            after_level = getattr(after_frame, "level", None)
            if before_level is not None and after_level is not None and before_level != after_level:
                continue

            action_name = str(getattr(transition, "action", "") or "")
            view_before = _masked_frame(before_frame, border, mask_cache)
            view_after = _masked_frame(after_frame, border, mask_cache)
            if view_before is None or view_after is None:
                continue
            n += 1

            try:
                state_before = view_before.grid if encode is None else encode(view_before)
                state_after = view_after.grid if encode is None else encode(view_after)
            except Exception as exc:
                errors += 1
                if first_error is None:
                    first_error = "encode failed at step %d (%s): %s" % (
                        index, action_name, _sanitize_exception(exc))
                continue

            key_before, key_after = _state_key(state_before), _state_key(state_after)
            seen_states.add(key_before)
            seen_states.add(key_after)
            if key_before != key_after:
                changed += 1

            try:
                predicted = step(state_before, action_name)
            except Exception as exc:
                errors += 1
                if first_error is None:
                    first_error = "step failed at %d (%s): %s" % (
                        index, action_name, _sanitize_exception(exc))
                continue

            if _state_key(predicted) == key_after:
                exact += 1
                continue
            if first_mismatch is not None:
                continue

            entry = {
                "index": index,
                "action": action_name,
                "state_before": _short(state_before),
                "predicted": _short(predicted),
                "actual": _short(state_after),
            }
            # When the states ARE same-shaped grids, name the differing cells too -- that is
            # far more actionable than two truncated reprs.
            pred_grid = _coerce_grid(predicted)
            want_grid = _coerce_grid(state_after)
            if (pred_grid is not None and want_grid is not None and pred_grid
                    and len(pred_grid) == len(want_grid)
                    and len(pred_grid[0]) == len(want_grid[0])):
                diffs = [
                    {"row": r, "col": c, "predicted": pred_grid[r][c], "actual": want_grid[r][c]}
                    for r in range(len(want_grid))
                    for c in range(len(want_grid[0]))
                    if pred_grid[r][c] != want_grid[r][c]
                ]
                entry["diff_cells"] = len(diffs)
                entry["diffs"] = diffs[:max_diffs]
            first_mismatch = entry

        accuracy = (exact / n) if n else 0.0
        changed_fraction = (changed / n) if n else 0.0
        distinct = len(seen_states)

        if not n:
            verdict, why = "no_data", "no comparable transitions recorded yet"
        elif distinct <= 2:
            verdict, why = ("degenerate",
                            "encode produced only %d distinct state(s); it is not describing the "
                            "board, so accuracy is meaningless" % distinct)
        elif changed_fraction < 0.2:
            verdict, why = ("blind",
                            "encode changed on only %.0f%% of transitions; it is not tracking "
                            "what the actions do" % (changed_fraction * 100))
        elif accuracy < 0.95:
            verdict, why = ("inaccurate",
                            "encode discriminates but step is wrong on %d of %d transitions"
                            % (n - exact, n))
        else:
            verdict, why = "usable", "discriminating, responsive and accurate -- plan inside it"

        return {
            "n": n,
            "exact": exact,
            "accuracy": accuracy,
            "errors": errors,
            "distinct_states": distinct,
            "changed_fraction": changed_fraction,
            "verdict": verdict,
            "why": why,
            "first_mismatch": first_mismatch,
            "first_error": first_error,
        }


    def _json_safe(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(key): _json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [_json_safe(item) for item in value]
        return str(value)


    def _sanitize_exception(exc):
        extracted = traceback.extract_tb(exc.__traceback__)
        user_frames = [frame for frame in extracted if frame.filename == "<python_tool>"]
        lines = ["Traceback (most recent call last):"]
        for frame in user_frames or extracted[-1:]:
            lines.append(f'  File "<python_tool>", line {frame.lineno}, in {frame.name}')
        lines.append(f"{exc.__class__.__name__}: {exc}")
        return "\n".join(lines)


    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name or "").split(".", 1)[0]
        if root not in SAFE_MODULES:
            raise ImportError(f"Module '{name}' is not allowed in the sandbox.")
        return builtins.__import__(name, globals, locals, fromlist, level)


    def _set_limits(timeout_seconds):
        if resource is None:
            return
        cpu_limit = max(1, int(timeout_seconds)) + 1
        for limit, value in (
            (getattr(resource, "RLIMIT_CPU", None), cpu_limit),
            (getattr(resource, "RLIMIT_FSIZE", None), 1_000_000),
            (getattr(resource, "RLIMIT_NOFILE", None), 32),
        ):
            if limit is None:
                continue
            try:
                resource.setrlimit(limit, (value, value))
            except (OSError, ValueError):
                pass


    def _normalize_actions(actions):
        if isinstance(actions, str):
            items = [actions]
        elif isinstance(actions, dict):
            items = [actions]
        elif isinstance(actions, (list, tuple)):
            items = list(actions)
        else:
            raise TypeError(
                "action(actions) expects a string, an action object, or a list of action strings/objects."
            )
        if not items:
            raise ValueError("action(actions) requires at least one action.")

        normalized = []
        for index, item in enumerate(items, start=1):
            if isinstance(item, str):
                action_name = item.strip()
                if not action_name:
                    raise ValueError(f"Action {index} is empty.")
                normalized.append({"action": action_name})
                continue
            if isinstance(item, dict):
                action_name = str(item.get("action", "")).strip()
                if not action_name:
                    raise ValueError(f"Action {index} is missing an `action` field.")
                entry = {"action": action_name}
                if action_name.upper() == "MOUSE" and ("x" in item or "y" in item):
                    raise ValueError(
                        f"Action {index} uses legacy MOUSE x/y fields; use row and col."
                    )
                if "row" in item:
                    entry["row"] = item.get("row")
                if "col" in item:
                    entry["col"] = item.get("col")
                normalized.append(entry)
                continue
            raise TypeError(f"Action {index} must be a string or a dict.")
        return normalized


    def main():
        initial = _recv()
        global COLOR_CHARS
        COLOR_CHARS = str(initial.get("color_chars") or "")
        timeout_seconds = max(1, int(initial.get("timeout_seconds", 30)))
        sandbox_cwd = str(initial.get("sandbox_cwd", "")).strip()
        if sandbox_cwd:
            os.chdir(sandbox_cwd)
        _set_limits(timeout_seconds)

        action_results = []
        stdout = io.StringIO()
        runtime_globals = {
            "__builtins__": {
                name: getattr(builtins, name)
                for name in SAFE_BUILTINS
            },
            "result": None,
        }
        runtime_globals["__builtins__"]["__import__"] = _safe_import

        def _refresh_state(state_payload):
            current_frame = _frame_from_payload(state_payload.get("current_frame"))
            history = _history_from_payload(state_payload.get("history"))
            last_action_result = state_payload.get("last_action_result")
            action_result = (
                dict(last_action_result) if isinstance(last_action_result, dict) else {}
            )
            transitions = _transitions_from_history(history, action_result)
            last_transition = transitions[-1] if transitions else None

            runtime_globals["current_frame"] = current_frame
            runtime_globals["latest_frame"] = current_frame
            runtime_globals["history"] = history
            runtime_globals["transitions"] = transitions
            runtime_globals["last_transition"] = last_transition
            runtime_globals["previous_frame"] = (
                last_transition.before_frame if last_transition is not None else None
            )
            runtime_globals["last_action_frame"] = (
                last_transition.after_frame if last_transition is not None else None
            )
            runtime_globals["last_action"] = last_transition.action if last_transition is not None else None
            runtime_globals["valid_actions"] = [str(item) for item in state_payload.get("valid_actions", [])]
            runtime_globals["last_action_result"] = action_result

        def action(actions):
            normalized_actions = _normalize_actions(actions)
            _send({"type": "action", "actions": normalized_actions})
            reply = _recv()
            if reply.get("type") == "action_error":
                raise RuntimeError(str(reply.get("error", "action failed")))
            if reply.get("type") != "action_result":
                raise RuntimeError("Invalid action response from sandbox host.")
            action_result = reply.get("action_result") or {}
            action_results.append(action_result)
            _refresh_state(reply.get("state") or {})
            return action_result

        def _backtest(encode, step, transitions=None, border=HUD_BORDER, max_diffs=8):
            # Default to the CURRENT transitions rather than a snapshot: `action(...)` calls
            # `_refresh_state` mid-snippet, so a model that acts and then re-checks its world
            # model in the same tool call must see the action it just took.
            if transitions is None:
                transitions = runtime_globals.get("transitions") or ()
            return backtest(encode, step, transitions, border, max_diffs)

        runtime_globals["action"] = action
        runtime_globals["backtest"] = _backtest
        _refresh_state(initial.get("state") or {})

        try:
            compiled = compile(str(initial.get("code", "")), "<python_tool>", "exec")
            with contextlib.redirect_stdout(stdout):
                exec(compiled, runtime_globals, runtime_globals)
            _send(
                {
                    "type": "final",
                    "stdout": stdout.getvalue(),
                    "result": _json_safe(runtime_globals.get("result")),
                    "action_results": _json_safe(action_results),
                }
            )
        except Exception as exc:
            _send(
                {
                    "type": "error",
                    "error": _sanitize_exception(exc),
                    "stdout": stdout.getvalue(),
                    "action_results": _json_safe(action_results),
                }
            )


    if __name__ == "__main__":
        main()
    """
).replace("__SEGMENTATION_SOURCE__\n", inspect.getsource(_segmentation))


def _sanitize_host_error_text(text: str) -> str:
    if not str(text or "").strip():
        return "Sandbox process exited unexpectedly."
    return "Sandbox process exited unexpectedly."


def _sandbox_env() -> dict[str, str]:
    return {
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "PATH": os.environ.get("PATH", ""),
    }


def _send_json_line(handle: Any, payload: dict[str, Any]) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    handle.flush()


def _kill_process_group(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        try:
            process.kill()
        except OSError:
            pass


def _wait_for_process_exit(process: subprocess.Popen[str], *, timeout: float = 1.0) -> None:
    try:
        process.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        _kill_process_group(process)
    except OSError:
        return

    try:
        process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        pass


def run_sandboxed_python(
    *,
    code: str,
    timeout_seconds: int,
    initial_state: dict[str, Any],
    action_handler: Callable[[list[dict[str, Any]]], dict[str, Any]],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rgb_python_tool_") as sandbox_dir:
        host_action_results: list[dict[str, Any]] = []
        try:
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _SANDBOX_BOOTSTRAP],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=sandbox_dir,
                env=_sandbox_env(),
                start_new_session=True,
            )
        except OSError:
            return {
                "error": "Sandbox process could not start.",
                "stdout": "",
                "action_results": [],
            }
        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stderr is not None

        stdout_queue: queue.Queue[str | None] = queue.Queue()

        def _stdout_reader() -> None:
            for raw_line in process.stdout:
                stdout_queue.put(raw_line)
            stdout_queue.put(None)

        threading.Thread(target=_stdout_reader, daemon=True).start()

        _send_json_line(
            process.stdin,
            {
                "code": code,
                "timeout_seconds": timeout_seconds,
                "sandbox_cwd": sandbox_dir,
                "state": initial_state,
                "color_chars": ARC_COLOR_CHARS,
            },
        )

        deadline = time.monotonic() + max(1, int(timeout_seconds))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_group(process)
                _wait_for_process_exit(process)
                return {
                    "error": f"Tool timed out after {timeout_seconds}s",
                    "stdout": "",
                    "action_results": list(host_action_results),
                }

            try:
                line = stdout_queue.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                stderr = process.stderr.read()
                _wait_for_process_exit(process)
                return {
                    "error": _sanitize_host_error_text(stderr),
                    "stdout": "",
                    "action_results": list(host_action_results),
                }

            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                stderr = process.stderr.read()
                _kill_process_group(process)
                _wait_for_process_exit(process)
                return {
                    "error": "Sandbox process returned an invalid response.",
                    "stdout": "",
                    "action_results": list(host_action_results),
                }

            msg_type = str(message.get("type", "")).strip()
            if msg_type == "action":
                try:
                    action_result_payload = action_handler(list(message.get("actions") or []))
                except Exception:  # noqa: BLE001
                    _send_json_line(
                        process.stdin,
                        {
                            "type": "action_error",
                            "error": "action failed in sandbox host.",
                        },
                    )
                    continue
                raw_action_result = action_result_payload.get("action_result") or {}
                if isinstance(raw_action_result, dict):
                    host_action_results.append(dict(raw_action_result))
                _send_json_line(
                    process.stdin,
                    {
                        "type": "action_result",
                        "action_result": raw_action_result,
                        "state": action_result_payload.get("state") or {},
                    },
                )
                continue

            if msg_type in {"final", "error"}:
                _wait_for_process_exit(process)
                return {
                    "stdout": str(message.get("stdout", "") or ""),
                    "result": message.get("result"),
                    "error": str(message.get("error", "") or ""),
                    "action_results": list(message.get("action_results") or host_action_results),
                }

            _wait_for_process_exit(process)
            return {
                "error": "Sandbox process returned an unknown message type.",
                "stdout": "",
                "action_results": list(host_action_results),
            }
