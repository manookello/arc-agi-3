"""The agent's workspace: a scratch directory plus the local RPC that backs
`play.py`.

The agent is a process with a filesystem, not a prompt with a JSON schema. It
reads `board.txt`, keeps notes in `GUIDE.md` / `WORKING.md`, writes hypotheses
into `world_model.py`, computes over `evidence/` through `wmlib`, and touches the
world only by running `play.py`. That indirection is what makes the action count
trustworthy: there is no path from the workspace to the environment that does
not go through a scored action.
"""

import json
import logging
import secrets
import socket
import socketserver
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from .env import ActionRejected, EnvAdapter
from .observation import Observation, change_report, legend_text

logger = logging.getLogger("avo.workspace")

REPO_ROOT = Path(__file__).resolve().parents[2]

_PLAY_PY = '''"""Take one action in the environment.

    python play.py ACTION3
    python play.py ACTION6 <x> <y>        # x = column, y = row, both 0-63

Every call spends one scored action, RESET included. There is no dry run.
"""
import json
import socket
import sys
from pathlib import Path


def main() -> int:
    args = [a for a in sys.argv[1:] if a.strip()]
    if not args:
        print("usage: python play.py ACTION3   |   python play.py ACTION6 <x> <y>")
        return 2

    req = {"op": "act", "action": args[0]}
    if len(args) >= 3:
        try:
            req["x"], req["y"] = int(args[1]), int(args[2])
        except ValueError:
            print("x and y must be integers 0-63")
            return 2

    cfg = json.loads((Path(__file__).parent / ".avo_rpc.json").read_text(encoding="utf-8"))
    req["token"] = cfg["token"]

    with socket.create_connection(("127.0.0.1", cfg["port"]), timeout=cfg.get("timeout", 120)) as sock:
        sock.sendall((json.dumps(req) + "\\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk

    resp = json.loads(buf.decode("utf-8"))
    print(resp.get("text", ""))
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
'''

_WMLIB_SHIM = '''"""Read-only views over `evidence/`. See help(wmlib) after importing."""
import sys

sys.path.insert(0, {repo!r})

from agent.avo.wmlib import *  # noqa: F401,F403
from agent.avo.wmlib import Evidence, load, segment  # noqa: F401
'''

_WORLD_MODEL_SEED = '''"""Your executable hypothesis about how this world behaves.

The harness re-checks this file against every transition you have recorded, the
moment you save it, and writes the result to `report.md`. That check is free --
it costs no turn and no action -- so a wrong model is cheap and a vague one is
worthless. Make it specific enough to be wrong.

**This file is not documentation. It is the fastest way to play.** Once it
predicts accurately enough, the harness stops asking you what to do and searches
this model directly for a winning sequence, then executes it. Actions found that
way cost no thinking at all, so an accurate model buys you far more moves than
reasoning about them one at a time ever will. An inaccurate one costs nothing:
the harness simply keeps asking you instead.

Once it is fairly accurate, the harness also holds your own moves to it: each
`play.py` action is compared with what this file predicted, and the first miss
pauses play -- further actions are refused, unscored -- until you save a revision
that accounts for it. A wrong belief then costs one action, not a whole sequence.

Required -- these are what get verified:
    init_state(grid)                          -> state (any object you like)
    transition(state, action, x=None, y=None) -> state, or None to decline
    render(state)                             -> 64x64 grid of ints, or None

Optional -- these are what make the search possible. Without them the harness
cannot plan and will keep spending turns on you:
    outcome(state)   -> "win" | "lose" | "progress" | None
                        How to tell a good state from a bad one. Without this
                        there is nothing to search toward.
    actions(state)   -> ["ACTION1", ...] or [("ACTION6", x, y), ...]
                        Which moves are worth considering here. Narrow this and
                        the search goes far deeper for the same effort.
    heuristic(state) -> float, lower is better
                        Roughly how far this state is from winning.

**`outcome` and `heuristic` are the ones people skip, and skipping them is what
keeps the harness asking you for every action.** A model that predicts the board
perfectly but rates every state identically cannot be searched: there is nothing
to search *toward*, so it stays at the tier where you pay for each move. Even a
crude gradient -- "fewer of colour 4 left is better" -- turns an accurate model
into free actions. Write something falsifiable and fix it later.

Return None from `transition` or `render` for cases you do not claim to predict.
Declining lowers coverage but is not scored as wrong; guessing is.

`import wmlib` gives you the evidence *and* the primitives to build a transition
out of, so you are not writing grid loops by hand:

    move(grid, cells, "right")        -> (grid, cells)   lift, blank, restamp
    move_until_blocked(g, cells, d)   -> (grid, cells, steps)
    gravity(grid, cells, "down")      -> same, named for the usual case
    collides(grid, cells, d)          -> bool, and never against itself
    raycast(grid, r, c, "up")         -> {"r","c","value","distance"} or None
    objects(grid, value=4)            -> segmentation nodes, each with "cells"
    flood_fill / fill / paint / erase / translate / reflect / rotate / bbox

Everything is pure: boards are returned, never modified in place. Cells are
`(row, col)`. `objects(...)[i]["cells"]` feeds straight into `move` and
`collides`, and `["value"]` is the integer colour (`["color"]` is the display
character). stdlib only -- **no numpy**, the verifier runs this isolated.
"""

import wmlib


def init_state(grid):
    return [list(row) for row in grid]


def transition(state, action, x=None, y=None):
    # Predicts nothing yet, so coverage is 0 and nothing is scored as wrong.
    #
    # A worked shape, for when you know which object the actions move:
    #
    #     me = wmlib.objects(state, value=4)
    #     if not me or action not in ("ACTION1", "ACTION2", "ACTION3", "ACTION4"):
    #         return None
    #     d = {"ACTION1": "up", "ACTION2": "down",
    #          "ACTION3": "left", "ACTION4": "right"}[action]
    #     grid, _cells = wmlib.move(state, me[0]["cells"], d)
    #     return grid
    return None


def render(state):
    return state


def outcome(state):
    # Return "win" / "lose" / "progress" once you can tell those apart. Until
    # this discriminates between states, the harness cannot search this model
    # and you keep paying for every action. See the note above.
    return None
'''

_GUIDE_SEED = """# GUIDE

Durable understanding of this game. Survives level changes and deaths, so this
is where the rules go: what each action does, what ends a level, what carries
over. Keep it compact and revise it when evidence contradicts it.

(nothing established yet)
"""

_WORKING_SEED = """# WORKING

Scratchpad for the current level. Cleared when the level changes.
"""


@dataclass
class PlayRecord:
    """One scored action, as the harness saw it."""

    index: int
    action: str
    x: Optional[int] = None
    y: Optional[int] = None
    board_changed: bool = False
    level_completed: bool = False
    state: str = ""
    levels_completed: int = 0


class Workspace:
    """The scratch directory, and the evidence written into it."""

    def __init__(self, root: Path, game_id: str, world_model: bool = True) -> None:
        self.root = Path(root)
        self.game_id = game_id
        # Flag HUD-only changes in every diff the agent reads (AvoConfig.hud_note).
        self.hud_note = True
        self.evidence_dir = self.root / "evidence"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

        self._frame_count = 0
        self._transition_count = 0

        (self.root / "play.py").write_text(_PLAY_PY, encoding="utf-8")
        (self.root / "wmlib.py").write_text(
            _WMLIB_SHIM.format(repo=str(REPO_ROOT)), encoding="utf-8"
        )
        seeds = [("GUIDE.md", _GUIDE_SEED), ("WORKING.md", _WORKING_SEED)]
        # The `no_world_model` control gets no model stub and no report to read,
        # so it is not quietly nudged toward the mechanism it is meant to isolate.
        if world_model:
            seeds += [
                ("world_model.py", _WORLD_MODEL_SEED),
                ("report.md", "No world model checked yet.\n"),
            ]
        for name, seed in seeds:
            path = self.root / name
            if not path.exists():
                path.write_text(seed, encoding="utf-8")

    # -- paths ---------------------------------------------------------------

    @property
    def world_model(self) -> Path:
        return self.root / "world_model.py"

    @property
    def guide(self) -> Path:
        return self.root / "GUIDE.md"

    @property
    def working(self) -> Path:
        return self.root / "WORKING.md"

    @property
    def report(self) -> Path:
        return self.root / "report.md"

    def read(self, name: str, default: str = "") -> str:
        path = self.root / name
        return path.read_text(encoding="utf-8") if path.exists() else default

    def reset_working(self) -> None:
        """Volatile memory only. GUIDE.md, world_model.py and evidence/ survive."""
        self.working.write_text(_WORKING_SEED, encoding="utf-8")

    # -- observation surface -------------------------------------------------

    def publish(self, obs: Observation, prev_grid: Optional[list[list[int]]] = None) -> None:
        """Rewrite what the agent reads as 'now'."""
        (self.root / "board.txt").write_text(
            f"{obs.status_text()}\n{legend_text()}\n\n{obs.board_text()}\n",
            encoding="utf-8",
        )
        (self.root / "actions.txt").write_text(
            "\n".join(obs.valid_actions) + "\n", encoding="utf-8"
        )
        if prev_grid is not None:
            (self.root / "last_change.txt").write_text(
                change_report(prev_grid, obs.grid, self.hud_note)[0] + "\n", encoding="utf-8"
            )

    # -- evidence ------------------------------------------------------------

    def record_frame(
        self,
        obs: Observation,
        animation: Optional[Sequence[Sequence[Sequence[int]]]] = None,
    ) -> int:
        """Record one settled frame, and any animation keyframes that preceded it.

        Animation frames are written to a separate file rather than into
        `frames.jsonl`, because the indices in `frames.jsonl` are what
        `transitions.jsonl` and every world model are scored against -- inserting
        intermediate states there would silently renumber the whole store and
        invalidate every recorded transition.
        """
        idx = self._frame_count
        self._append(
            "frames.jsonl",
            {
                "i": idx,
                "action_count": obs.action_count,
                "state": obs.state,
                "levels_completed": obs.levels_completed,
                "win_levels": obs.win_levels,
                "valid_actions": obs.valid_actions,
                "grid": obs.grid,
            },
        )
        self._frame_count += 1
        for step, grid in enumerate(animation or ()):
            self._append(
                "animation.jsonl",
                {"frame": idx, "step": step, "action_count": obs.action_count, "grid": grid},
            )
        return idx

    def record_transition(
        self,
        before: int,
        after: int,
        action: str,
        x: Optional[int],
        y: Optional[int],
        obs: Observation,
    ) -> None:
        self._append(
            "transitions.jsonl",
            {
                "i": self._transition_count,
                "before": before,
                "after": after,
                "action": action,
                "x": x,
                "y": y,
                "board_changed": obs.board_changed,
                "level_completed": obs.level_completed,
                "state": obs.state,
            },
        )
        self._transition_count += 1

    def _append(self, name: str, obj: dict) -> None:
        with (self.evidence_dir / name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj) + "\n")


class PlayServer:
    """Serves `play.py` while the agent subprocess runs.

    Runs in a background thread because the harness is blocked waiting on the
    agent; a lock serializes environment access in case the agent ever fires two
    at once.
    """

    def __init__(
        self,
        env: EnvAdapter,
        workspace: Workspace,
        on_action: Optional[Callable[[Observation, PlayRecord], Optional[str]]] = None,
        budget: Optional[int] = None,
        gate: Optional[Callable[[str, Optional[int], Optional[int]], Optional[str]]] = None,
    ) -> None:
        self.env = env
        self.workspace = workspace
        self.on_action = on_action
        # Consulted before an action reaches the environment. A string refuses it
        # -- unscored, the environment never sees it -- and is shown to the agent.
        self.gate = gate
        self.budget = budget
        self.token = secrets.token_hex(16)
        self.records: list[PlayRecord] = []
        self.stop_reason: Optional[str] = None
        # Actions whose reported diff was flagged HUD-only (G1's mechanism check).
        self.hud_only_notes = 0

        self._lock = threading.Lock()
        self._server: Optional[socketserver.ThreadingTCPServer] = None
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle -----------------------------------------------------------

    def __enter__(self) -> "PlayServer":
        outer = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                raw = self.rfile.readline()
                if not raw:
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    self._reply({"ok": False, "text": f"bad request: {exc}"})
                    return
                if not secrets.compare_digest(str(req.get("token", "")), outer.token):
                    self._reply({"ok": False, "text": "bad token"})
                    return
                self._reply(outer._dispatch(req))

            def _reply(self, obj: dict) -> None:
                self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))

        self._server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        (self.workspace.root / ".avo_rpc.json").write_text(
            json.dumps({"port": port, "token": self.token, "timeout": 300}), encoding="utf-8"
        )
        logger.debug("play server listening on 127.0.0.1:%d", port)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # -- request handling ----------------------------------------------------

    def _dispatch(self, req: dict) -> dict:
        if req.get("op") != "act":
            return {"ok": False, "text": f"unknown op {req.get('op')!r}"}

        with self._lock:
            if self.stop_reason is not None:
                return {"ok": False, "text": f"stopped: {self.stop_reason}"}
            if self.budget is not None and self.env.action_count >= self.budget:
                self.stop_reason = "action budget exhausted"
                return {"ok": False, "text": "stopped: action budget exhausted"}

            action = str(req.get("action", "")).strip().upper()
            x, y = req.get("x"), req.get("y")
            refusal = self.gate(action, x, y) if self.gate else None
            if refusal:
                return {"ok": False, "text": f"refused: {refusal}"}
            prev_grid = self.env.observe().grid
            before_idx = self.workspace._frame_count - 1

            try:
                obs = self.env.act(action, x=x, y=y) if action == "ACTION6" else self.env.act(action)
            except ActionRejected as exc:
                # Not a scored action -- the environment never saw it.
                return {"ok": False, "text": f"rejected: {exc}"}

            after_idx = self.workspace.record_frame(obs, self.env.animation_grids())
            self.workspace.record_transition(before_idx, after_idx, action, x, y, obs)
            self.workspace.publish(obs, prev_grid=prev_grid)

            record = PlayRecord(
                index=len(self.records),
                action=action,
                x=x,
                y=y,
                board_changed=obs.board_changed,
                level_completed=obs.level_completed,
                state=obs.state,
                levels_completed=obs.levels_completed,
            )
            self.records.append(record)

            note = self.on_action(obs, record) if self.on_action else None

        change, hud_only = change_report(prev_grid, obs.grid, self.workspace.hud_note)
        self.hud_only_notes += int(hud_only)
        lines = [
            f"{action}{f'({x},{y})' if action == 'ACTION6' else ''} -> {obs.status_text()}",
            change,
        ]
        if obs.level_completed:
            lines.append("*** LEVEL COMPLETED ***")
        if note:
            lines.append(note)
        if self.stop_reason:
            lines.append(f"stopped: {self.stop_reason}")
        return {"ok": True, "text": "\n".join(lines)}

    def request_stop(self, reason: str) -> None:
        self.stop_reason = reason
