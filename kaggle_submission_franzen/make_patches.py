"""Generate the lever patches in patches/ from their sources in levers/.

    python kaggle_submission_franzen/make_patches.py

A lever patch is a git diff against the tree AFTER Franzen's patch (that is where it is applied, in cell 4),
so its context lines come from his patched files. This script rebuilds those files by `git apply`-ing his
patch onto a temporary copy of notebooks/taaf-source-stock (byte-identical to the bundle Kaggle mounts), then
diffs. _local_validate.py fails if a committed patch differs from what this produces. Edit levers/, never
patches/.
"""
from __future__ import annotations

import difflib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_notebook as bn  # noqa: E402

STOCK_SRC = bn.REPO_ROOT / "notebooks" / "taaf-source-stock" / "src"
MINGIT = Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\MinGit\cmd\git.exe"))

LEVERS_HOOK = (
    "\n"
    "\n"
    "# kaggle_submission_franzen levers: each is inert unless its switch is on. Both wrap the trimmer, so the\n"
    "# order matters: compaction installs first (innermost) and solved-level memory last, so the pin is spliced\n"
    "# into the system prompt after the history has been compacted and drained.\n"
    "# lever `lean` drops the standing tool rules from every opener after a game's first; it installs first, so it is\n"
    "# the innermost opener wrapper and the lines other levers append are never candidates\n"
    'if _get_env_bool("ARC3_LEAN_OPENERS", False):\n'
    "    from inference.agent.lean_prompts import install as _install_lean_prompts\n"
    "\n"
    "    _install_lean_prompts(ToolAgent, log)\n"
    'if _get_env_bool("ARC3_EVICTION_COMPACTION", False):\n'
    "    from inference.agent.compaction import install as _install_compaction\n"
    "\n"
    "    _install_compaction(ToolAgent, log)\n"
    'if _get_env_bool("ARC3_SOLVED_LEVEL_MEMORY", False):\n'
    "    from inference.agent.solved_levels import install as _install_solved_levels\n"
    "\n"
    "    _install_solved_levels(ToolAgent, log)\n"
    "# lever `schedidx` reprices the stream gate's waiting games; it touches no prompt and no history\n"
    'if _get_env_bool("ARC3_PRIORITY_INDEX", False):\n'
    "    from inference.agent.priority_index import install as _install_priority_index\n"
    "\n"
    "    _install_priority_index(_PriorityGate, log)\n"
    "# lever `brief` appends one line to the END of an opener (outermost, after solved-level memory's ask); lever\n"
    "# `checkplan` describes its sandbox helpers in the system prompt when an agent is built, before any request\n"
    'if _get_env_bool("ARC3_BRIEF_TURNS", False):\n'
    "    from inference.agent.plan_tools import install_brief as _install_brief\n"
    "\n"
    "    _install_brief(ToolAgent, log)\n"
    'if _get_env_bool("ARC3_CHECKED_PLANS", False):\n'
    "    from inference.agent.plan_tools import install_checkplan_prompt as _install_checkplan_prompt\n"
    "\n"
    "    _install_checkplan_prompt(ToolAgent, log)\n"
    "# lever `rawhist` stores the model's own reply text in history, not the normalized copy (prefix cache)\n"
    'if _get_env_bool("ARC3_RAW_HISTORY", False):\n'
    "    from inference.agent.raw_history import install as _install_raw_history\n"
    "\n"
    "    _install_raw_history(ToolAgent, log)\n"
    "# lever `retro` (Retrodict's framework): true prompt lines, its method and per-opener notes, outermost so its\n"
    "# lines end the opener; the sandbox and solver halves are patches/retro.patch\n"
    'if _get_env_bool("ARC3_RETRO", False):\n'
    "    from inference.agent.retro import install as _install_retro\n"
    "\n"
    "    _install_retro(ToolAgent, log)\n"
    "# lever `keepdata`: the system-prompt line and the per-level pool; the sandbox and its plumbing are\n"
    "# patches/keepdata.patch\n"
    'if _get_env_bool("ARC3_KEEP_DATA", False):\n'
    "    from inference.agent.keep_data import install as _install_keep_data\n"
    "\n"
    "    _install_keep_data(ToolAgent, log)\n"
)

# Lever `truthfix`: two python-tool failures the failure census found (kaggle_submission_franzen/tool_errors.py
# over 8 games' request logs). Both edits land inside the sandbox bootstrap -- a raw, dedented string run in an
# isolated child whose environment carries no ARC3_* switch -- so this lever is its own patch, not an env flag.
SANDBOX = "ARC3-Inference/inference/agent/python_tool_sandbox.py"
NAMEERROR_ANCHOR = '        lines.append(f"{exc.__class__.__name__}: {exc}")\n        return "\\n".join(lines)\n'
NAMEERROR_NOTE = (
    '        lines.append(f"{exc.__class__.__name__}: {exc}")\n'
    "        if type(exc) is NameError:\n"
    "            # kaggle_submission_franzen lever `truthfix`: ~40% of the python-tool errors in our runs were a\n"
    "            # NameError for a variable or import made in an EARLIER call (`cur`, `start`, `ink`, defaultdict).\n"
    "            # Only functions are retained, and the error is where the model needs to hear that.\n"
    "            lines.append(\n"
    '                "Note: every python call starts with a fresh namespace. Only your retained functions (and "\n'
    '                "the imports they use) carry over between calls; variables and imports from earlier calls "\n'
    '                "do not exist here, so recompute or re-import them in this snippet."\n'
    "            )\n"
    '        return "\\n".join(lines)\n'
)
LAZY_ANCHOR = '            runtime_globals["last_animation_timeline"] = _LazyAnimation("timeline", {})\n'
LAZY_JSON = (
    LAZY_ANCHOR
    + "            # kaggle_submission_franzen lever `truthfix`: json.dumps(last_animation_timeline) raised\n"
    "            # \"Object of type _LazyAnimation is not JSON serializable\" (franzen_baseline_eval_v1, dc22). The\n"
    "            # proxy now encodes as the plain data it stands for.\n"
    "            _json_default_base = json.JSONEncoder.default\n"
    "\n"
    "            def _lazy_json_default(self, obj, _base=_json_default_base):\n"
    "                if isinstance(obj, _LazyAnimation):\n"
    "                    return obj._get()\n"
    "                return _base(self, obj)\n"
    "\n"
    "            json.JSONEncoder.default = _lazy_json_default\n"
)

# Lever `assay`: assay(step) plus the stuck-level plan gate, inside the sandbox bootstrap (like truthfix, no env
# switch reaches the child, so the patch is the switch). The code lives in levers/assay_sandbox.snippet, already at
# the bootstrap's 8-space indentation, and replaces the line that publishes action() so it can wrap it.
ASSAY_ANCHOR = '        runtime_globals["action"] = action\n'
# the bootstrap's final handler names each BaseException refusal; without these two the child dies on them and the
# model gets "Sandbox process exited unexpectedly" instead of the gate's message
ASSAY_HANDLER_ANCHOR = "            TerminalStateActionError,\n            Exception,\n        ) as exc:\n"
ASSAY_HANDLER = ("            TerminalStateActionError,\n            AssayGateError,\n            PlanDeviationError,\n"
                 "            Exception,\n        ) as exc:\n")

# Lever `retro` (2026-10-15): Retrodict's framework. The sandbox half (levers/retro_sandbox.snippet at the anchor
# assay and checkplan use, so the three are exclusive) wraps action() and adds the helpers; action dicts carry
# `expect` / `expect_level` through the bootstrap's normalizer; the solver checks each prediction after its action
# and stops the batch at the first that fails. The agent half is levers/retro.py, in levers.patch.
RETRO_NORMALIZE_ANCHOR = (
    '                if "col" in item:\n'
    '                    entry["col"] = item.get("col")\n'
    "                normalized.append(entry)\n"
)
RETRO_NORMALIZE = (
    '                if "col" in item:\n'
    '                    entry["col"] = item.get("col")\n'
    "                # kaggle_submission_franzen lever `retro`: the action's prediction rides along to the host, which\n"
    "                # checks it after the action and stops the batch at the first wrong one (Retrodict's `expect`)\n"
    '                if item.get("expect") is not None:\n'
    '                    raw_expect = item.get("expect")\n'
    "                    if isinstance(raw_expect, dict):\n"
    "                        raw_expect = [[key[0], key[1], value] for key, value in raw_expect.items()]\n"
    "                    elif (isinstance(raw_expect, (list, tuple)) and len(raw_expect) == 3\n"
    "                          and not isinstance(raw_expect[0], (list, tuple))):\n"
    "                        raw_expect = [raw_expect]\n"
    "                    if not isinstance(raw_expect, (list, tuple)):\n"
    "                        raise ValueError(\n"
    "                            f\"Action {index}: `expect` must be a list of [row, col, 'letter'] triples.\"\n"
    "                        )\n"
    "                    cells = []\n"
    "                    for cell in raw_expect:\n"
    "                        try:\n"
    "                            row, col, value = cell\n"
    "                            row, col = int(row), int(col)\n"
    "                        except (TypeError, ValueError):\n"
    "                            raise ValueError(\n"
    "                                f\"Action {index}: each `expect` entry must be [row, col, 'letter'], got {cell!r}.\"\n"
    "                            )\n"
    "                        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(COLOR_CHARS):\n"
    "                            value = COLOR_CHARS[value]\n"
    "                        value = str(value)\n"
    "                        if len(value) != 1 or (COLOR_CHARS and value not in COLOR_CHARS):\n"
    "                            raise ValueError(\n"
    "                                f\"Action {index}: `expect` colour {value!r} is not one of the board letters \"\n"
    "                                f\"{COLOR_CHARS}.\"\n"
    "                            )\n"
    "                        if not (0 <= row < 64 and 0 <= col < 64):\n"
    "                            raise ValueError(f\"Action {index}: `expect` cell ({row}, {col}) is off the board.\")\n"
    "                        cells.append([row, col, value])\n"
    '                    entry["expect"] = cells\n'
    '                if item.get("expect_level") is not None:\n'
    "                    try:\n"
    '                        entry["expect_level"] = int(item.get("expect_level"))\n'
    "                    except (TypeError, ValueError):\n"
    "                        raise ValueError(f\"Action {index}: `expect_level` must be an integer level number.\")\n"
    "                normalized.append(entry)\n"
)
RETRO_HANDLER = ("            TerminalStateActionError,\n            PredictionMismatchError,\n"
                 "            Exception,\n        ) as exc:\n")
SOLVER = "ARC3-Inference/inference/framework/solver.py"
RETRO_PARSE_ANCHOR = (
    "        requested_actions, error = self._normalize_actions(arguments)\n"
    "        if error is not None or requested_actions is None:\n"
    '            return self._error_payload(error or "Could not parse action request.")\n'
)
RETRO_PARSE = RETRO_PARSE_ANCHOR + (
    "        # kaggle_submission_franzen lever `retro`: Retrodict's per-action predictions. None unless an action of\n"
    "        # this batch carries `expect` / `expect_level`, so every other batch takes exactly the path it took before.\n"
    "        from inference.agent import retro as _retro\n"
    "\n"
    '        retro_game = Path(self.state_path).name if getattr(self, "state_path", None) else None\n'
    "        retro_expects, error = _retro.expects_of(arguments)\n"
    "        if error is not None:\n"
    "            return self._error_payload(error)\n"
    "        if retro_expects is not None:\n"
    "            _retro.note_batch(retro_game)\n"
    "        retro_misses: list[str] = []\n"
)
RETRO_CHECK_ANCHOR = (
    '            if payload.get("level_completed"):\n'
    '                stop_reason = "level_completed"\n'
    "                break\n"
)
RETRO_CHECK = RETRO_CHECK_ANCHOR + (
    "            # lever `retro`: a terminal result above already ended the batch; otherwise the action's prediction is\n"
    "            # checked against the board it produced, and the first that fails stops the batch\n"
    "            if retro_expects is not None and retro_expects[batch_index - 1] is not None:\n"
    "                retro_misses = _retro.check(\n"
    "                    _grid_from_state(self.game.current_state), _level_number(self.game),\n"
    "                    retro_expects[batch_index - 1], retro_game,\n"
    "                )\n"
    "                if retro_misses:\n"
    '                    stop_reason = "prediction_mismatch"\n'
    "                    break\n"
)
RETRO_DETAIL_ANCHOR = "        self.write_viewer_payload()\n        return final_payload\n"
RETRO_DETAIL = (
    '        if stop_reason == "prediction_mismatch":\n'
    "            # lever `retro`: the sandbox raises PredictionMismatchError with this text\n"
    '            final_payload["prediction_mismatch"] = list(retro_misses)\n'
    '            final_payload["stop_detail"] = _retro.mismatch_detail(\n'
    '                len(executed_payloads), batch_size, final_payload["executed_actions"][-1], retro_misses,\n'
    "                requested_displays[len(executed_payloads):],\n"
    "            )\n"
) + RETRO_DETAIL_ANCHOR

# Lever `keepdata` (2026-10-17): typed-in literal data carries over between python calls. The sandbox restores the pool
# before the retained functions and collects it after the snippet (levers/keepdata_*.snippet); the host passes it in
# and out (python_tool_sandbox.run_sandboxed_python) and the agent keeps it per level (levers/keep_data.py, which does
# nothing unless ARC3_KEEP_DATA is on). No anchor overlaps truthfix's or retro's.
KEEPDATA_RESTORE_ANCHOR = ('        _kept_pool = {}\n        _retention_rejected = []\n'
                           '        _available_names = set(runtime_globals) | set(runtime_globals["__builtins__"])\n')
KEEPDATA_COLLECT_ANCHOR = ("        def _collect_retention_payload():\n            if not _persistence_enabled:\n"
                           "                return {}\n")
KEEPDATA_SIGNATURE_ANCHOR = "    repair_hints: bool = False,\n) -> dict[str, Any]:\n"
KEEPDATA_SIGNATURE = ("    repair_hints: bool = False,\n"
                      "    kept_data: dict[str, str] | None = None,\n"
                      ") -> dict[str, Any]:\n")
KEEPDATA_SEND_ANCHOR = '                "kept_functions": list(kept_functions or []),\n'
KEEPDATA_SEND = (KEEPDATA_SEND_ANCHOR
                 + "                # kaggle_submission_franzen lever `keepdata`: the literal data earlier calls kept\n"
                 '                "kept_data": [[name, text] for name, text in (kept_data or {}).items()],\n'
                 '                "kept_data_enabled": kept_data is not None,\n')
KEEPDATA_RETURN_ANCHOR = '                    "keepable_functions": list(message.get("keepable_functions") or []),\n'
KEEPDATA_RETURN = (KEEPDATA_RETURN_ANCHOR
                   + "                    # kaggle_submission_franzen lever `keepdata`: the sandbox's pool, absent when it kept none\n"
                   '                    **({key: message.get(key) for key in ("kept_data", "kept_data_changed", "kept_data_dropped")}\n'
                   '                       if message.get("kept_data") is not None else {}),\n')
AGENT = "ARC3-Inference/inference/agent/tool_agent.py"
KEEPDATA_RUN_ANCHOR = "        sandbox_result = run_sandboxed_python(\n"
KEEPDATA_RUN = ("        # kaggle_submission_franzen lever `keepdata`: hand the sandbox the data earlier calls kept (None when off)\n"
                "        from inference.agent import keep_data as _keep_data\n"
                "\n" + KEEPDATA_RUN_ANCHOR)
KEEPDATA_ARG_ANCHOR = "            kept_functions=self._retained_sources(),\n"
KEEPDATA_ARG = KEEPDATA_ARG_ANCHOR + "            kept_data=_keep_data.restore(self),\n"
KEEPDATA_RECORD_ANCHOR = "        self._record_retained_functions(sandbox_result, payload)\n"
KEEPDATA_RECORD = KEEPDATA_RECORD_ANCHOR + "        _keep_data.record(self, sandbox_result, payload)\n"
KEEPDATA_CONTEXT_ANCHOR = "        user_prompt += self._retained_function_context()\n"
KEEPDATA_CONTEXT = (KEEPDATA_CONTEXT_ANCHOR
                    + "        # kaggle_submission_franzen lever `keepdata`: name the data the next python call restores\n"
                    "        from inference.agent import keep_data as _keep_data\n"
                    "\n"
                    "        user_prompt += _keep_data.context(self)\n")

# patch file -> {"new": {tree path: source under this dir}, "append": {tree path: text},
#                "replace": {tree path: [(anchor, replacement), ...]}}  (each anchor must occur exactly once)
PATCHES: dict[str, dict] = {
    "levers.patch": {
        "new": {"ARC3-Inference/inference/agent/solved_levels.py": "levers/solved_levels.py",
                "ARC3-Inference/inference/agent/compaction.py": "levers/compaction.py",
                "ARC3-Inference/inference/agent/priority_index.py": "levers/priority_index.py",
                "ARC3-Inference/inference/agent/priority_index_table.json": "levers/priority_index_table.json",
                "ARC3-Inference/inference/agent/plan_tools.py": "levers/plan_tools.py",
                "ARC3-Inference/inference/agent/raw_history.py": "levers/raw_history.py",
                "ARC3-Inference/inference/agent/lean_prompts.py": "levers/lean_prompts.py",
                "ARC3-Inference/inference/agent/retro.py": "levers/retro.py",
                "ARC3-Inference/inference/agent/keep_data.py": "levers/keep_data.py"},
        "append": {"ARC3-Inference/inference/agent/tool_agent.py": LEVERS_HOOK},
    },
    "truthfix.patch": {
        "replace": {SANDBOX: [(NAMEERROR_ANCHOR, NAMEERROR_NOTE), (LAZY_ANCHOR, LAZY_JSON)]},
    },
    "assay.patch": {
        "replace": {SANDBOX: [(ASSAY_ANCHOR, (HERE / "levers" / "assay_sandbox.snippet").read_text(encoding="utf-8")),
                              (ASSAY_HANDLER_ANCHOR, ASSAY_HANDLER)]},
    },
    # Lever `checkplan`: opt-in assay(step) and checked_plan(actions, step, goal) in the sandbox bootstrap. The snippet
    # starts with the anchor line itself, so action() stays published unchanged; the helpers raise nothing new, so
    # the bootstrap's handler list is untouched. Exclusive with `assay` (same anchor).
    "checkplan.patch": {
        "replace": {SANDBOX: [(ASSAY_ANCHOR, (HERE / "levers" / "checked_plans.snippet").read_text(encoding="utf-8"))]},
    },
    "retro.patch": {
        "replace": {SANDBOX: [(RETRO_NORMALIZE_ANCHOR, RETRO_NORMALIZE),
                              (ASSAY_ANCHOR, (HERE / "levers" / "retro_sandbox.snippet").read_text(encoding="utf-8")),
                              (ASSAY_HANDLER_ANCHOR, RETRO_HANDLER)],
                    SOLVER: [(RETRO_PARSE_ANCHOR, RETRO_PARSE), (RETRO_CHECK_ANCHOR, RETRO_CHECK),
                             (RETRO_DETAIL_ANCHOR, RETRO_DETAIL)]},
    },
    "keepdata.patch": {
        "replace": {SANDBOX: [(KEEPDATA_RESTORE_ANCHOR,
                               (HERE / "levers" / "keepdata_restore.snippet").read_text(encoding="utf-8")),
                              (KEEPDATA_COLLECT_ANCHOR,
                               (HERE / "levers" / "keepdata_collect.snippet").read_text(encoding="utf-8")),
                              (KEEPDATA_SIGNATURE_ANCHOR, KEEPDATA_SIGNATURE),
                              (KEEPDATA_SEND_ANCHOR, KEEPDATA_SEND),
                              (KEEPDATA_RETURN_ANCHOR, KEEPDATA_RETURN)],
                    AGENT: [(KEEPDATA_RUN_ANCHOR, KEEPDATA_RUN), (KEEPDATA_ARG_ANCHOR, KEEPDATA_ARG),
                            (KEEPDATA_RECORD_ANCHOR, KEEPDATA_RECORD), (KEEPDATA_CONTEXT_ANCHOR, KEEPDATA_CONTEXT)]},
    },
}


def git() -> str:
    found = shutil.which("git")
    if found:
        return found
    if MINGIT.is_file():
        return str(MINGIT)
    raise SystemExit("git not found (MinGit expected at %LOCALAPPDATA%\\Programs\\MinGit)")


def franzen_tree(paths: list[str]) -> dict[str, str]:
    """Text of each tree path after Franzen's patch (empty for a file neither tree has)."""
    patch = next(c for c in bn.code_cells(bn.load_upstream()) if c.startswith(bn.FRANZEN_PATCH_HEAD))
    body = patch[len(bn.FRANZEN_PATCH_HEAD):]
    body += "" if body.endswith("\n") else "\n"     # IPython adds it before %%writefile runs
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "src"
        shutil.copytree(STOCK_SRC / "ARC3-Inference", root / "ARC3-Inference")
        (Path(tmp) / "franzen.patch").write_bytes(body.encode("utf-8"))
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=tmp)
        proc = subprocess.run([git(), "apply", "--include=ARC3-Inference/*", str(Path(tmp) / "franzen.patch")],
                              cwd=root, capture_output=True, text=True, env=env)
        if proc.returncode:
            raise SystemExit(f"Franzen's patch did not apply to the stock tree: {proc.stderr.strip()}")
        return {p: (root / p).read_text(encoding="utf-8") if (root / p).is_file() else "" for p in paths}


def file_diff(path: str, old: str, new: str) -> str:
    head = f"diff --git a/{path} b/{path}\n"
    if not old:
        lines = new.splitlines(keepends=True)
        return (head + "new file mode 100644\n--- /dev/null\n" + f"+++ b/{path}\n"
                + f"@@ -0,0 +1,{len(lines)} @@\n" + "".join("+" + ln for ln in lines))
    return head + "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                               fromfile=f"a/{path}", tofile=f"b/{path}"))


def generate(name: str) -> str:
    spec = PATCHES[name]
    base = franzen_tree([*spec.get("new", {}), *spec.get("append", {}), *spec.get("replace", {})])
    parts = []
    for path, edits in spec.get("replace", {}).items():
        text = base[path]
        if not text:
            raise SystemExit(f"{name}: {path} does not exist after Franzen's patch")
        new = text
        for anchor, replacement in edits:
            if new.count(anchor) != 1:
                raise SystemExit(f"{name}: anchor not found exactly once in {path}: {anchor[:60]!r}")
            new = new.replace(anchor, replacement)
        parts.append(file_diff(path, text, new))
    for path, source in spec.get("new", {}).items():
        if base[path]:
            raise SystemExit(f"{name}: {path} already exists after Franzen's patch; use `append`")
        parts.append(file_diff(path, "", (HERE / source).read_text(encoding="utf-8")))
    for path, text in spec.get("append", {}).items():
        if not base[path]:
            raise SystemExit(f"{name}: {path} does not exist after Franzen's patch")
        if not base[path].endswith("\n"):
            raise SystemExit(f"{name}: {path} has no trailing newline; an append diff would rewrite its last line")
        parts.append(file_diff(path, base[path], base[path] + text))
    return "".join(parts)


def main() -> int:
    bn.PATCH_DIR.mkdir(exist_ok=True)
    for name in PATCHES:
        text = generate(name)
        (bn.PATCH_DIR / name).write_bytes(text.encode("utf-8"))
        print(f"wrote patches/{name} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
