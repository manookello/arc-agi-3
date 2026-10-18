"""Validate built Franzen arms before any of them is pushed. Never push without this passing.

    python kaggle_submission_franzen/_local_validate.py baseline
    python kaggle_submission_franzen/_local_validate.py baseline --eval
    python kaggle_submission_franzen/_local_validate.py solvedmem-truth --rerun
    python kaggle_submission_franzen/_local_validate.py --all

What it proves, in order:
  1. the local TAAF tree is the bundle Kaggle mounts: every file in notebooks/milestone2/dfranzen/
     bundle_manifest.json hash-matches notebooks/taaf-source-stock, except setup_commands.json, which the
     notebook never reads;
  2. the lever machinery works end to end: a synthetic arm with one env, two cfg and one patch lever (the
     patch edits a file Franzen's patch creates, so it can only apply after his) builds in the eval
     profile and executes as in step 5, with the env exported, the CFG lines replaced and the patch live;
  3. per built arm: what is on disk is exactly the generator's output, pure ASCII, pushing to
     nancyadhiambo/franzen-<arm>[-eval|-rerun];
  4. every code cell compiles after IPython's own cell transform (`!` lines, %%writefile), top-level await
     allowed, as Kaggle's kernel runs them;
  5. cells 4, 10, 14 and 16 EXECUTE for real in a fresh interpreter. The %%writefile cells write their
     patches, cell 4 copies the bundle and runs the notebook's own `git apply` lines, and cell 10 puts the
     patched tree on sys.path. The patched tool_agent must import with 128K context, 12K output and 10
     streams, and the pickled solver must come out right in BOTH branches. Scored rerun: 120 concurrency,
     532 min. Save & Run: the 10-game x 25-min demo, for eval 25 games x EVAL_MINUTES, for rerun
     RERUN_PASSES passes of 25 games in flight at upstream's 532*60*concurrency//110 s each, for long 25 games x
     LONG_MINUTES;
  6. every env key the notebook exports is read somewhere in the patched tree (Kaggle silently ignores a
     misspelt key), except the third-party keys listed in NOT_HARNESS_KEYS;
  7. lever `solvedmem`: patches/ is exactly what make_patches.py generates from levers/, the module's
     functions behave as specified, and in arms that carry it a REAL ToolAgent is driven through a level-up
     (the real prompt builder), the model's rule reply, an eviction (the real trimmer), and a new game.
     The pin must stay out of the system prompt until the eviction, must fit the budget after it, and must
     not be applied twice. In arms without the lever, ToolAgent must be unwrapped;
  8. lever `schedidx`: the shipped index table is exactly scheduler_replay.py's output over the archived runs,
     and in arms that carry it the REAL _PriorityGate prices snapshots by the table (with the deadline's horizon
     cap) and its own _pump admits the higher-index waiting game. In arms without it, the gate is Franzen's.
The server launch (cell 12) and the game loop (cell 20) need the GPU; they are compiled, and cell 12's CFG
is checked statically.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import difflib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_notebook as bn  # noqa: E402

STOCK = REPO_ROOT / "notebooks" / "taaf-source-stock"
MANIFEST = bn.UPSTREAM_DIR / "bundle_manifest.json"
SCRATCH = HERE / "_validate_scratch"
MINGIT = Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\MinGit\cmd"))
# Exported by cell 4 but not read by the harness tree. A lever key must never need to be listed here.
NOT_HARNESS_KEYS = {
    "USE_TF", "TRANSFORMERS_NO_TF", "TRANSFORMERS_NO_TORCHVISION",   # transformers import switches
    "MPLBACKEND",                                                    # matplotlib
    "OPENAI_BASE_URL",                                               # the openai client's own default
    # Dead upstream lines: Tufa's notebook templates set these, but no Python in the tree reads them. The run
    # takes minimal diagnostics from bm.run(minimal_diagnostics=TRUE_SUBMISSION) in cell 20 instead.
    "TAAF_MINIMAL_DIAGNOSTICS", "TAAF_RUN_AS_SUBMISSION",
}
DEMO_EXCLUDED = 15
FAILS: list[str] = []


def ok(cond: bool, what: str) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        FAILS.append(what)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------- 1. the mounted bundle

def bundle_matches_stock() -> None:
    print("bundle: local stock tree vs dfranzen/taaf-kaggle-source-bundle-copy")
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    wrong = [rel for rel, digest in files.items()
             if rel != "setup_commands.json" and (not (STOCK / rel).is_file() or sha256(STOCK / rel) != digest)]
    ok(not wrong and len(files) > 70,
       f"{len(files) - 1} mounted files byte-identical to notebooks/taaf-source-stock" + (f" -- differ: {wrong}" if wrong else ""))


# ------------------------------------------------------------------------- 5. real execution (child)

def remap(src: str, pairs: list[tuple[str, str]]) -> str:
    for old, new in pairs:
        if src.count(old) != 1:
            raise SystemExit(f"validator remap anchor not found exactly once: {old[:70]!r}")
        src = src.replace(old, new)
    return src


def child(nb_path: Path, scratch: Path) -> int:
    """Fresh interpreter: run the notebook's config cells against a local copy of the mounted bundle."""
    import pathlib

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    codes = bn.code_cells(nb)
    if scratch.exists():
        shutil.rmtree(scratch)
    kaggle = scratch / "kaggle"
    orig, share, working = kaggle / "input" / "bundle", kaggle / "share", kaggle / "working"
    orig.mkdir(parents=True)
    working.mkdir(parents=True)
    shutil.copytree(STOCK / "src", orig / "src")
    for name in ("deploy_target.pkl", "benchmark_initial.pkl", "git_status.txt"):
        shutil.copy2(STOCK / name, orig / name)

    # %%writefile cells: IPython hands the magic its body with a trailing newline
    written = []
    for src in codes:
        if src.startswith("%%writefile "):
            head, _, body = src.partition("\n")
            target = head.split(None, 1)[1].strip()
            local = kaggle / target[len("/kaggle/"):]
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes((body if body.endswith("\n") else body + "\n").encode("utf-8"))
            written.append(target)

    cell4 = next(c for c in codes if bn.ENV_EXPORT in c)
    cell4 = remap(cell4, [
        ("ORIG_BUNDLE_DIR   = '/kaggle/input/datasets/dfranzen/taaf-kaggle-source-bundle-copy'",
         f"ORIG_BUNDLE_DIR   = {str(orig)!r}"),
        ("BUNDLE_DIR = Path('/kaggle/taaf-kaggle-source-share')", f"BUNDLE_DIR = Path({str(share)!r})"),
        ("!rm -Rf $BUNDLE_DIR\n!cp -a $ORIG_BUNDLE_DIR $BUNDLE_DIR\n",
         "import shutil as _sh\n_sh.rmtree(BUNDLE_DIR, ignore_errors=True)\n_sh.copytree(ORIG_BUNDLE_DIR, BUNDLE_DIR)\n"),
        ('WORKING_DIR = Path("/kaggle/working")', f"WORKING_DIR = Path({str(working)!r})"),
    ])
    for target in written:
        cell4 = cell4.replace(f'"{target}"', repr(str(kaggle / target[len("/kaggle/"):])))
    # a lever's dataset (lever seednotes): mount the local folder it is uploaded from where Kaggle would mount it
    mounts = {}
    for ds, folder in bn.LEVER_DATASET_DIRS.items():
        mounted = f"'/kaggle/input/datasets/{ds}'"
        if mounted in cell4:
            local = kaggle / "input" / "datasets" / ds
            shutil.copytree(folder, local)
            cell4 = cell4.replace(mounted, repr(str(local)))
            mounts[str(local)] = mounted.strip("'")
    stray = re.findall(r'"/kaggle/[^"]*\.patch"', cell4)
    if stray:
        raise SystemExit(f"cell 4 applies patches no %%writefile cell writes: {stray}")
    cell10 = remap(next(c for c in codes if "taaf_kaggle_sources.pth" in c),
                   [('Path(sysconfig.get_paths()["purelib"])', f"Path({str(scratch)!r})")])
    cell14 = next(c for c in codes if "deploy_target.pkl" in c and "pickle.load" in c)
    cell16 = next(c for c in codes if "demo_excluded_games" in c)

    ns: dict = {"__name__": "__notebook__"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(cell4, "<cell 4>", "exec"), ns)
        exec(compile(cell10, "<cell 10>", "exec"), ns)
        import inference.agent.tool_agent as ta
        # the pickles name pathlib.PosixPath, which Windows refuses to instantiate; on Kaggle they are real
        # paths, here only their attributes are read
        pathlib.PosixPath = pathlib.PurePosixPath
        branches = {}
        for branch in (False, True):
            ns["TRUE_SUBMISSION"] = branch
            exec(compile(cell14, "<cell 14>", "exec"), ns)
            exec(compile(cell16, "<cell 16>", "exec"), ns)
            solver, bm = ns["bm"].solver, ns["bm"]
            branches["rerun" if branch else "save_and_run"] = {
                "concurrency": solver.concurrency, "max_runtime_s_per_game": solver.max_runtime_s_per_game,
                "save_request_logs": solver.save_request_logs, "n_passes": bm.n_passes,
                "analyzer_timeout": solver.analyzer_timeout, "max_actions_per_game": solver.max_actions_per_game,
                "excluded": list(ns["demo_excluded_games"]),
                "target_runtime": ns["target"].max_runtime_s}

    # every exported env key must be read somewhere in the patched tree
    keys = set(ns["setup_env"]) | set(re.findall(r"os\.environ\[['\"](\w+)['\"]\]\s*=", cell4))
    sources = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in (share / "src").rglob("*.py"))
    unread = sorted(k for k in keys if f"'{k}'" not in sources and f'"{k}"' not in sources)

    selftest = None
    with contextlib.suppress(Exception):
        import inference.utils.frame_diff as fd
        selftest = getattr(fd, "FRANZEN_BUILDER_SELFTEST", None)
    # the prompt builder's wrappers, outermost first (lever brief wraps outside solved-level memory)
    chain, fn = [], ta.ToolAgent._build_user_prompt
    while fn is not None and len(chain) < 8:
        chain.append(fn.__qualname__)
        fn = getattr(fn, "__wrapped__", None)
    solved = {"installed": bool(getattr(ta.ToolAgent, "_solved_levels_installed", False)),
              "qualname": next((q for q in chain if q.startswith("solved_levels")), chain[-1])}
    notes = seednotes = levelnotes = failcheck = {"skipped": True}
    if os.environ.get("ARC3_SOLVED_LEVEL_MEMORY") == "1":
        with contextlib.redirect_stdout(io.StringIO()):
            solved.update(solvedmem_live(ta, scratch))
        with contextlib.redirect_stdout(io.StringIO()):
            notes = notes_live(ta, scratch)
        with contextlib.redirect_stdout(io.StringIO()):
            seednotes = seednotes_live(ta, scratch)
        with contextlib.redirect_stdout(io.StringIO()):
            levelnotes = levelnotes_live(ta, scratch)
        with contextlib.redirect_stdout(io.StringIO()):
            failcheck = failcheck_live(ta, scratch)
    with contextlib.redirect_stdout(io.StringIO()):
        keepdata = keepdata_live(ta, scratch)
    compaction = {"installed": bool(getattr(ta.ToolAgent, "_compaction_installed", False))}
    if os.environ.get("ARC3_EVICTION_COMPACTION") == "1":
        with contextlib.redirect_stdout(io.StringIO()):
            compaction.update(compaction_live(ta, scratch))
    with contextlib.redirect_stdout(io.StringIO()):
        truthfix = truthfix_live(scratch)
    with contextlib.redirect_stdout(io.StringIO()):
        assay = assay_live(scratch)
    with contextlib.redirect_stdout(io.StringIO()):
        checkplan = checkplan_live(scratch)
    with contextlib.redirect_stdout(io.StringIO()):
        brief = brief_live(ta, scratch)
    with contextlib.redirect_stdout(io.StringIO()):
        lean = lean_live(ta, scratch, chain)
    with contextlib.redirect_stdout(io.StringIO()):
        retro = {"sandbox": retro_sandbox_live(scratch), "host": retro_host_live(),
                 "agent": retro_agent_live(ta, scratch), "chain": retro_chain_live(ta, scratch)}
    schedidx = {"installed": bool(getattr(ta._PriorityGate, "_priority_index_installed", False)),
                "qualname": ta._PriorityGate._snapshot_priority.__qualname__}
    if os.environ.get("ARC3_PRIORITY_INDEX") == "1":
        with contextlib.redirect_stdout(io.StringIO()):
            schedidx.update(schedidx_live(ta))
    # lever rawhist's precondition, in every arm: the turn loop still stores the server's reply through the two
    # normalizers that raw_history.restore() inverts
    ta_src = Path(ta.__file__).read_text(encoding="utf-8")
    rawhist = {"installed": bool(getattr(ta.ToolAgent, "_raw_history_installed", False)),
               "qualname": ta.ToolAgent._chat_completion.__qualname__,
               "harness_builds": all(s in ta_src for s in (
                   "raw_reasoning = _extract_reasoning_text(result.message)\n",
                   'raw_content = _normalize_message_content(result.message.get("content", ""))\n',
                   "assistant_message[_reasoning_key] = reasoning\n"))}
    if os.environ.get("ARC3_RAW_HISTORY") == "1":
        with contextlib.redirect_stdout(io.StringIO()):
            rawhist.update(rawhist_live(ta, scratch))
    result = {
        "tool_agent_file": str(Path(ta.__file__).resolve()),
        "share": str(share.resolve()),
        "franzen_files": all((share / "src" / "ARC3-Inference" / "inference" / p).is_file()
                             for p in ("utils/frame_diff.py", "agent/priority_scheduler.py", "utils/retained_functions.py")),
        "repo_untouched": not (REPO_ROOT / "ARC3-Inference").exists(),
        "context_window": ta._LOCAL_ANALYZER_CONTEXT_WINDOW,
        "max_output": getattr(ta, "_LOCAL_ANALYZER_MAX_OUTPUT", None),
        "streams": ta._max_active_streams(),
        "yield_tokens": getattr(ta, "_LOCAL_ANALYZER_YIELD_TOKENS", None),
        "temperature": getattr(ta, "_LOCAL_ANALYZER_TEMPERATURE", None),
        # a mounted dataset's local path reads back as the Kaggle path the notebook exported
        "env": {k: mounts.get(os.environ.get(k), os.environ.get(k)) for k in sorted(keys)},
        "branches": branches,
        "unread_env": unread,
        "selftest_attr": selftest,
        "solvedmem": solved,
        "compaction": compaction,
        "truthfix": truthfix,
        "schedidx": schedidx,
        "assay": assay,
        "checkplan": checkplan,
        "brief": brief,
        "lean": lean,
        "retro": retro,
        "notes": notes,
        "seednotes": seednotes,
        "levelnotes": levelnotes,
        "failcheck": failcheck,
        "keepdata": keepdata,
        "rawhist": rawhist,
        "banner": [ln for ln in printed.getvalue().splitlines() if ln.startswith("FRANZEN_ARM")],
        "applied": [ln for ln in printed.getvalue().splitlines() if "applied successfully" in ln],
    }
    print("VALIDATE_RESULT " + json.dumps(result))
    return 0


def solvedmem_live(ta, scratch: Path) -> dict:
    """Drive a REAL ToolAgent (constructed from the exported env) through a level-up, the rule reply, an
    eviction and a new game. Runs in the child, with the patched tree imported."""
    import inference.agent.solved_levels as sl
    from inference.agent.runtime_state import Frame, HistoryEntry

    grid = tuple(tuple(0 for _ in range(64)) for _ in range(64))
    frame = lambda level, step: Frame(grid=grid, step=step, level=level)  # noqa: E731
    actions = ["UP", "DOWN", "LEFT", "RIGHT"]
    agent = ta.ToolAgent(dispatch_index=0)
    game_a = scratch / "solvedmem_game_a"
    game_a.mkdir(parents=True, exist_ok=True)
    # the real layout: every game's state file sits in one artifacts dir, named per game
    ta.ToolAgent._ensure_session(agent, game_a / "ar25-0c556536_p0_tool_runtime_state.json")
    records_file = game_a / "ar25-0c556536_p0_solved_levels.json"
    base = agent._system_prompt
    # level 1: two actions, a RESET, then the attempt that cleared it (RIGHT's frame is already level 2)
    hist = [HistoryEntry("", frame(1, 0)), HistoryEntry("UP", frame(1, 1)), HistoryEntry("LEFT", frame(1, 2)),
            HistoryEntry("RESET", frame(1, 3)), HistoryEntry("DOWN", frame(1, 4)), HistoryEntry("RIGHT", frame(2, 5))]
    p1 = ta.ToolAgent._build_user_prompt(
        agent, 5, valid_actions=actions, current_frame=frame(2, 5), history_entries=hist,
        previous_step_summary={"executed_count": 2, "executed_actions": ["DOWN", "RIGHT"], "level_transition": True,
                               "level_completed": True, "level": 2})
    rec = dict(agent.__dict__["_solved_levels"]["records"][0])
    # lever seednotes changes the system prompt at the game's first request (no prefix yet); nothing else may
    start = agent._system_prompt
    rule = "push the blue block right onto the red target; DOWN then RIGHT clears it"
    agent._history_messages = [{"role": "user", "content": p1},
                               {"role": "assistant", "content": "Probing.", "reasoning_content": f"Rule for level 1: {rule}."}]
    p2 = ta.ToolAgent._build_user_prompt(
        agent, 6, valid_actions=actions, current_frame=frame(2, 6), history_entries=hist + [HistoryEntry("UP", frame(2, 6))],
        previous_step_summary={"executed_count": 1, "executed_actions": ["UP"], "level": 2})
    rule_after_reply = agent.__dict__["_solved_levels"]["records"][0]["rule"]
    saved_after_reply = json.loads(records_file.read_text(encoding="utf-8"))["records"][0]["rule"]
    untouched_before_eviction = agent._system_prompt == start
    # an eviction: a long history over a small budget, through the real trimmer
    filler = "x " * 4000
    msgs = [{"role": "system", "content": agent._system_prompt}]
    for i in range(12):
        msgs += [{"role": "user", "content": f"turn {i} {filler}"}, {"role": "assistant", "content": f"reply {i} {filler}"}]
    msgs.append({"role": "user", "content": "current turn"})
    agent._context_budget_tokens = 20000
    applied0 = sl.STATS["applied"]
    out = ta.ToolAgent._trim_messages_for_context(agent, msgs, tools=None, preserve_recent=1)
    applied1 = sl.STATS["applied"]
    est = agent._estimate_request_input_tokens(out, tools=None)
    again = ta.ToolAgent._trim_messages_for_context(agent, out, tools=None, preserve_recent=1)
    pinned = out[0]["content"]
    applied_in_file = json.loads(records_file.read_text(encoding="utf-8"))["applied"]
    ta.ToolAgent._ensure_session(agent, scratch / "solvedmem_game_b" / "bp35-0a0ad940_p0_tool_runtime_state.json")
    return {
        "record": {"level": rec["level"], "n_actions": rec["n_actions"], "attempt": rec["attempt"]},
        "asked_once": p1.rstrip().endswith(sl.NOTE_ASK.strip() if sl.notes_on() else "It is kept for the rest of the game.")
                      and "Rule for level 1:" in p1,
        # lever richmem swaps the ask for the structured one
        "ask_kind": ("rich" if sl.RICH_ASK.format(level=1) in p1 else "plain" if sl.ASK.format(level=1) in p1 else "none"),
        "rule_captured": rule_after_reply == rule + "." and saved_after_reply == rule + ".",
        "no_second_ask": "Rule for level 1:" not in p2,
        "untouched_before_eviction": untouched_before_eviction,
        "start_seeded": start != base and start.startswith(base.rstrip("\n")) and sl.SEED_HEADER in start,
        "start_base": start == base,
        "evicted": len(out) < len(msgs),
        "pinned": sl.HEADER in pinned and f"Your rule: {rule}" in pinned and "cleared it: DOWN, RIGHT" in pinned
                  and pinned.startswith(base.rstrip("\n")),
        "fits": est <= 20000,
        "applied_once": applied1 - applied0 == 1 and sl.STATS["applied"] == applied1 and again[0]["content"] == pinned,
        "reset_on_new_game": agent._system_prompt == base and agent.__dict__["_solved_levels"]["records"] == []
                             and agent.__dict__["_solved_levels"]["file"] == "bp35-0a0ad940_p0_solved_levels.json",
        # one application per eviction, plus the seeds at the game's first request (lever seednotes)
        "per_game_file": applied_in_file == 1 + (start != base) and not (game_a / "solved_levels.json").exists(),
        "errors": sl.STATS["errors"], "last_error": sl.STATS["last_error"],
    }


def notes_live(ta, scratch: Path) -> dict:
    """Three REAL agents (ar25 pass 0, bp35, ar25 pass 1): ar25 clears a level and writes a general lesson; then
    each agent is evicted through the real trimmer. With the lever on, bp35's pin carries the lesson and neither
    ar25 agent's does (own game, either pass). Runs in every arm with solved-level memory."""
    import inference.agent.solved_levels as sl
    from inference.agent.runtime_state import Frame, HistoryEntry

    if not getattr(ta.ToolAgent, "_solved_levels_installed", False):
        return {"skipped": True}
    sl.NOTES.clear()
    grid = tuple(tuple(0 for _ in range(64)) for _ in range(64))
    frame = lambda level, step: Frame(grid=grid, step=step, level=level)  # noqa: E731
    lesson = "a bar along the board edge that shrinks with every action is a move budget; plan before acting"

    def agent_for(state_name: str):
        agent = ta.ToolAgent(dispatch_index=0)
        (scratch / "notes").mkdir(parents=True, exist_ok=True)
        ta.ToolAgent._ensure_session(agent, scratch / "notes" / state_name)
        return agent

    def evict(agent) -> str:
        filler = "x " * 4000
        msgs = [{"role": "system", "content": agent._system_prompt}]
        for i in range(12):
            msgs += [{"role": "user", "content": f"turn {i} {filler}"}, {"role": "assistant", "content": f"r {i} {filler}"}]
        msgs.append({"role": "user", "content": "current turn"})
        agent._context_budget_tokens = 20000
        return ta.ToolAgent._trim_messages_for_context(agent, msgs, tools=None, preserve_recent=1)[0]["content"]

    a = agent_for("ar25-0c556536_p0_tool_runtime_state.json")
    b = agent_for("bp35-0a0ad940_p0_tool_runtime_state.json")
    a2 = agent_for("ar25-0c556536_p1_tool_runtime_state.json")
    hist = [HistoryEntry("", frame(1, 0)), HistoryEntry("UP", frame(1, 1)), HistoryEntry("RIGHT", frame(2, 2))]
    p1 = ta.ToolAgent._build_user_prompt(
        a, 2, valid_actions=["UP", "RIGHT"], current_frame=frame(2, 2), history_entries=hist,
        previous_step_summary={"executed_count": 1, "executed_actions": ["RIGHT"], "level_transition": True,
                               "level_completed": True, "level": 2})
    a._history_messages = [{"role": "user", "content": p1}, {
        "role": "assistant", "content": "Next.",
        "reasoning_content": f"Rule for level 1: move the block right onto the target.\nGeneral lesson: {lesson}"}]
    ta.ToolAgent._build_user_prompt(
        a, 3, valid_actions=["UP", "RIGHT"], current_frame=frame(2, 3), history_entries=hist + [HistoryEntry("UP", frame(2, 3))],
        previous_step_summary={"executed_count": 1, "executed_actions": ["UP"], "level": 2})
    return {"ask_has_note": sl.NOTE_ASK.strip() in p1, "notes": [n["text"] for n in sl.NOTES],
            "b_sees": lesson in evict(b), "a2_sees": lesson in evict(a2), "a_sees": lesson in evict(a),
            "header_in_b": sl.NOTES_HEADER in b._system_prompt, "errors": sl.STATS["errors"],
            "last_error": sl.STATS["last_error"]}


def levelnotes_live(ta, scratch: Path) -> dict:
    """REAL ToolAgents on one level, filled toward the harness's budget through the real prompt builder, then through
    the real trimmer (lever levelnotes):
      a. the opener asks for 'Notes for level 1:' at the first turn whose request reaches LEVEL_NOTES_FILL of the
         budget; the reply's bullets are captured, there is no second ask, the eviction pins them, and after a level-up
         the next eviction drops them;
      b. a trim in the middle of the ask's turn takes the notes from the turn's own, not yet committed, reply;
      c. a level whose first turns lie beyond the drain's margin is never asked;
      d. a level that began past the drain but inside its margin is asked.
    Runs in every arm with solved-level memory; with the lever off nothing is asked or pinned."""
    import inference.agent.solved_levels as sl
    from inference.agent.runtime_state import Frame, HistoryEntry

    if not getattr(ta.ToolAgent, "_solved_levels_installed", False):
        return {"skipped": True}
    grid = tuple(tuple(0 for _ in range(64)) for _ in range(64))
    frame = lambda level, step: Frame(grid=grid, step=step, level=level)  # noqa: E731
    actions = ["UP", "DOWN", "LEFT", "RIGHT"]
    (scratch / "levelnotes").mkdir(parents=True, exist_ok=True)
    stats0 = {k: v for k, v in sl.STATS.items() if k.startswith("level_notes")}
    thinking = "thinking " * 330          # ~900 tokens a reply at the harness's 3.3 chars per token
    notes = ["- goal: reach the door at the top right; the key opens it (guess)",
             "- UP moves the player 4 cells; LEFT is blocked by the wall at col 10",
             "- tried RIGHT x3 at the gate: nothing moved, the gate is closed",
             "- next: pick up the key at (40, 12), then go RIGHT through the gate"]
    reply = "Notes for level 1:\n" + "\n".join(notes) + "\nNow acting on the plan."
    header1 = sl.LEVEL_NOTES_HEADER.format(level=1)

    def new_agent(name: str):
        agent = ta.ToolAgent(dispatch_index=0)
        ta.ToolAgent._ensure_session(agent, scratch / "levelnotes" / f"{name}_p0_tool_runtime_state.json")
        system = [{"role": "system", "content": agent._system_prompt}]
        agent._context_budget_tokens = agent._estimate_request_input_tokens(system, tools=None) + 20000
        return agent

    def fill(agent) -> float:
        msgs = [{"role": "system", "content": agent._system_prompt}, *agent._history_messages]
        return agent._estimate_request_input_tokens(msgs, tools=None) / agent._context_budget_tokens

    def play_to_ask(agent):
        """Level-1 turns until an opener asks for notes (or 30 turns): (last opener, history entries, ask turn, fills
        before each turn, first opener)."""
        hist, fills, first = [HistoryEntry("", frame(1, 0))], [], None
        for k in range(30):
            fills.append(fill(agent))
            summary = {"executed_count": 1, "executed_actions": ["UP"], "level": 1} if k else None
            p = ta.ToolAgent._build_user_prompt(agent, k, valid_actions=actions, current_frame=frame(1, k),
                                                history_entries=list(hist), previous_step_summary=summary)
            first = first or p
            if "Notes for level 1:" in p:
                return p, hist, k, fills, first
            agent._history_messages = [*agent._history_messages, {"role": "user", "content": p},
                                       {"role": "assistant", "content": "Probing.", "reasoning_content": thinking}]
            hist.append(HistoryEntry("UP", frame(1, k + 1)))
        return p, hist, None, fills, first

    def evict(agent, tail: list[dict]) -> list[dict]:
        msgs = [{"role": "system", "content": agent._system_prompt}, *agent._history_messages, *tail]
        return ta.ToolAgent._trim_messages_for_context(agent, msgs, tools=None, preserve_recent=1)

    filler = [m for i in range(8) for m in ({"role": "user", "content": f"Current state: step {90 + i}, level 1.\n"
                                                                         + "y " * 3300},
                                            {"role": "assistant", "content": "z " * 3300})]
    # a. ask, capture, pin, drop after a level-up
    a = new_agent("ls20-9607627b")
    p, hist, ask_turn, fills, first = play_to_ask(a)
    k = len(hist) - 1
    # the model's reply; with the lever off it is written anyway, so the pin can be checked for its absence
    a._history_messages = [*a._history_messages, {"role": "user", "content": p}, {
        "role": "assistant", "content": reply, "reasoning_content": "I will write 'Notes for level 1:' first. " + thinking}]
    hist.append(HistoryEntry("UP", frame(1, k + 1)))
    p_next = ta.ToolAgent._build_user_prompt(a, k + 1, valid_actions=actions, current_frame=frame(1, k + 1),
                                             history_entries=list(hist),
                                             previous_step_summary={"executed_count": 1, "executed_actions": ["UP"],
                                                                    "level": 1})
    captured = (a.__dict__["_solved_levels"].get("level_notes") or {}).get("text")
    out = evict(a, [*filler, {"role": "user", "content": "current turn"}])
    pinned = out[0]["content"]
    fits = a._estimate_request_input_tokens(out, tools=None) <= a._context_budget_tokens
    a._history_messages = out[1:]
    hist.append(HistoryEntry("RIGHT", frame(2, k + 2)))
    ta.ToolAgent._build_user_prompt(a, k + 2, valid_actions=actions, current_frame=frame(2, k + 2),
                                    history_entries=list(hist),
                                    previous_step_summary={"executed_count": 1, "executed_actions": ["RIGHT"],
                                                           "level_transition": True, "level_completed": True,
                                                           "level": 2})
    pinned2 = evict(a, [*filler, {"role": "user", "content": "current turn"}])[0]["content"]
    # b. a trim inside the ask's turn: the reply is in the trimmed messages, not yet in history
    b = new_agent("tn36-ef4dde99")
    pb, _, ask_b, _, _ = play_to_ask(b)
    mid = evict(b, [{"role": "user", "content": pb}, {"role": "assistant", "content": reply},
                    {"role": "tool", "tool_call_id": "c1", "content": "w " * 12000}])[0]["content"]
    # c/d. level-1 turns up to `reach` tokens, then level-2 turns up to the ask's fill; the budget gets 20K more room so
    # level 1 can run past the drain's margin with level 2 still under the budget
    margin = getattr(sl, "LEVEL_NOTES_DRAIN_MARGIN", 1.0)

    def two_levels(name: str, reach) -> tuple[float, int, int, str]:
        agent = new_agent(name)
        agent._context_budget_tokens += 20000
        drain = sl.drain_tokens(agent, agent._context_budget_tokens)
        msgs, i = [], 0
        while agent._estimate_request_input_tokens(msgs, tools=None) <= reach(drain):
            msgs += [{"role": "user", "content": f"Current state: step {i}, level 1.\n" + "v " * 1500},
                     {"role": "assistant", "content": "u " * 1500}]
            i += 1
        agent._history_messages = msgs
        for j in range(40):
            if j >= 3 and fill(agent) >= sl.LEVEL_NOTES_FILL + 0.02:
                break
            agent._history_messages = [*agent._history_messages,
                                       {"role": "user", "content": f"Current state: step {i + j}, level 2.\n"
                                                                   + "v " * 600},
                                       {"role": "assistant", "content": "u " * 600}]
        _, offset = sl.level_position(agent, agent._history_messages, 2)
        prompt = ta.ToolAgent._build_user_prompt(agent, 99, valid_actions=actions, current_frame=frame(2, 99),
                                                 history_entries=[HistoryEntry("", frame(2, 99))],
                                                 previous_step_summary={"executed_count": 1,
                                                                        "executed_actions": ["UP"], "level": 2})
        return fill(agent), offset, drain, prompt

    # c. a level that began beyond the drain's margin is never asked
    c_fill, c_offset, c_drain, pc = two_levels("sp80-589a99af", lambda drain: margin * drain + 300)
    # d. a level that began past the drain but inside its margin is asked (a real trim removes more than the drain)
    d_fill, d_offset, d_drain, pd = two_levels("r11l-495a7899", lambda drain: drain * (1 + margin) / 2)
    return {
        "marker": bool(sl.STATE_LINE.search(first or "")),
        "ask_turn": ask_turn, "fills": [round(f, 3) for f in fills],
        "ask_at_end": p.rstrip().endswith(sl.LEVEL_NOTES_ASK.format(level=1).strip()),
        "captured": captured, "expected": "\n".join(notes), "no_reask": "Notes for level 1:" not in p_next,
        "pinned": header1 in pinned and "\n".join(notes) in pinned,
        "pin_has_notes_header": header1 in pinned, "runoff_pinned": "Now acting on the plan." in pinned, "fits": fits,
        "dropped_after_levelup": header1 not in pinned2 and sl.HEADER in pinned2,
        "midturn_ask": ask_b is not None, "midturn_pinned": header1 in mid and notes[2] in mid,
        "safe_fill": round(c_fill, 3), "safe_offset": c_offset, "safe_drain": c_drain,
        "safe_no_ask": "Notes for level 2:" not in pc, "margin": margin,
        "edge_fill": round(d_fill, 3), "edge_offset": d_offset, "edge_drain": d_drain,
        "edge_ask": "Notes for level 2:" in pd,
        "stats": {key: sl.STATS[key] - v for key, v in stats0.items()},
        "errors": sl.STATS["errors"], "last_error": sl.STATS["last_error"],
    }


def seednotes_live(ta, scratch: Path) -> dict:
    """Two REAL agents at a game's first request: a code that wrote the first seed, and a code no seed came from.
    Each takes a first turn, a second turn and an eviction through the real trimmer. With lever seednotes the first
    request already carries the seeds the game may see; the next turn keeps the prompt as it is, and the pin keeps
    them. Runs in every arm with solved-level memory."""
    import inference.agent.solved_levels as sl
    from inference.agent.runtime_state import Frame, HistoryEntry

    if not getattr(ta.ToolAgent, "_solved_levels_installed", False):
        return {"skipped": True}
    seeds = sl.load_seeds()
    grid = tuple(tuple(0 for _ in range(64)) for _ in range(64))
    frame = lambda level, step: Frame(grid=grid, step=step, level=level)  # noqa: E731
    own = seeds[0]["games"][0] if seeds and seeds[0]["games"] else "ar25"
    games = {}
    for code in (own, "zz99"):
        agent = ta.ToolAgent(dispatch_index=0)
        (scratch / "seednotes").mkdir(parents=True, exist_ok=True)
        ta.ToolAgent._ensure_session(agent, scratch / "seednotes" / f"{code}-00000000_p0_tool_runtime_state.json")
        base, starts0 = agent._system_prompt, sl.STATS["seed_starts"]
        hist = [HistoryEntry("", frame(1, 0))]
        p = ta.ToolAgent._build_user_prompt(agent, 0, valid_actions=["UP"], current_frame=frame(1, 0),
                                            history_entries=hist, previous_step_summary=None)
        first = agent._system_prompt
        agent._history_messages = [{"role": "user", "content": p}, {"role": "assistant", "content": "Probing."}]
        ta.ToolAgent._build_user_prompt(agent, 1, valid_actions=["UP"], current_frame=frame(1, 1),
                                        history_entries=hist + [HistoryEntry("UP", frame(1, 1))],
                                        previous_step_summary={"executed_count": 1, "executed_actions": ["UP"], "level": 1})
        second = agent._system_prompt
        filler = "x " * 4000
        msgs = [{"role": "system", "content": agent._system_prompt}]
        for i in range(12):
            msgs += [{"role": "user", "content": f"turn {i} {filler}"}, {"role": "assistant", "content": f"r {i} {filler}"}]
        msgs.append({"role": "user", "content": "current turn"})
        agent._context_budget_tokens = 20000
        pinned = ta.ToolAgent._trim_messages_for_context(agent, msgs, tools=None, preserve_recent=1)[0]["content"]
        shown = [s["text"] for s in seeds if f"- {s['text']}\n" in first]
        games[code] = {"shown": shown, "expected": sl.seeds_for(code), "header": sl.SEED_HEADER in first,
                       "starts": sl.STATS["seed_starts"] - starts0, "starts_with_base": first.startswith(base.rstrip("\n")),
                       "kept_next_turn": second == first, "kept_in_pin": all(f"- {t}\n" in pinned for t in shown)}
    return {"loaded": len(seeds), "keep": sl.SEED_KEEP, "own": own, "first_seed": seeds[0]["text"] if seeds else None,
            "games": games, "errors": sl.STATS["errors"], "last_error": sl.STATS["last_error"]}


def rawhist_live(ta, scratch: Path) -> dict:
    """A REAL ToolAgent with a fake server under the lever's chat wrapper. Each reply is stored the way the turn loop
    stores it (the harness's own normalizers, the exported reasoning key) through the real, wrapped history append.
    Runs in the child."""
    import types

    import inference.agent.raw_history as rh

    raw = {"role": "assistant", "content": "  Moving right.\n\nThen down.\n",
           "reasoning_content": "<think>\nThe block is at (3,4).\n\nRIGHT moves it 3 cells.\n</think>",
           "tool_calls": [{"id": "c1", "type": "function",
                           "function": {"name": "python", "arguments": json.dumps({"code": "action(['RIGHT'])"})}}]}

    def stored(msg: dict) -> dict:
        # tool_agent's turn loop: raw_reasoning / raw_content, then one copy per reasoning history key
        out = {"role": "assistant"}
        reasoning = ta._extract_reasoning_text(msg)
        content = ta._normalize_message_content(msg.get("content", ""))
        if ta._contains_tool_call_markup(reasoning, content):
            reasoning, content = ta._strip_tool_call_markup(reasoning), ta._strip_tool_call_markup(content)
        for key in ta._reasoning_history_keys() if reasoning else ():
            out[key] = reasoning
        if content:
            out["content"] = content
        out["tool_calls"] = copy.deepcopy(msg["tool_calls"])
        return out

    def turn(agent, reply: dict, message: dict | None = None, new_game: Path | None = None) -> dict:
        queue.append(reply)
        ta.ToolAgent._chat_completion(agent, [], tools=[])
        if new_game is not None:
            ta.ToolAgent._ensure_session(agent, new_game)
        hist: list = []
        ta.ToolAgent._append_context_message(agent, hist, stored(reply) if message is None else message)
        return hist[-1]

    agent = ta.ToolAgent(dispatch_index=0)
    (scratch / "rawhist").mkdir(parents=True, exist_ok=True)
    ta.ToolAgent._ensure_session(agent, scratch / "rawhist" / "ar25-0c556536_p0_tool_runtime_state.json")
    wrapper = ta.ToolAgent._chat_completion
    inner, queue = wrapper.__wrapped__, []
    wrapper.__wrapped__ = lambda self, *a, **k: types.SimpleNamespace(
        message=copy.deepcopy(queue.pop(0)), usage={}, finish_reason="tool_calls")
    before = dict(rh.STATS)
    try:
        restored = turn(agent, raw)
        stub = turn(agent, raw, {"role": "assistant", "content": ta._DEGENERATE_CONTENT_STUB})
        markup_reply = dict(raw, content='<tool_call>{"name": "python", "arguments": {}}</tool_call>')
        markup = turn(agent, markup_reply)
        new_game = turn(agent, raw, new_game=scratch / "rawhist" / "bp35-0a0ad940_p0_tool_runtime_state.json")
        tool_msg = {"role": "tool", "tool_call_id": "c1", "content": "  result\n\n"}
        hist: list = []
        queue.append(raw)
        ta.ToolAgent._chat_completion(agent, [], tools=[])
        ta.ToolAgent._append_context_message(agent, hist, dict(tool_msg))
        tool_untouched = hist[-1] == tool_msg and rh.RAW_KEY in agent.__dict__
    finally:
        wrapper.__wrapped__ = inner
    key = ta._reasoning_history_keys()[0]
    return {
        "keys": list(ta._reasoning_history_keys()),
        "normalized_differs": stored(raw)[key] != "\nThe block is at (3,4).\n\nRIGHT moves it 3 cells.\n",
        "restored": restored.get(key) == "\nThe block is at (3,4).\n\nRIGHT moves it 3 cells.\n"
                    and restored.get("content") == raw["content"] and restored["tool_calls"] == raw["tool_calls"],
        "stub_kept": stub == {"role": "assistant", "content": ta._DEGENERATE_CONTENT_STUB},
        "markup_kept": markup == stored(markup_reply),
        "new_game_kept": new_game == stored(raw),
        "tool_untouched": tool_untouched,
        "stats": {k: rh.STATS[k] - before[k] for k in ("replies", "assistant_appends", "fields_restored",
                                                        "markup_skipped", "errors")},
        "last_error": rh.STATS["last_error"],
    }


def compaction_live(ta, scratch: Path) -> dict:
    """A 40-turn synthetic game on a REAL ToolAgent: Franzen's plain trim (the innermost __wrapped__) against the
    installed wrappers, at an eviction and without one. Runs in the child."""
    import base64

    import inference.agent.compaction as cmod
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (640, 640), (12, 34, 56)).save(buf, format="PNG")
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}
    agent = ta.ToolAgent(dispatch_index=1)
    game = scratch / "compaction_game"
    game.mkdir(parents=True, exist_ok=True)
    ta.ToolAgent._ensure_session(agent, game / "ka59-38d34dbb_p0_tool_runtime_state.json")
    boiler = [f"Standing instruction {k}: use the python tool, keep its output compact, batch reliable sequences."
              for k in range(6)]
    msgs = [{"role": "system", "content": agent._system_prompt}]
    for i in range(40):
        text = f"The code executed 1 action in the previous sequence.\nExecuted actions: UP.\nCurrent state: step {i}, level 1.\n"
        msgs.append({"role": "user", "content": [{"type": "text", "text": text + "\n".join(boiler)}, img]})
        msgs.append({"role": "assistant", "reasoning_content": f"turn {i} " + "r" * 7500,
                     "tool_calls": [{"id": f"c{i}", "type": "function",
                                     "function": {"name": "python", "arguments": json.dumps({"code": f"action(['UP'])  # {i}"})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}: the block moved up"})
    msgs.append({"role": "user", "content": [{"type": "text", "text": "Current state: step 40, level 1.\n" + "\n".join(boiler)}, img]})
    snapshot = copy.deepcopy(msgs)
    solved_on = bool(getattr(ta.ToolAgent, "_solved_levels_installed", False))
    if solved_on:
        # both levers at one eviction: compaction rewrites the history underneath, then the pin is spliced
        import inference.agent.solved_levels as sl
        sl._state(agent)["records"].append({"level": 1, "n_actions": 12, "attempt": ["UP", "LEFT"], "reasoning": "r",
                                            "rule": "the block must reach the red cell; UP then LEFT", "asks": 1, "checks": 1})
    full = agent._estimate_request_input_tokens(msgs, tools=None)
    budget = int(full * 0.8)
    agent._context_budget_tokens = budget
    plain_fn = ta.ToolAgent._trim_messages_for_context
    while hasattr(plain_fn, "__wrapped__"):
        plain_fn = plain_fn.__wrapped__
    plain = plain_fn(agent, msgs, tools=None, preserve_recent=1)
    out = ta.ToolAgent._trim_messages_for_context(agent, msgs, tools=None, preserve_recent=1)
    est = agent._estimate_request_input_tokens(out, tools=None)
    assistants = [m for m in out if m.get("role") == "assistant"]
    users = [m for m in out[1:] if m.get("role") == "user"]
    has_img = lambda m: isinstance(m.get("content"), list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])  # noqa: E731
    text = lambda m: m["content"] if isinstance(m["content"], str) else "\n".join(  # noqa: E731
        p.get("text", "") for p in m["content"] if isinstance(p, dict) and p.get("type") == "text")
    short = [msgs[0], msgs[1], msgs[2], msgs[3], msgs[-1]]
    agent._context_budget_tokens = 10 ** 7
    same = ta.ToolAgent._trim_messages_for_context(agent, short, tools=None, preserve_recent=1)
    report = game / "ka59-38d34dbb_p0_compaction.json"
    return {
        "evicted": len(plain) < len(msgs), "kept_plain": len(plain), "kept_compacted": len(out),
        "est": est, "budget": budget, "fits": est <= budget,
        "newest_reasoning_kept": bool(assistants) and bool(assistants[-1].get("reasoning_content")),
        "older_reasoning_stripped": any(not m.get("reasoning_content") and m.get("tool_calls") for m in assistants),
        "newest_opener_intact": out[-1] == msgs[-1],
        "old_opener_compacted": bool(users) and not has_img(users[0]) and cmod.IMAGE_NOTE in text(users[0])
                                and cmod.BOILERPLATE_NOTE in text(users[0]) and "Current state: step" in text(users[0]),
        "no_eviction_untouched": len(same) == len(short) and all(a is b for a, b in zip(same, short)),
        "input_unmutated": msgs == snapshot,
        "system_consistent": out[0]["content"] == agent._system_prompt
                             and (not solved_on or "the block must reach the red cell" in out[0]["content"]),
        "report_written": report.is_file() and bool(json.loads(report.read_text(encoding="utf-8"))["events"]),
        "errors": cmod.STATS["errors"], "last_error": cmod.STATS["last_error"],
    }


def schedidx_live(ta) -> dict:
    """Price snapshots through the REAL _PriorityGate (the patched tree, the notebook's exported env) and let its
    own _pump choose between two waiting games. Runs in the child."""
    import time as _time

    import inference.agent.priority_index as pidx
    from inference.agent.priority_scheduler import PrioritySnapshot

    table = pidx.load_table()
    now = _time.monotonic()
    gate = ta._PriorityGate(10)
    gate.configure_clock(now, now + 4 * 3600)
    snap = lambda level, tokens, total=6: PrioritySnapshot(level, int(tokens / 800), float(tokens), 1.0, total)  # noqa: E731
    stuck, deep, fresh_l1 = snap(1, 120e3), snap(4, 10e3), snap(1, 0)
    price = lambda s, at=now: gate._snapshot_priority(s, at)  # noqa: E731
    expected = {name: max(1, int(table.value(s.level, s.total_levels, s.tokens, 4 * 3600 * pidx.DEFAULT_STREAM_TPS)
                                 * pidx.SCALE)) for name, s in (("stuck", stuck), ("deep", deep), ("fresh_l1", fresh_l1))}
    got = {"stuck": price(stuck), "deep": price(deep), "fresh_l1": price(fresh_l1)}
    franzen = ta._PriorityGate._snapshot_priority.__wrapped__(gate, deep, now)
    near_end = price(fresh_l1, now + 4 * 3600 - 300)            # 5 minutes left: long horizons are dropped
    # the gate's own pump: two waiting games, one free slot -> the higher index is admitted
    with gate._cond:                       # the real callers (release, handover) pump under the gate's lock
        gate._free, gate._waiting, gate._snapshots = 1, [(-1, 101), (-1, 102)], {101: stuck, 102: deep}
        gate._pump()
    return {
        "got": got, "expected": expected, "franzen_deep": franzen, "near_end_fresh_l1": near_end,
        "refresh_on": ta._priority_refresh_enabled(),
        "levels_known": bool(ta._priority_level_options()["normalize_score"] or ta._priority_level_options()["tail_lookup"]),
        "pump_admits_deep": 102 in gate._admitted and 101 not in gate._admitted,
        "cells": len(table.rate), "stats": dict(pidx.STATS),
    }


@contextlib.contextmanager
def windows_bootstrap(scratch: Path):
    """The sandbox bootstrap (~66K chars) is over Windows' 32,767-char command line, so here the child runs it from
    a file; on Kaggle's Linux it goes through `-c` as written."""
    import subprocess as _sp

    import inference.agent.python_tool_sandbox as sb

    boot = scratch / "sandbox_bootstrap.py"
    boot.write_text(sb._SANDBOX_BOOTSTRAP, encoding="utf-8")
    real_popen = _sp.Popen

    def popen(args, *a, **kw):
        args = list(args)
        if "-c" in args:
            i = args.index("-c")
            args[i:i + 2] = [str(boot)]
        kw.pop("start_new_session", None)        # POSIX-only
        return real_popen(args, *a, **kw)

    _sp.Popen = popen
    try:
        yield sb
    finally:
        _sp.Popen = real_popen


class FakeCorridor:
    """A 2x5 board for the assay checks: X walks along row 0 and RIGHT is blocked by a wall after col 2, which no
    recorded move ever reached. History: `moves` alternating RIGHT/LEFT between cols 0 and 1 on level 1."""

    WALL = 2

    def __init__(self, moves: int):
        self.col, self.step, self.calls = 0, 0, []
        self.history = [{"action": "", "frame": self.frame(), "result": {}}]
        for i in range(moves):
            self.apply("RIGHT" if i % 2 == 0 else "LEFT")

    def frame(self) -> dict:
        rows = ["." * self.col + "X" + "." * (4 - self.col), "....."]
        return {"ascii": "\n".join(rows), "step": self.step, "level": 1, "shape": [2, 5],
                "grid": [[1 if ch == "X" else 0 for ch in row] for row in rows]}

    def apply(self, name: str) -> bool:
        before = self.col
        if name == "RIGHT":
            self.col = min(self.col + 1, self.WALL)
        elif name == "LEFT":
            self.col = max(self.col - 1, 0)
        self.step += 1
        self.history.append({"action": name, "frame": self.frame(), "result": {}})
        return self.col != before

    def state(self) -> dict:
        return {"current_frame": self.frame(), "history": self.history, "valid_actions": ["LEFT", "RIGHT"]}

    def handler(self, actions, stale_after=None):
        names = [str(a.get("action")) for a in actions]
        self.calls.append(names)
        changed = [self.apply(n) for n in names]
        return {"action_result": {"executed": True, "executed_actions": names, "gameplay_changed": any(changed)},
                "state": self.state()}


ASSAY_STEP = ("def step(board, action):\n"
              "    col = board[0].index('X')\n"
              "    col = col + 1 if action == 'RIGHT' else max(col - 1, 0)\n"
              "    return ['.' * col + 'X' + '.' * (4 - col), board[1]]\n")


def assay_live(scratch: Path) -> dict:
    """Play the fake corridor through the REAL sandbox. Runs in every arm: without the lever, assay() does not
    exist and a long plan goes to the host as one batch."""
    out = {}
    with windows_bootstrap(scratch) as sb:
        def run(code: str, moves: int = 62):
            game = FakeCorridor(moves)
            res = sb.run_sandboxed_python(code=code, timeout_seconds=30, initial_state=game.state(),
                                          action_handler=game.handler)
            return res, game

        res, _ = run(ASSAY_STEP + "import json\nprint(json.dumps(assay(step)))")
        out["assay_good"] = str(res.get("stdout", "")).strip()[-300:] or str(res.get("error", ""))[-300:]
        res, _ = run("def step(board, action):\n    return board\nimport json\nprint(json.dumps(assay(step)))")
        out["assay_identity"] = str(res.get("stdout", "")).strip()[-400:] or str(res.get("error", ""))[-300:]
        res, game = run("action(['RIGHT', 'LEFT'])")
        out["no_step_plan"] = {"error": str(res.get("error", "")), "calls": game.calls}
        res, game = run("action('RIGHT')")
        out["no_step_single"] = {"error": str(res.get("error", ""))[-300:], "calls": game.calls}
        res, game = run(ASSAY_STEP + "action(['RIGHT', 'LEFT'])")
        out["checked_plan"] = {"error": str(res.get("error", ""))[-300:], "calls": game.calls}
        # X is at col 0 after 62 moves; RIGHT, RIGHT, RIGHT, LEFT hits the wall on the third move
        res, game = run(ASSAY_STEP + "action(['RIGHT', 'RIGHT', 'RIGHT', 'LEFT'])")
        out["deviation"] = {"error": str(res.get("error", "")), "calls": game.calls}
        res, game = run("action(['RIGHT', 'LEFT'])", moves=10)
        out["below_gate"] = {"error": str(res.get("error", ""))[-300:], "calls": game.calls}
    return out


class FakeArena:
    """A 16x16 board for the checkplan checks. X walks along row 8 between cols 4 and 9 (a wall stops RIGHT at 9,
    which no recorded move reached). Two interface cells change on every move: a timer bar on row 0 (inside the
    4-cell edge band) and a counter at (5, 9), inside the board, cycling 0-1-2 so that RIGHT and LEFT both produce
    each of its changes. X's own cells (8,5) and (8,6) also flip on every move, but differently for RIGHT and LEFT,
    so they must stay play area. Reaching `win_col` completes the level. History: `moves` alternating RIGHT/LEFT
    from col 5, so X is back at col 5 after an even number."""

    def __init__(self, moves: int, win_col: int | None = None):
        self.col, self.step, self.level, self.win_col, self.calls = 5, 0, 1, win_col, []
        self.history = [{"action": "", "frame": self.frame(), "result": {}}]
        for i in range(moves):
            self.apply("RIGHT" if i % 2 == 0 else "LEFT")

    def frame(self) -> dict:
        rows = [["." for _ in range(16)] for _ in range(16)]
        for c in range(self.step % 16):
            rows[0][c] = "#"
        rows[5][9] = "012"[self.step % 3]
        rows[8][self.col] = "X"
        text = ["".join(r) for r in rows]
        return {"ascii": "\n".join(text), "step": self.step, "level": self.level, "shape": [16, 16],
                "grid": [[ord(ch) % 16 for ch in row] for row in text]}

    def apply(self, name: str) -> dict:
        before = self.col
        if name == "RIGHT":
            self.col = min(self.col + 1, 9)
        elif name == "LEFT":
            self.col = max(self.col - 1, 4)
        self.step += 1
        won = self.win_col is not None and self.col == self.win_col
        if won:
            self.level += 1
        result = {"gameplay_changed": self.col != before, "level_completed": won}
        self.history.append({"action": name, "frame": self.frame(), "result": result})
        return result

    def state(self) -> dict:
        return {"current_frame": self.frame(), "history": self.history, "valid_actions": ["LEFT", "RIGHT"]}

    def handler(self, actions, stale_after=None):
        names = [str(a.get("action")) for a in actions]
        self.calls.append(names)
        results = [self.apply(n) for n in names]
        return {"action_result": {"executed": True, "executed_actions": names,
                                  "gameplay_changed": any(r["gameplay_changed"] for r in results),
                                  "level_completed": any(r["level_completed"] for r in results)},
                "state": self.state()}


CHECKPLAN_STEP = ("def step(board, action):\n"
                  "    rows = list(board)\n"
                  "    c = rows[8].index('X')\n"
                  "    n = c + 1 if action == 'RIGHT' else c - 1\n"
                  "    row = rows[8][:c] + '.' + rows[8][c + 1:]\n"
                  "    rows[8] = row[:n] + 'X' + row[n + 1:]\n"
                  "    return rows\n")
IDENTITY_STEP = "def step(board, action):\n    return board\n"


def checkplan_live(scratch: Path) -> dict:
    """Play the fake arena through the REAL sandbox. Runs in every arm: without the lever checked_plan() does not
    exist. The model's step() moves X only, so every timer and counter change is an interface difference."""
    out = {}
    with windows_bootstrap(scratch) as sb:
        def run(code: str, moves: int = 62, win_col: int | None = None):
            game = FakeArena(moves, win_col)
            res = sb.run_sandboxed_python(code=code, timeout_seconds=30, initial_state=game.state(),
                                          action_handler=game.handler)
            text = str(res.get("stdout", "")) + str(res.get("error", "") or "")
            return {"out": text.strip()[-700:], "calls": game.calls}

        out["assay_good"] = run(CHECKPLAN_STEP + "import json\nprint(json.dumps(assay(step)))")
        out["assay_identity"] = run(IDENTITY_STEP + "import json\nprint(json.dumps(assay(step)))")
        out["plan_ok"] = run(CHECKPLAN_STEP + "r = checked_plan(['RIGHT', 'LEFT'], step)\nprint('EXEC', r['executed'])")
        # X at col 5: four RIGHTs reach the wall at 9, the fifth changes nothing that step() predicted
        out["plan_stop"] = run(CHECKPLAN_STEP + "checked_plan(['RIGHT'] * 5 + ['LEFT'], step)")
        out["plan_refused"] = run(IDENTITY_STEP + "checked_plan(['RIGHT', 'LEFT'], step)")
        out["goal_falsified"] = run(CHECKPLAN_STEP + "r = checked_plan(['RIGHT', 'RIGHT'], step, goal=lambda b: "
                                    "b[8][7] == 'X')\nprint('FALSIFIED', r.get('goal_falsified'))")
        out["level_cleared"] = run(CHECKPLAN_STEP + "checked_plan(['RIGHT'] * 3, step)", win_col=7)
        # two recorded moves are too few to judge step(): the plan runs, and the per-action check still stops it
        out["few_moves"] = run(IDENTITY_STEP + "checked_plan(['RIGHT', 'LEFT'], step)", moves=2)
        out["plain_batch"] = run("action(['RIGHT', 'LEFT'])")
    return out


def brief_live(ta, scratch: Path) -> dict:
    """Thirteen openers through the REAL prompt builder, in a fixed order (the streak carries across them). Runs in
    every arm: without the lever no opener carries the line. Also reports whether the system prompt describes the
    checkplan helpers."""
    from inference.agent.runtime_state import Frame, HistoryEntry

    grid = tuple(tuple(0 for _ in range(64)) for _ in range(64))
    agent = ta.ToolAgent(dispatch_index=0)
    ta.ToolAgent._ensure_session(agent, scratch / "brief_game" / "ls20-9607627b_p0_tool_runtime_state.json")
    agent._history_messages = []
    worked = {"executed_count": 2, "executed_actions": ["UP", "UP"], "gameplay_changed": True, "board_changed": True,
              "level": 1}
    stop_tool = {"role": "tool", "content": "[checked_plan] stopped after action 1 of 3 (UP): the board differs"}
    cases = [
        ("worked", worked, None), ("worked", worked, None), ("worked", worked, None),
        ("streak", worked, None), ("worked", worked, None),
        ("no_change", {**worked, "gameplay_changed": False}, None),
        ("level_change", {**worked, "level_transition": True, "level_completed": True, "level": 2}, None),
        ("noop_stop", {**worked, "no_op_stops": [{"action": "UP", "index": 2, "skipped": []}]}, None),
        ("game_over", {**worked, "game_over": True}, None),
        ("plan_stop", worked, [{"role": "user", "content": "opener"}, {"role": "assistant", "content": "x"}, stop_tool]),
        ("old_stop", worked, [stop_tool, {"role": "user", "content": "opener"}, {"role": "assistant", "content": "x"}]),
        ("stale", {**worked, "stale": True}, None),
        ("none", None, None),
    ]
    flags = []
    for i, (_, summary, history) in enumerate(cases, 1):
        if history is not None:
            agent._history_messages = history
        prompt = ta.ToolAgent._build_user_prompt(
            agent, i, valid_actions=["UP", "DOWN"], current_frame=Frame(grid=grid, step=i, level=1),
            history_entries=[HistoryEntry("", Frame(grid=grid, step=0, level=1))], previous_step_summary=summary)
        flags.append(prompt.rstrip().endswith("reason in depth only about anything that differs from what you expected."))
        agent._history_messages = []
    try:
        import inference.agent.plan_tools as pt
        described = pt.CHECKPLAN_PROMPT in agent._system_prompt
        stats = {k: pt.STATS[k] for k in ("errors", "last_error", "prompts_extended")}
    except ImportError:
        described, stats = False, {"errors": 0, "last_error": "", "prompts_extended": 0}
    return {"names": [c[0] for c in cases], "flags": flags, "described": described,
            "qualname": ta.ToolAgent._build_user_prompt.__qualname__, "stats": stats}


def lean_live(ta, scratch: Path, chain: list[str]) -> dict:
    """A game's first opener and a later one through the REAL prompt builder (every wrapper), plus the later one
    through Franzen's own builder alone. Runs in every arm: the lever's exact lines must still occur in the patched
    harness's opener, or the lever would silently remove nothing."""
    import importlib.util

    from inference.agent.runtime_state import Frame, HistoryEntry

    try:
        import inference.agent.lean_prompts as lp
    except ImportError:                     # arms without levers.patch: read the line list from the lever source
        spec = importlib.util.spec_from_file_location("lean_prompts_src", HERE / "levers" / "lean_prompts.py")
        lp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lp)
    grid = tuple(tuple(0 for _ in range(64)) for _ in range(64))
    agent = ta.ToolAgent(dispatch_index=0)
    ta.ToolAgent._ensure_session(agent, scratch / "lean_game" / "tr87-cd924810_p0_tool_runtime_state.json")
    agent._history_messages = []
    later = {"executed_count": 2, "executed_actions": ["UP", "MOUSE"], "gameplay_changed": True,
             "board_changed": True, "level": 1}
    kwargs = dict(valid_actions=["UP", "DOWN", "MOUSE"], current_frame=Frame(grid=grid, step=3, level=1),
                  history_entries=[HistoryEntry("", Frame(grid=grid, step=0, level=1))])
    first = ta.ToolAgent._build_user_prompt(agent, 0, **{**kwargs, "previous_step_summary": None})
    second = ta.ToolAgent._build_user_prompt(agent, 3, **{**kwargs, "previous_step_summary": later})
    base = ta.ToolAgent._build_user_prompt
    while getattr(base, "__wrapped__", None) is not None:
        base = base.__wrapped__
    base_second = base(agent, 3, **{**kwargs, "previous_step_summary": later})
    # Franzen's first opener says "Ground yourself..." where later ones say "Focus on what changed...", so the first
    # opener is compared with his own first opener, not with all ten lines
    base_first = base(agent, 0, **{**kwargs, "previous_step_summary": None})
    first_lines, second_lines, base_lines = (set(p.split("\n")) for p in (first, second, base_second))
    stats = dict(getattr(lp, "STATS", {})) if getattr(ta.ToolAgent, "_lean_openers_installed", False) else {}
    return {"installed": bool(getattr(ta.ToolAgent, "_lean_openers_installed", False)),
            "in_chain": any(q.startswith("lean_prompts") for q in chain),
            "standing_in_base": [ln in base_lines for ln in lp.STANDING_LINES],
            "first_has": sum(ln in first_lines for ln in lp.STANDING_LINES),
            "first_expected": sum(ln in set(base_first.split("\n")) for ln in lp.STANDING_LINES),
            "second_has": sum(ln in second_lines for ln in lp.STANDING_LINES),
            "n_lines": len(lp.STANDING_LINES),
            "second_dynamic": all(any(ln.startswith(p) for ln in second_lines)
                                  for p in ("The code executed 2 actions", "Current state:", "Valid actions right now:")),
            "chars": [len(base_second), len(second)],
            "stats": {k: stats.get(k) for k in ("full_openers", "lean_openers", "lines_removed", "errors", "last_error")}}


def truthfix_live(scratch: Path) -> dict:
    """Run the REAL sandbox (the patched bootstrap, in a child process) on the two failures `truthfix` targets.
    Runs in every arm: without the lever the old behaviour must reproduce (no note, the JSON TypeError).
    The bootstrap (~66K chars) is over Windows' 32,767-char command line, so it runs from a file here; on
    Kaggle's Linux it goes through `-c` as written."""
    import subprocess as _sp

    import inference.agent.python_tool_sandbox as sb

    boot = scratch / "sandbox_bootstrap.py"
    boot.write_text(sb._SANDBOX_BOOTSTRAP, encoding="utf-8")
    real_popen = _sp.Popen

    def popen(args, *a, **kw):
        args = list(args)
        if "-c" in args:
            i = args.index("-c")
            args[i:i + 2] = [str(boot)]
        kw.pop("start_new_session", None)        # POSIX-only
        return real_popen(args, *a, **kw)

    no_action = lambda *a, **k: {}  # noqa: E731
    _sp.Popen = popen
    try:
        ne = sb.run_sandboxed_python(code="print(cur)", timeout_seconds=20, initial_state={}, action_handler=no_action)
        js = sb.run_sandboxed_python(
            code="import json\nprint(json.dumps(last_animation_timeline))", timeout_seconds=20, initial_state={},
            action_handler=no_action,
            animation_handler=lambda req: {"steps": [{"t": 1, "changed": 3}]} if req.get("kind") == "timeline" else [])
        ok_run = sb.run_sandboxed_python(code="x = 2\nprint(x * 21)", timeout_seconds=20, initial_state={},
                                         action_handler=no_action)
    finally:
        _sp.Popen = real_popen
    return {
        "sandbox_ran": "42" in str(ok_run.get("stdout", "")) and not ok_run.get("error"),
        "nameerror": "NameError" in str(ne.get("error", "")),
        "nameerror_note": "fresh namespace" in str(ne.get("error", "")),
        "json_ok": not js.get("error") and '"steps"' in str(js.get("stdout", "")),
        "json_text": str(js.get("error") or js.get("stdout", ""))[-200:],
    }


class RetroArena:
    """A 16x16 board in real ARC letters for lever retro: background W, a 2-cell player R on row 8 between cols 4 and
    9 (a wall stops it), a timer bar B on row 0 and a counter at (5, 9) cycling b/S/Y. The handler stands in for the
    patched host: it runs a batch in order, checks each action's `expect` and stops at the first miss with
    stop_reason prediction_mismatch, as the solver half does. History: `moves` alternating RIGHT/LEFT from col 5."""

    def __init__(self, moves: int = 12):
        self.col, self.step, self.level, self.calls = 5, 0, 1, []
        self.history = [{"action": "", "frame": self.frame(), "result": {}}]
        for i in range(moves):
            self.apply("RIGHT" if i % 2 == 0 else "LEFT")

    def frame(self) -> dict:
        from inference.utils.grid_utils import ARC_COLOR_CHARS

        rows = [["W"] * 16 for _ in range(16)]
        for c in range(self.step % 16):
            rows[0][c] = "B"
        rows[5][9] = "bSY"[self.step % 3]
        rows[8][self.col] = rows[8][self.col + 1] = "R"
        text = ["".join(r) for r in rows]
        return {"ascii": "\n".join(text), "step": self.step, "level": self.level, "shape": [16, 16],
                "grid": [[ARC_COLOR_CHARS.index(ch) for ch in row] for row in text]}

    def apply(self, name: str) -> dict:
        before = self.col
        self.col = min(self.col + 1, 9) if name == "RIGHT" else max(self.col - 1, 4) if name == "LEFT" else self.col
        self.step += 1
        result = {"gameplay_changed": self.col != before}
        self.history.append({"action": name, "frame": self.frame(), "result": result})
        return result

    def state(self) -> dict:
        return {"current_frame": self.frame(), "history": self.history, "valid_actions": ["LEFT", "RIGHT"]}

    def handler(self, actions, stale_after=None):
        self.calls.append(actions)
        done = []
        for a in actions:
            self.apply(str(a.get("action")))
            done.append(a.get("action"))
            rows = self.frame()["ascii"].splitlines()
            misses = [f"({r},{c})" for r, c, v in a.get("expect") or [] if rows[r][c] != v]
            if misses:
                return {"action_result": {"executed": True, "executed_actions": done, "stop_reason": "prediction_mismatch",
                                          "stop_detail": "MISMATCH " + ",".join(misses)}, "state": self.state()}
        return {"action_result": {"executed": True, "executed_actions": done, "gameplay_changed": True},
                "state": self.state()}


RETRO_STEP = ("def step(board, action):\n"
              "    rows = list(board)\n"
              "    c = rows[8].index('R')\n"
              "    n = min(c + 1, 9) if action == 'RIGHT' else max(c - 1, 4)\n"
              "    rows[8] = 'W' * n + 'RR' + 'W' * (14 - n)\n"
              "    return rows\n")


def retro_sandbox_live(scratch: Path) -> dict:
    """Lever retro's sandbox half through the REAL sandbox. Runs in every arm: without the lever an action's `expect`
    never reaches the host and the helpers do not exist."""
    out = {}
    with windows_bootstrap(scratch) as sb:
        def run(code: str):
            game = RetroArena()
            res = sb.run_sandboxed_python(code=code, timeout_seconds=30, initial_state=game.state(),
                                          action_handler=game.handler)
            text = str(res.get("stdout", "")) + str(res.get("error", "") or "")
            return {"out": text.strip()[-700:], "calls": game.calls}

        out["expect"] = run("action([{'action': 'RIGHT', 'expect': [[8, 7, 'R']]}, "
                            "{'action': 'LEFT', 'expect': {(8, 5): 8}, 'expect_level': 1}])")
        out["bad_letter"] = run("action([{'action': 'RIGHT', 'expect': [[8, 7, 'Z']]}])")
        out["mismatch"] = run("try:\n    action([{'action': 'RIGHT', 'expect': [[8, 7, 'R']]}, {'action': 'RIGHT', "
                              "'expect': [[8, 3, 'R']]}, 'LEFT'])\nexcept Exception:\n    print('SWALLOWED')\n"
                              "print('AFTER')")
        out["plain"] = run("action(['RIGHT', 'LEFT'])")
        out["objects"] = run("print([(o['color'], o['bbox'], o['size']) for o in board_objects()])")
        out["cell_diff"] = run("print(cell_diff())")
        out["level_moves"] = run("print('MOVES', len(level_moves()))")
        out["retro_good"] = run(RETRO_STEP + "import json\nprint(json.dumps(retrodict(step)))")
        out["retro_identity"] = run(IDENTITY_STEP + "import json\nprint(json.dumps(retrodict(step)))")
    return out


class RetroHostGame:
    """A 64x64 game for the real step_env: a 1-cell player R on row 30 of a W board, at col 10; RIGHT/LEFT
    (ACTION4/ACTION3) move it one cell."""

    def __init__(self):
        self.col, self.number_of_levels, self.game_run = 10, 3, None
        self._refresh()

    def grid(self) -> list[list[int]]:
        from inference.utils.grid_utils import ARC_COLOR_CHARS

        grid = [[ARC_COLOR_CHARS.index("W")] * 64 for _ in range(64)]
        grid[30][self.col] = ARC_COLOR_CHARS.index("R")
        return grid

    def _refresh(self):
        from types import SimpleNamespace

        import arcengine

        self.current_state = SimpleNamespace(
            raw=SimpleNamespace(state=arcengine.GameState.NOT_FINISHED), frame=SimpleNamespace(data=self.grid()),
            levels_completed=0, won=False,
            available_actions=[arcengine.GameAction.ACTION3.value, arcengine.GameAction.ACTION4.value])

    def move(self, action):
        import arcengine
        import inference.framework.solver as solver

        before = self.col
        self.col += 1 if action.id == arcengine.GameAction.ACTION4 else -1
        self._refresh()
        return {"executed": True, "action_display": solver._format_action_display(action.id.name, dict(action.data)),
                "gameplay_changed": self.col != before, "board_changed": True, "level_completed": False,
                "game_over": False, "run_complete": False}


def retro_fake_session(state_path: Path):
    """(the REAL patched _HarnessGameSession around a RetroHostGame, the game)."""
    import inference.framework.solver as solver

    game = RetroHostGame()
    s = object.__new__(solver._HarnessGameSession)
    s.game, s.action_guard_hook = game, None
    s.state_path = state_path
    s.should_stop, s.write_viewer_payload, s.timing_payload = (lambda: False), (lambda: None), (lambda: {})
    s._execute_action = lambda action, batch_index, batch_size, flush_viewer_payload: game.move(action)
    return s, game


def retro_host_live() -> dict:
    """Lever retro's solver half: the REAL patched step_env on a fake game session (a 1-cell player on row 30 of a
    64x64 board). Runs in every arm: without the lever an `expect` is ignored and every batch runs to its end."""
    import inference.framework.solver as solver
    from inference.utils.grid_utils import ARC_COLOR_CHARS

    def run(actions):
        s, game = retro_fake_session(Path("runtime/ls20-9607627b_p0_tool_runtime_state.json"))
        res = s.step_env({"actions": actions})
        return {"executed_count": res.get("executed_count", 0), "stop_reason": res.get("stop_reason"),
                "stop_detail": str(res.get("stop_detail") or res.get("error") or ""), "col": game.col}

    saved = solver._engine_action_names
    solver._engine_action_names = lambda game: []           # only the error payload reads it
    try:
        out = {
            "plain": run([{"action": "RIGHT"}, {"action": "RIGHT"}]),
            "match": run([{"action": "RIGHT", "expect": [[30, 11, "R"]]}, {"action": "RIGHT", "expect": [[30, 12, "R"]]}]),
            "second_fails": run([{"action": "RIGHT", "expect": [[30, 11, "R"]]}, {"action": "RIGHT", "expect": [[30, 11, "R"]]},
                                 {"action": "RIGHT"}]),
            "level_not_reached": run([{"action": "RIGHT", "expect_level": 2}, {"action": "RIGHT"}]),
            "bad_letter": run([{"action": "RIGHT", "expect": [[30, 11, "Z"]]}]),
        }
    finally:
        solver._engine_action_names = saved
    try:
        from inference.agent import retro

        out["colors_agree"] = retro.COLOR_CHARS == ARC_COLOR_CHARS
        out["stats"] = {k: retro.STATS[k] for k in ("expect_batches", "expect_checked", "expect_matched", "mismatches",
                                                     "expect_errors")}
        out["per_game"] = dict(retro.PER_GAME.get("ls20-9607627b_p0_tool_runtime_state.json") or {}) or None
    except ImportError:
        out["colors_agree"], out["stats"], out["per_game"] = None, {}, None
    return out


def retro_chain_live(ta, scratch: Path) -> dict:
    """The whole path of an `expect`, each side of which the three checks above stub out: model code in the REAL
    sandbox -> the REAL ToolAgent._run_python_tool (its _normalize_python_actions and _compact_action_result) -> the
    REAL patched step_env on a fake game -> PredictionMismatchError back in the sandbox. sched-notes-retro-eval v1
    (2026-10-16) passed those three while ToolAgent's normalizer dropped every `expect` in between: 60 calls in two
    logged games, not one checked. Runs in every arm: without the lever every batch runs to its end."""
    import inference.framework.solver as solver
    from inference.agent.runtime_state import Frame, HistoryEntry, write_runtime_state

    agent = ta.ToolAgent(dispatch_index=0)
    out = {}
    saved = solver._engine_action_names
    solver._engine_action_names = lambda game: []           # only the error payload reads it
    try:
        with windows_bootstrap(scratch):
            for name, code in (
                ("match", "r = action([{'action': 'RIGHT', 'expect': [[30, 11, 'R']]}, "
                          "{'action': 'RIGHT', 'expect': [[30, 12, 'R']], 'expect_level': 1}])\n"
                          "print('STOP', r.get('stop_reason'), r.get('executed_count'))"),
                ("mismatch", "try:\n    action([{'action': 'RIGHT', 'expect': [[30, 11, 'R']]}, "
                             "{'action': 'RIGHT', 'expect': [[30, 11, 'R']]}, 'RIGHT'])\n"
                             "except Exception:\n    print('SWALLOWED')\nprint('AFTER')"),
            ):
                # its own game name, so the host check's per-game counters stay its own
                state_path = scratch / f"retro_chain_{name}" / "zz99-chain_p0_tool_runtime_state.json"
                session, game = retro_fake_session(state_path)
                start = Frame(grid=tuple(tuple(r) for r in game.grid()), step=0, level=1)
                write_runtime_state(state_path, current_frame=start, history=[HistoryEntry("", start)])
                agent._step_env_callback = session.step_env
                agent._current_valid_actions = ["LEFT", "RIGHT"]
                res = agent._run_python_tool(state_path, {"code": code})
                out[name] = {"text": str(res.content)[-900:], "col": game.col}
    finally:
        solver._engine_action_names = saved
    try:
        from inference.agent import retro

        out["forwarded"] = retro.STATS.get("expect_forwarded")
    except ImportError:
        out["forwarded"] = None
    return out


def retro_agent_live(ta, scratch: Path) -> dict:
    """Lever retro's agent half through the REAL ToolAgent: the system prompt, the python tool's schema and openers
    built by the real prompt builder (every wrapper). Runs in every arm: each text the lever replaces must still occur
    exactly once in Franzen's own prompt, tool schema and opener, or the lever would silently change nothing."""
    import importlib.util

    from inference.agent.runtime_state import Frame, HistoryEntry

    installed = bool(getattr(ta.ToolAgent, "_retro_installed", False))
    if installed:
        import inference.agent.retro as rt
    else:                                   # arms without the lever: read the texts from the lever source
        spec = importlib.util.spec_from_file_location("retro_src", HERE / "levers" / "retro.py")
        rt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rt)

    def unwrapped(fn):
        while getattr(fn, "__wrapped__", None) is not None:
            fn = fn.__wrapped__
        return fn

    agent = ta.ToolAgent(dispatch_index=0)
    state_path = scratch / "retro_game" / "ls20-9607627b_p0_tool_runtime_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)      # on Kaggle the game's runtime dir already exists
    ta.ToolAgent._ensure_session(agent, state_path)
    agent._history_messages = []
    base_system = ta._build_system_prompt(tool_output_tokens=agent._tool_output_tokens)
    base_tool = unwrapped(ta.ToolAgent._tools)(agent, state_path)[0]["function"]
    tool = ta.ToolAgent._tools(agent, state_path)[0]["function"]
    out = {
        "installed": installed,
        "colors_agree": rt.COLOR_CHARS == __import__("inference.utils.grid_utils", fromlist=["x"]).ARC_COLOR_CHARS,
        "system_anchors": [base_system.count(old) for old, _ in rt.SYSTEM_EDITS],
        "tool_anchors": [base_tool["description"].count(old) for old, _ in rt.TOOL_EDITS]
                        + [base_tool["parameters"]["properties"]["code"]["description"].count(old) for old, _ in rt.CODE_EDITS],
        "system_new": [new in agent._system_prompt for _, new in rt.SYSTEM_EDITS],
        # an edit that appends to its old text (C1) leaves the old text in place by design
        "system_old": [old in agent._system_prompt and old not in new for old, new in rt.SYSTEM_EDITS],
        "method": rt.METHOD_PROMPT in agent._system_prompt,
        "tool_new": [new in tool["description"] for _, new in rt.TOOL_EDITS]
                    + [new in tool["parameters"]["properties"]["code"]["description"] for _, new in rt.CODE_EDITS],
    }

    def grid(col: int, bar: int = 0) -> tuple:
        rows = [[0] * 64 for _ in range(64)]
        rows[30][col] = 8
        for c in range(bar):
            rows[0][c] = 5                          # a timer in the edge band
        return tuple(tuple(r) for r in rows)

    def opener(n, frame, history, summary):
        return ta.ToolAgent._build_user_prompt(agent, n, valid_actions=["LEFT", "RIGHT"], current_frame=frame,
                                               history_entries=history, previous_step_summary=summary)

    base_opener = unwrapped(ta.ToolAgent._build_user_prompt)(
        agent, 1, valid_actions=["LEFT", "RIGHT"], current_frame=Frame(grid=grid(10), step=0, level=1),
        history_entries=[HistoryEntry("", Frame(grid=grid(10), step=0, level=1))], previous_step_summary=None)
    out["opener_anchors"] = [base_opener.count(old) for old, _ in rt.OPENER_EDITS]
    # level 1 starts with the player at col 10; two RIGHTs, then a LEFT and a RIGHT... and back to col 10
    h = [HistoryEntry("", Frame(grid=grid(10), step=0, level=1))]
    for step, (name, col) in enumerate((("RIGHT", 11), ("RIGHT", 12)), 1):
        h.append(HistoryEntry(name, Frame(grid=grid(col, step), step=step, level=1), {"gameplay_changed": True}))
    moved = {"executed_count": 2, "executed_actions": ["RIGHT", "RIGHT"], "gameplay_changed": True,
             "board_changed": True, "level": 1}
    first = opener(2, h[-1].frame, list(h), moved)
    back = list(h) + [HistoryEntry("LEFT", Frame(grid=grid(10, 3), step=3, level=1), {"gameplay_changed": True})]
    snap_summary = {"executed_count": 1, "executed_actions": ["LEFT"], "gameplay_changed": True, "board_changed": True,
                    "level": 1}
    snap = opener(3, back[-1].frame, back, snap_summary)
    out["opener_new"] = [new in first for _, new in rt.OPENER_EDITS]
    out["opener_old"] = [old in first for old, _ in rt.OPENER_EDITS]
    out["snap_fires"] = rt.SNAPBACK_LINE in snap
    out["snap_first_quiet"] = rt.SNAPBACK_LINE not in first
    # the same snap explained by the model's own RESET, or by a reported game over, says nothing
    agent.__dict__.get("_retro", {})["prev_frame"] = h[-1].frame
    reset = opener(4, back[-1].frame, back, {**snap_summary, "executed_actions": ["RESET"]})
    agent.__dict__.get("_retro", {})["prev_frame"] = h[-1].frame
    died = opener(5, back[-1].frame, back, {**snap_summary, "game_over": True})
    out["snap_quiet_on_reset_or_death"] = rt.SNAPBACK_LINE not in reset and rt.SNAPBACK_LINE not in died
    # escalation on level 2: a fresh level is quiet; ~70K tokens gives tier 1 in full, then a one-line reminder;
    # ~110K adds tier 2; two RESETs of the model's own on a fresh level 3 give tier 1 with no token spend
    l2 = list(back) + [HistoryEntry("RIGHT", Frame(grid=grid(20), step=6, level=2), {"level_completed": True})]
    agent._session_generated_tokens = 200_000
    up = {"executed_count": 1, "executed_actions": ["RIGHT"], "gameplay_changed": True, "board_changed": True,
          "level": 2, "level_transition": True, "level_completed": True}
    fresh = opener(6, l2[-1].frame, l2, up)
    step2 = {**moved, "level": 2}
    agent._session_generated_tokens = 230_000
    early = opener(7, l2[-1].frame, l2, step2)
    agent._session_generated_tokens = 270_000
    tier1 = opener(8, l2[-1].frame, l2, step2)
    again = opener(9, l2[-1].frame, l2, step2)
    agent._session_generated_tokens = 310_000
    tier2 = opener(10, l2[-1].frame, l2, step2)
    again2 = opener(11, l2[-1].frame, l2, step2)
    head1, head2 = rt.ESCALATION_1.split("~{tokens}")[0], rt.ESCALATION_2[:30]
    out["escalation"] = {
        "fresh_quiet": "[ESCALATION" not in fresh and "[ESCALATION" not in early,
        "tier1_full": head1 in tier1 and "~70K tokens" in tier1 and head2 not in tier1,
        "tier1_reminder": head1 not in again and "[ESCALATION] still in force" in again,
        "tier2_adds": head2 in tier2 and head1 not in tier2,
        "tier2_reminder": "[ESCALATION 2] still in force" in again2 and head2 not in again2,
    }
    l3 = list(l2) + [HistoryEntry("RIGHT", Frame(grid=grid(30), step=12, level=3), {"level_completed": True})]
    up3 = {**up, "level": 3}
    opener(12, l3[-1].frame, l3, up3)
    l3 += [HistoryEntry("RESET", Frame(grid=grid(30), step=13, level=3), {"automatic": False}),
           HistoryEntry("RESET", Frame(grid=grid(30), step=14, level=3), {"automatic": True}),
           HistoryEntry("RESET", Frame(grid=grid(30), step=15, level=3), {"automatic": False})]
    by_resets = opener(13, l3[-1].frame, l3, {**moved, "level": 3, "executed_actions": ["RESET"]})
    out["escalation"]["resets_trigger"] = head1 in by_resets and "2 resets of yours" in by_resets
    if not installed:
        out["escalation"] = {k: ("[ESCALATION" in s) for k, s in (("any", tier1 + tier2 + by_resets),)}
    out["artifact"] = (state_path.parent / "ls20-9607627b_p0_retro.json").is_file()
    out["stats"] = {k: rt.STATS[k] for k in ("system_edits", "system_misses", "method_added", "tool_misses",
                                             "opener_misses", "snapbacks", "escalations_1", "escalations_2", "errors",
                                             "last_error")}
    out["qualname"] = ta.ToolAgent._build_user_prompt.__qualname__
    return out


KEEPDATA_STEPS = (
    # literal tables are kept (not a literal over the size cap, not a name the harness provides); a function that
    # reads one is retained
    ("s1", "MOVES = {'UP': (-1, 0), 'DOWN': (1, 0)}\nBTN = [(56, 12), (56, 16)]\nBIG = list(range(2000))\n"
           "history = [1, 2]\ndef move(p, d):\n    dr, dc = MOVES[d]\n    return (p[0] + dr, p[1] + dc)\n"
           "print('S1', move((5, 5), 'UP'))"),
    # the next call sees them, and the function that reads them
    ("s2", "print('S2', MOVES['DOWN'], BTN[1], move((5, 5), 'DOWN'))"),
    # an in-place edit is kept; a new literal joins
    ("s3", "BTN.append((56, 24))\npos = (3, 4)\nprint('S3', len(BTN))"),
    # a computed value and a loop target drop the names they rebind
    ("s4", "pos = current_frame.step\nfor MOVES in [1]:\n    pass\nprint('S4', pos)"),
    ("s5", "try:\n    print('S5 MOVES', MOVES)\nexcept NameError:\n    print('S5 no MOVES')\n"
           "try:\n    print('S5 pos', pos)\nexcept NameError:\n    print('S5 no pos')\nprint('S5 BTN', BTN)"),
    # data assigned before an error is still kept
    ("s6", "KEY = {'a': 1}\nraise ValueError('boom')"),
)


def keepdata_live(ta, scratch: Path) -> dict:
    """Lever keepdata through the whole real path: model code in the REAL sandbox -> the REAL
    ToolAgent._run_python_tool (its function retention and the lever's record) -> the next call's restore, then the
    real opener (_build_user_message) and a level transition through the real prompt builder. Runs in every arm:
    without the lever nothing but functions carries over, as upstream."""
    from inference.agent.runtime_state import Frame, HistoryEntry, write_runtime_state

    try:
        import inference.agent.keep_data as kd
    except ImportError:                     # an arm without levers.patch (the machinery self-test)
        kd = None
    agent = ta.ToolAgent(dispatch_index=0)
    state_path = scratch / "keepdata" / "kd01-keepdata_p0_tool_runtime_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    grid = tuple(tuple(0 for _ in range(64)) for _ in range(64))
    start = Frame(grid=grid, step=0, level=1)
    write_runtime_state(state_path, current_frame=start, history=[HistoryEntry("", start)])
    agent._current_valid_actions = ["LEFT", "RIGHT"]
    out: dict = {"installed": bool(getattr(ta.ToolAgent, "_keep_data_installed", False)),
                 "prompt": bool(kd is not None and kd.PROMPT in agent._system_prompt)}
    stats0 = dict(kd.STATS) if kd is not None else {}

    def call(code: str) -> dict:
        res = agent._run_python_tool(state_path, {"code": code})
        try:
            payload = json.loads(res.content)
        except Exception:
            payload = {"raw": str(res.content)}
        return {k: str(payload.get(k, "")) for k in ("stdout", "error", "function_retention", "data_retention")}

    with windows_bootstrap(scratch):
        for name, code in KEEPDATA_STEPS:
            out[name] = call(code)
        out["pool_after"] = sorted(agent.__dict__.get("_kept_data") or {})
        out["opener"] = str(agent._build_user_message("OPENER", None)["content"])
        # a level transition through the real prompt builder clears the pool; the next opener says so, once
        level2 = Frame(grid=grid, step=9, level=2)
        ta.ToolAgent._build_user_prompt(agent, 9, valid_actions=["LEFT", "RIGHT"], current_frame=level2,
                                        history_entries=[HistoryEntry("", start), HistoryEntry("RIGHT", level2)],
                                        previous_step_summary={"executed_count": 1, "executed_actions": ["RIGHT"],
                                                               "level_transition": True, "level_completed": True,
                                                               "level": 2})
        out["pool_cleared"] = not (agent.__dict__.get("_kept_data") or {})
        out["opener_cleared"] = str(agent._build_user_message("OPENER", None)["content"])
        out["opener_after"] = str(agent._build_user_message("OPENER", None)["content"])
        out["s7"] = call("try:\n    print('S7', BTN)\nexcept NameError:\n    print('S7 cleared')")
    if kd is not None:
        out["cleared_text"] = kd.CLEARED
        out["stats"] = {k: kd.STATS[k] - stats0.get(k, 0) for k in ("calls_restored", "names_kept", "names_dropped",
                                                                    "level_clears", "errors")}
        out["last_error"] = kd.STATS["last_error"]
    return out


def failcheck_live(ta, scratch: Path) -> dict:
    """Lever failcheck through REAL ToolAgents: openers built by the real prompt builder (every wrapper) after steps
    with and without the trigger, the model's 'Check for level 1:' reply, and evictions through the real trimmer:
      a. a deliberated plan (>= FAIL_CHECK_MIN_ACTIONS actions after >= FAIL_CHECK_MIN_REASONING chars of reasoning)
         that stays on the level gets the ask at the end of the opener; the reply's check is captured;
      b. no ask inside the gap, after a short step, after short reasoning, or after a game over;
      c. after the gap a second plan is asked again; a reply without a check counts as missing;
      d. the eviction pins the checks (oldest first), the request fits; a level-up drops them at the next eviction;
      e. a trim inside the ask's turn takes the check from the turn's own reply.
    Runs in every arm with solved-level memory; with the lever off nothing is asked or pinned."""
    import inference.agent.solved_levels as sl
    from inference.agent.runtime_state import Frame, HistoryEntry

    if not getattr(ta.ToolAgent, "_solved_levels_installed", False):
        return {"skipped": True}
    grid = tuple(tuple(0 for _ in range(64)) for _ in range(64))
    frame = lambda level, step: Frame(grid=grid, step=step, level=level)  # noqa: E731
    actions = ["UP", "DOWN", "LEFT", "RIGHT"]
    (scratch / "failcheck").mkdir(parents=True, exist_ok=True)
    stats0 = {k: v for k, v in sl.STATS.items() if k.startswith("fail_check")}
    min_actions = getattr(sl, "FAIL_CHECK_MIN_ACTIONS", 5)
    long_think = "x" * (getattr(sl, "FAIL_CHECK_MIN_REASONING", 6000) + 500)
    check1 = ["- expected the door to open after the key; it stayed shut",
              "- refutes: carrying the key is enough to open the door",
              "- probe: press UP once while standing on the gate"]
    check2 = ["- expected the block to slide to the wall; it stopped after 2 cells",
              "- refutes: blocks slide until they hit something"]

    def new_agent(name: str):
        agent = ta.ToolAgent(dispatch_index=0)
        ta.ToolAgent._ensure_session(agent, scratch / "failcheck" / f"{name}_p0_tool_runtime_state.json")
        system = [{"role": "system", "content": agent._system_prompt}]
        # room enough that level notes (80% of the budget) never fire here
        agent._context_budget_tokens = agent._estimate_request_input_tokens(system, tools=None) + 100000
        return agent

    hist = [HistoryEntry("", frame(1, 0))]

    def step(agent, n: int, summary: dict | None, reasoning: str, reply: str = "Acting.", level: int = 1) -> str:
        """One step: the opener for step n (reporting `summary`), then the model's reply to it."""
        p = ta.ToolAgent._build_user_prompt(agent, n, valid_actions=actions, current_frame=frame(level, n),
                                            history_entries=list(hist), previous_step_summary=summary)
        agent._history_messages = [*agent._history_messages, {"role": "user", "content": p},
                                   {"role": "assistant", "content": reply, "reasoning_content": reasoning}]
        return p

    plan = {"executed_count": min_actions, "executed_actions": ["RIGHT"] * min_actions, "gameplay_changed": True,
            "level": 1}
    # each opener reports the step before it, whose reasoning is the reply given to the previous opener
    a = new_agent("ka59-38d34dbb")
    openers = {}
    openers["first"] = step(a, 0, None, long_think)                       # deliberates, sends a plan
    openers["ask1"] = step(a, 1, plan, long_think, reply="Check for level 1:\n" + "\n".join(check1) + "\nNow probing.")
    openers["gap"] = step(a, 2, plan, long_think)                         # a deliberated plan, inside the gap
    openers["short_step"] = step(a, 3, {**plan, "executed_count": 2}, "brief")
    openers["short_think"] = step(a, 4, plan, long_think)                 # the step before thought briefly
    openers["game_over"] = step(a, 5, {**plan, "game_over": True}, long_think)
    openers["ask2"] = step(a, 6, plan, long_think, reply="Acting without a check.")   # asked; no check comes back
    openers["after_missing"] = step(a, 7, plan, long_think)              # inside the gap again
    openers["gap2"] = step(a, 8, plan, long_think)
    openers["ask3"] = step(a, 9, plan, "brief", reply="Check for level 1:\n" + "\n".join(check2) + "\nGo.")
    openers["after3"] = step(a, 10, {**plan, "executed_count": 1}, "brief")
    # a copy: the level-up below resets the same state in place
    items = list((a.__dict__["_solved_levels"].get("fail_checks") or {}).get("items") or [])
    filler = [m for i in range(30) for m in ({"role": "user", "content": f"Current state: step {90 + i}, level 1.\n"
                                                                          + "y " * 3300},
                                             {"role": "assistant", "content": "z " * 3300})]

    def evict(agent, tail: list[dict]) -> list[dict]:
        msgs = [{"role": "system", "content": agent._system_prompt}, *agent._history_messages, *tail]
        return ta.ToolAgent._trim_messages_for_context(agent, msgs, tools=None, preserve_recent=1)

    out_msgs = evict(a, [*filler, {"role": "user", "content": "current turn"}])
    pinned = out_msgs[0]["content"]
    fits = a._estimate_request_input_tokens(out_msgs, tools=None) <= a._context_budget_tokens
    a._history_messages = out_msgs[1:]
    step(a, 11, {**plan, "level_transition": True, "level_completed": True, "level": 2}, "brief", level=2)
    pinned2 = evict(a, [*filler, {"role": "user", "content": "current turn"}])[0]["content"]
    # e. a trim inside the ask's turn
    b = new_agent("cn04-2fe56bfb")
    step(b, 0, None, long_think)
    pb = ta.ToolAgent._build_user_prompt(b, 1, valid_actions=actions, current_frame=frame(1, 1),
                                         history_entries=list(hist), previous_step_summary=plan)
    mid = evict(b, [*filler, {"role": "user", "content": pb},
                    {"role": "assistant", "content": "Check for level 1:\n" + "\n".join(check1)},
                    {"role": "tool", "tool_call_id": "c1", "content": "w " * 2000}])[0]["content"]
    header = getattr(sl, "FAIL_CHECK_HEADER", "=== YOUR CHECKS ON LEVEL {level}").format(level=1)
    has_ask = {k: "Check for level 1:" in v for k, v in openers.items()}
    return {
        "has_ask": has_ask,
        "ask_at_end": openers["ask1"].rstrip().endswith(
            getattr(sl, "FAIL_CHECK_ASK", "").format(actions=min_actions, level=1).strip() or "\x00"),
        "items": items, "expected": ["\n".join(check1), "\n".join(check2)],
        "pinned": header in pinned and "\n".join(check1) in pinned and "\n".join(check2) in pinned
                  and pinned.find("\n".join(check1)) < pinned.find("\n".join(check2)),
        "pin_has_header": header in pinned, "runoff_pinned": "Now probing." in pinned, "fits": fits,
        "dropped_after_levelup": header not in pinned2,
        "midturn_ask": "Check for level 1:" in pb, "midturn_pinned": header in mid and check1[1] in mid,
        "stats": {key: sl.STATS[key] - v for key, v in stats0.items()},
        "errors": sl.STATS["errors"], "last_error": sl.STATS["last_error"],
    }


def run_child(nb_path: Path, scratch: Path) -> dict | None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PATH"] = f"{MINGIT};{env.get('PATH', '')}"
    # cell 4's `git apply` must not discover this repo's .git above the scratch tree: inside a work tree,
    # git applies patch paths relative to the repo root, not to cwd
    env["GIT_CEILING_DIRECTORIES"] = str(scratch)
    proc = subprocess.run([sys.executable, str(Path(__file__)), "--child", str(nb_path), str(scratch)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                          cwd=str(REPO_ROOT), timeout=900)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("VALIDATE_RESULT ")), None)
    ok(proc.returncode == 0 and line is not None, "cells 4, 10, 14, 16 execute cleanly against the local bundle"
       + ("" if line else f" -- rc={proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}"))
    return json.loads(line[len("VALIDATE_RESULT "):]) if line else None


def check_execution(res: dict, arm: str, profile: str, levers: tuple[str, ...], specs: dict) -> None:
    ok(res["tool_agent_file"].startswith(res["share"]) and res["franzen_files"],
       "the imported tool_agent is the patched copy, and Franzen's new modules exist")
    ok(res["repo_untouched"], "git apply stayed inside the scratch tree (no ARC3-Inference/ at the repo root)")
    env = {}
    for lever in levers:
        env.update({k: str(v) for k, v in specs[lever].get("env", {}).items()})
    streams = int(env.get("ARC3_MAX_ACTIVE_STREAMS", 10))
    window = int(env.get("LOCAL_ANALYZER_CONTEXT_WINDOW", 128 * 1024))
    ok(res["context_window"] == window and res["max_output"] == 12 * 1024,
       f"context window {res['context_window']}, max output {res['max_output']} ({window // 1024}K / 12K)")
    # the trimmer's arithmetic (tool_agent: budget = window - reply reserve - 512; drain capped at half of it)
    budget = window - 12 * 1024 - 512
    drain = int(res["env"].get("ARC3_CONTEXT_DRAIN_TOKENS") or 0)
    kept = budget - min(drain, budget // 2)
    if "ARC3_CONTEXT_DRAIN_TOKENS" in env:
        ok(0 < drain <= budget // 2, f"lever drain {drain} is under the trimmer's half-budget cap {budget // 2}, so it applies as set")
    ok(drain > 0 and kept >= 56 * 1024,
       f"history fills to ~{budget // 1024}K and a trim drains to ~{kept // 1024}K (upstream: ~115K -> ~57K)")
    ok(res["streams"] == streams, f"priority gate admits {res['streams']} streams (expected {streams})")
    # the harness reads its sampling temperature at import: upstream's 0.7 unless a lever sets it
    temperature = float(env.get("LOCAL_ANALYZER_TEMPERATURE", 0.7))
    ok(res["yield_tokens"] == 2048 and res["temperature"] == temperature,
       f"yield every {res['yield_tokens']} generated tokens, temperature {res['temperature']} (expected {temperature})")
    wrong = {k: (res["env"].get(k), v) for k, v in env.items() if res["env"].get(k) != v}
    ok(not wrong, f"lever env exported as specified {wrong or ''}".rstrip())
    unread = sorted(set(res["unread_env"]) - NOT_HARNESS_KEYS)
    ok(not unread, "every exported env key is read by the patched tree" + (f" -- unread: {unread}" if unread else ""))
    rr, sr = res["branches"]["rerun"], res["branches"]["save_and_run"]
    ok(rr["concurrency"] == 120 and rr["max_runtime_s_per_game"] == 532 * 60 and rr["save_request_logs"] is False
       and rr["n_passes"] == 1 and rr["excluded"] == [],
       f"scored rerun: concurrency {rr['concurrency']}, {rr['max_runtime_s_per_game'] / 60:.0f} min/game, request logs off, nothing excluded")
    want = {"submit": (25 - DEMO_EXCLUDED, 25 * 60, DEMO_EXCLUDED, 1),
            "eval": (25, bn.EVAL_MINUTES * 60, 0, 1),
            "long": (25, bn.LONG_MINUTES * 60, 0, 1)}
    for prof, passes in bn.PASSES_BY_PROFILE.items():
        # the rerun's per-game stream share (532 min x 10 streams / 110 games) at this many game-runs in flight
        want[prof] = (25 * passes, 532 * 60 * 25 * passes // 110, 0, passes)
    want = want[profile]
    got = (sr["concurrency"], sr["max_runtime_s_per_game"], len(sr["excluded"]), sr["n_passes"])
    ok(got == want, f"Save & Run: {got[0]} game-runs in flight x {got[1] / 60:.0f} min, {got[2]} excluded, "
                    f"{got[3]} pass(es) ({profile}: {want[0]} x {want[1] / 60:.0f} min, {want[3]} pass(es))")
    if profile in bn.PASSES_BY_PROFILE or profile == "long":
        # the Save & Run must end inside Kaggle's 9 h, with ~15 min for server start and teardown; the long profile
        # must also end before the notebook's soft stop (9 h - 10 min), which would cut games mid-request
        ok(want[1] + 15 * 60 <= 32400 - 600, f"{want[1] / 3600:.2f} h of play + 15 min setup ends before the soft stop "
                                             f"at 8 h 50 min of the 9 h notebook limit")
    ok(rr["target_runtime"] == sr["target_runtime"] == 32400.0 and rr["analyzer_timeout"] == 900.0,
       "9 h notebook budget and 900 s analyzer timeout in both branches")
    n_patch = len({p for lv in levers for p in bn.patches_of(specs[lv])})
    ok(len(res["applied"]) == 1 + n_patch and "harness patch" in res["applied"][0],
       f"applied: Franzen's patch first, then {n_patch} lever patch file(s), each once")
    ok(len(res["banner"]) == (0 if profile == "submit" else 1)
       and (profile == "submit" or f"name={arm} profile={profile}" in res["banner"][0]), f"banner {res['banner']}")
    tf = res["truthfix"]
    on = "truthfix" in levers
    ok(tf["sandbox_ran"] and tf["nameerror"], "the real sandbox runs the patched bootstrap (a snippet prints 42; a NameError is reported)")
    ok(tf["nameerror_note"] == on, f"NameError carries the fresh-namespace note: {tf['nameerror_note']} (lever {'on' if on else 'off'})")
    ok(tf["json_ok"] == on, f"json.dumps(last_animation_timeline) {'works' if tf['json_ok'] else 'raises'} "
                            f"(lever {'on' if on else 'off'}): {tf['json_text'][-90:]!r}")
    cp = res["compaction"]
    if "compact" not in levers:
        ok(not cp["installed"], "eviction compaction is not installed")
    else:
        ok(cp["installed"], "eviction compaction wraps the real ToolAgent trimmer")
        ok(cp["evicted"] and cp["kept_compacted"] > cp["kept_plain"],
           f"at an eviction the real trimmer keeps {cp['kept_compacted']} messages compacted vs {cp['kept_plain']} plain")
        ok(cp["fits"], f"the compacted request fits the budget (~{cp['est']} <= {cp['budget']} tokens)")
        ok(cp["newest_reasoning_kept"] and cp["older_reasoning_stripped"],
           "the newest turns keep their thinking, older kept turns lose it but keep their tool calls")
        ok(cp["newest_opener_intact"] and cp["old_opener_compacted"],
           "the newest opener is untouched; an old one loses its image and repeated instructions, keeps its own facts")
        ok(cp["no_eviction_untouched"], "no eviction, no change: the request list comes back as it went in")
        ok(cp["input_unmutated"], "the caller's message list is not mutated")
        ok(cp["system_consistent"], "the request's system message is the agent's current system prompt"
           + (" and carries the solved-level pin spliced in at the same eviction" if "solvedmem" in levers else ""))
        ok(cp["report_written"] and cp["errors"] == 0, f"per-game compaction report written, no errors ({cp['last_error'] or 'none'})")
    ay = res["assay"]
    if "assay" not in levers:
        # lever checkplan defines its own (ungated) assay(); either way action() must stay ungated
        ok(("NameError" in ay["assay_good"]) != ("checkplan" in levers)
           and ay["no_step_plan"]["calls"] == [["RIGHT", "LEFT"]]
           and ay["deviation"]["calls"] == [["RIGHT", "RIGHT", "RIGHT", "LEFT"]],
           "the assay gate is not installed: a long plan goes to the host as one batch"
           + (" (assay() exists, from checkplan)" if "checkplan" in levers else ", and there is no assay()"))
    else:
        good = json.loads(ay["assay_good"]) if ay["assay_good"].startswith("{") else {}
        ok(good.get("moves") == 62 and good.get("explained") == 62 and good.get("accuracy") == 1.0,
           f"real sandbox: assay(step) replays the level's 62 recorded moves, all explained {good or ay['assay_good']}")
        bad = json.loads(ay["assay_identity"]) if ay["assay_identity"].startswith("{") else {}
        ok(bad.get("accuracy") == 0.0 and (bad.get("first_mismatch") or {}).get("cells"),
           f"an identity step() explains none and names the first wrong cells {(bad.get('first_mismatch') or {}).get('cells')}")
        ok("AssayGateError" in ay["no_step_plan"]["error"] and "needs a simulator" in ay["no_step_plan"]["error"]
           and ay["no_step_plan"]["calls"] == [],
           "past 60 moves on a level, a plan without step() is refused before anything runs, and the model is told why")
        ok(not ay["no_step_single"]["error"] and ay["no_step_single"]["calls"] == [["RIGHT"]],
           "a single action still runs without a simulator (no game can freeze)")
        ok(not ay["checked_plan"]["error"] and ay["checked_plan"]["calls"] == [["RIGHT"], ["LEFT"]],
           "with a passing step() the plan runs, one move per host call")
        ok("PlanDeviationError" in ay["deviation"]["error"] and "after move 3 of 4" in ay["deviation"]["error"]
           and ay["deviation"]["calls"] == [["RIGHT"], ["RIGHT"], ["RIGHT"]],
           "the plan stops at the wall step() did not predict; the 4th move never runs")
        ok(not ay["below_gate"]["error"] and ay["below_gate"]["calls"] == [["RIGHT", "LEFT"]],
           "below 60 moves on the level nothing changes: the plan goes as one batch")
    cp = res["checkplan"]
    if "checkplan" not in levers:
        # lever assay gates batches after 60 moves on a level, and the fake arena has 62
        ok("NameError" in cp["plan_ok"]["out"]
           and ("assay" in levers or cp["plain_batch"]["calls"] == [["RIGHT", "LEFT"]]),
           "checkplan is not installed: no checked_plan()"
           + ("" if "assay" in levers else ", and a plan goes to the host as one batch"))
    else:
        line = next((ln for ln in cp["assay_good"]["out"].splitlines() if ln.startswith("{")), "{}")
        good = json.loads(line)
        ok(good.get("moves") == 62 and good.get("accuracy") == 1.0 and good.get("interface_only_differences") == 62
           and good.get("counter_cells") == [[5, 9]],
           f"real sandbox: assay(step) explains all 62 moves; the edge timer and the (5,9) counter are interface, "
           f"and X's own back-and-forth cells are not (counter cells {good.get('counter_cells')})")
        ok('"accuracy": 0.0' in cp["assay_identity"]["out"] and "(8,5)" in cp["assay_identity"]["out"],
           "an identity step() explains none and names the first wrong play-area cells")
        ok(cp["plan_ok"]["calls"] == [["RIGHT"], ["LEFT"]] and "finished: all 2 actions matched" in cp["plan_ok"]["out"]
           and "EXEC 2" in cp["plan_ok"]["out"], "a checked plan runs one action per host call and finishes as predicted")
        ok(cp["plan_stop"]["calls"] == [["RIGHT"]] * 5 and "stopped after action 5 of 6" in cp["plan_stop"]["out"],
           "the plan stops at the wall step() did not predict; the 6th action never runs")
        ok(cp["plan_refused"]["calls"] == [] and "[checked_plan] refused" in cp["plan_refused"]["out"],
           "a step() that explains under 90% of the level's moves is refused before anything runs")
        ok(cp["goal_falsified"]["calls"] == [["RIGHT"], ["RIGHT"]] and "goal falsified" in cp["goal_falsified"]["out"]
           and "FALSIFIED True" in cp["goal_falsified"]["out"],
           "a plan that matches step() and reaches goal() without a level change reports the goal falsified")
        ok(cp["level_cleared"]["calls"] == [["RIGHT"], ["RIGHT"]]
           and "level completed by action 2 of 3" in cp["level_cleared"]["out"],
           "a plan that clears the level stops there; the 3rd action never runs on the new level")
        ok(cp["few_moves"]["calls"] == [["RIGHT"]] and "stopped after action 1 of 2" in cp["few_moves"]["out"],
           "with under 3 recorded moves the plan may run (a probe), and the per-action check still stops it")
        ok(cp["plain_batch"]["calls"] == [["RIGHT", "LEFT"]], "plain action() is untouched: a batch is one host call")
    br = res["brief"]
    want = [n in ("worked", "old_stop") for n in br["names"]] if "brief" in levers else [False] * len(br["names"])
    ok(br["flags"] == want, f"brief nudge per opener {dict(zip(br['names'], br['flags']))}")
    ok(br["qualname"].startswith("plan_tools") == ("brief" in levers),
       f"the prompt builder is {'wrapped by' if 'brief' in levers else 'not wrapped by'} lever brief ({br['qualname']})")
    ok(br["described"] == ("checkplan" in levers),
       f"the system prompt {'describes' if 'checkplan' in levers else 'does not describe'} the checkplan helpers")
    ok(br["stats"]["errors"] == 0, f"no swallowed errors in plan_tools ({br['stats']['last_error'] or 'none'})")
    le = res["lean"]
    ok(all(le["standing_in_base"]),
       f"every standing line of lever lean occurs in the patched harness's opener {le['standing_in_base']}")
    # lever retro rewords two standing lines (the globals list and the ascii ban), so they no longer match lean's text
    k = retro_rewords_standing() if "retro" in levers else 0
    ok(le["first_has"] == le["first_expected"] - k and le["first_expected"] >= le["n_lines"] - 1,
       f"a game's first opener keeps its standing lines ({le['first_has']} of Franzen's {le['first_expected']}"
       + (f", {k} reworded by lever retro)" if k else ")"))
    ok(le["second_dynamic"], "a later opener keeps its facts: actions executed, current state, valid actions")
    if "lean" not in levers:
        ok(not le["installed"] and not le["in_chain"] and le["second_has"] == le["n_lines"] - k,
           f"lean openers are off: a later opener repeats all {le['n_lines']} standing lines"
           + (f" ({k} reworded by lever retro)" if k else ""))
    else:
        ok(le["installed"] and le["in_chain"], "lean openers wrap the real prompt builder")
        ok(le["second_has"] == 0 and le["chars"][0] - le["chars"][1] > 1200,
           f"a later opener drops every standing line: {le['chars'][0]} -> {le['chars'][1]} chars")
        st = le["stats"]
        ok(st["errors"] == 0 and st["full_openers"] >= 1 and st["lean_openers"] >= 1
           and st["lines_removed"] >= le["n_lines"], f"lean counters {st}")
    check_retro(res["retro"], levers)
    check_keepdata(res["keepdata"], levers)
    sx = res.get("schedidx", {})
    if "schedidx" not in levers:
        ok(not sx.get("installed") and not sx.get("qualname", "").startswith("priority_index"),
           "priority index is not installed (Franzen's gate pricing)")
    else:
        ok(sx["installed"] and sx["qualname"].startswith("priority_index"),
           "priority index replaces the real _PriorityGate._snapshot_priority")
        ok(sx["refresh_on"] and sx["levels_known"],
           "the gate re-prices waiting games (refresh on) and snapshots carry the level count (lookup on)")
        ok(sx["got"] == sx["expected"], f"the real gate's prices are the table's index {sx['got']}")
        ok(sx["got"]["deep"] > sx["got"]["fresh_l1"] > sx["got"]["stuck"],
           "level 4 of 6 outranks a fresh level 1, which outranks a level 1 stuck at 120k tokens")
        ok(sx["got"]["deep"] != sx["franzen_deep"], f"the price differs from Franzen's ({sx['franzen_deep']})")
        ok(sx["near_end_fresh_l1"] < sx["got"]["fresh_l1"],
           f"5 minutes before the deadline a fresh level 1 is worth less ({sx['near_end_fresh_l1']} < {sx['got']['fresh_l1']})")
        ok(sx["pump_admits_deep"], "the gate's own _pump admits the higher-index waiting game")
        ok(sx["stats"]["errors"] == 0 and sx["stats"]["priced"] > 0,
           f"no fallbacks to Franzen's value ({sx['stats']['last_error'] or 'none'}), {sx['stats']['priced']} priced")
    rh = res["rawhist"]
    ok(rh["harness_builds"], "the turn loop still stores replies through _extract_reasoning_text and "
                             "_normalize_message_content (what lever rawhist inverts)")
    if "rawhist" not in levers:
        ok(not rh["installed"] and not rh["qualname"].startswith("raw_history"),
           "raw history is not installed (history keeps the normalized replies)")
    else:
        ok(rh["installed"] and rh["qualname"].startswith("raw_history"), "raw history wraps the real ToolAgent chat call")
        ok(rh["keys"] == ["reasoning_content"] and rh["normalized_differs"],
           f"the harness stores reasoning under {rh['keys']} and its normalizer changes the reply (blank lines, tags)")
        ok(rh["restored"], "a reply goes into history as the server sent it: blank lines and padding kept, think tags "
                           "removed, tool calls untouched")
        ok(rh["stub_kept"] and rh["markup_kept"],
           "a stub stored in place of the reply, and a reply whose tool-call markup was stripped, are left alone")
        ok(rh["new_game_kept"] and rh["tool_untouched"],
           "a new game drops a pending reply; tool messages pass untouched and do not consume it")
        ok(rh["stats"] == {"replies": 5, "assistant_appends": 3, "fields_restored": 2, "markup_skipped": 1, "errors": 0},
           f"lever counters {rh['stats']} ({rh['last_error'] or 'no errors'})")
    sm = res["solvedmem"]
    if "solvedmem" not in levers:
        ok(not sm["installed"] and not sm["qualname"].startswith("solved_levels"),
           "solved-level memory is not installed (ToolAgent unwrapped)")
        ok("richmem" not in levers, "lever richmem needs solvedmem")
        ok("seednotes" not in levers, "lever seednotes needs solvedmem")
        ok("levelnotes" not in levers, "lever levelnotes needs solvedmem")
        ok("failcheck" not in levers, "lever failcheck needs solvedmem")
        return
    ok(sm["ask_kind"] == ("rich" if "richmem" in levers else "plain"),
       f"the level-up ask is the {'structured (richmem)' if 'richmem' in levers else 'plain'} one ({sm['ask_kind']})")
    ok(sm["installed"] and sm["qualname"].startswith("solved_levels"), "solved-level memory wraps the real ToolAgent")
    ok(sm["record"] == {"level": 1, "n_actions": 5, "attempt": ["DOWN", "RIGHT"]},
       f"level-up through the real prompt builder records level 1: 5 actions, winning attempt after the RESET {sm['record']}")
    ok(sm["asked_once"], "the level-up prompt ends with the ask for 'Rule for level 1:'")
    ok(sm["rule_captured"], "the rule is captured from the reply's reasoning and saved to the game's records file")
    ok(sm["per_game_file"], "records go to <game>_solved_levels.json with this game's own applied count (v1 shared one file)")
    ok(sm["no_second_ask"], "no second ask once the rule is in")
    ok(sm["start_seeded"] if "seednotes" in levers else sm["start_base"],
       "the game's first request carries " + ("the seed lessons after the base prompt" if "seednotes" in levers
                                              else "the base system prompt, unchanged"))
    ok(sm["untouched_before_eviction"], "system prompt untouched after the first request until an eviction "
                                        "(no extra prefill)")
    ok(sm["evicted"] and sm["pinned"] and sm["fits"],
       "the real trimmer's eviction pins the block (rule + winning attempt) and the request still fits the budget")
    ok(sm["applied_once"], "a later trim with nothing new does not re-apply the block")
    ok(sm["reset_on_new_game"], "a new game restores the original system prompt")
    ok(sm["errors"] == 0, f"no swallowed errors in the lever ({sm['last_error'] or 'none'})")
    nt = res["notes"]
    if "notes" not in levers:
        ok(not nt["ask_has_note"] and nt["notes"] == [] and not nt["b_sees"],
           "cross-game notes are off: no lesson ask, nothing shared, no lessons in another game's pin")
    else:
        ok(nt["ask_has_note"], "the level-up ask also asks for one 'General lesson:' line")
        ok(len(nt["notes"]) == 1 and nt["notes"][0].startswith("a bar along the board edge"),
           f"the lesson is captured from the reply's reasoning into the shared notebook {nt['notes']}")
        ok(nt["b_sees"] and nt["header_in_b"], "another game's eviction pins the lesson (bp35 sees ar25's)")
        ok(not nt["a_sees"] and not nt["a2_sees"],
           "a game never sees its own lessons, nor those of its other pass (the rerun plays each game once)")
        ok(nt["errors"] == 0, f"no swallowed errors ({nt['last_error'] or 'none'})")
    check_levelnotes(res["levelnotes"], levers)
    check_failcheck(res["failcheck"], levers)
    sn = res["seednotes"]
    if "seednotes" not in levers:
        ok(sn["loaded"] == 0 and not any(g["header"] or g["starts"] for g in sn["games"].values()),
           "seed lessons are off: none loaded, no seed block at a game's start")
        return
    ok("notes" in levers, "lever seednotes needs notes")
    new, own = sn["games"]["zz99"], sn["games"][sn["own"]]
    ok(sn["loaded"] >= sn["keep"], f"the mounted dataset's seed_lessons.json loads ({sn['loaded']} seeds)")
    ok(new["header"] and new["shown"] == new["expected"] and len(new["shown"]) == sn["keep"],
       f"a new game code's first request carries the first {sn['keep']} seeds")
    ok(own["shown"] == own["expected"] and sn["first_seed"] not in own["shown"],
       f"a game never sees a seed written on its own code ({sn['own']} misses the first seed)")
    ok(all(g["starts"] == 1 and g["starts_with_base"] and g["kept_next_turn"] and g["kept_in_pin"]
           for g in (new, own)),
       "seeds go in once, after the base prompt; the next turn leaves the prompt alone and the eviction pin keeps them")
    ok(sn["errors"] == 0, f"no swallowed errors ({sn['last_error'] or 'none'})")


def check_levelnotes(ln: dict, levers: tuple[str, ...]) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("solved_levels_fill", HERE / "levers" / "solved_levels.py")
    sl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sl)
    ok(ln["marker"], "the real opener states 'Current state: step N, level L.', the line levelnotes locates levels by")
    if "levelnotes" not in levers:
        ok(ln["ask_turn"] is None and not ln["midturn_ask"] and not ln["pin_has_notes_header"]
           and not ln["midturn_pinned"] and not ln["edge_ask"] and not any(ln["stats"].values()),
           f"level notes are off: no ask, nothing captured or pinned ({ln['stats']})")
        return
    ok(ln["ask_turn"] is not None and ln["fills"][-1] >= sl.LEVEL_NOTES_FILL > max(ln["fills"][:-1] or [0]),
       f"the opener asks for 'Notes for level 1:' at the first turn whose request reaches {sl.LEVEL_NOTES_FILL:.0%} "
       f"of the budget (turn {ln['ask_turn']}, fills {ln['fills'][-3:]})")
    ok(ln["ask_at_end"], "the ask ends the opener (the cached prefix is untouched)")
    ok(ln["captured"] == ln["expected"], "the reply's bullets are captured, and the line after them is not "
                                         f"({ln['captured']!r})")
    ok(ln["no_reask"], "no second ask once the notes are in")
    ok(ln["pinned"] and not ln["runoff_pinned"] and ln["fits"],
       "the real trimmer's eviction pins the notes under their header, and the request still fits the budget")
    ok(ln["dropped_after_levelup"], "after a level-up the next eviction drops the old level's notes (the solved-levels "
                                    "block stays)")
    ok(ln["midturn_ask"] and ln["midturn_pinned"],
       "a trim inside the ask's turn takes the notes from the turn's own reply, before it is committed")
    ok(ln["margin"] == sl.LEVEL_NOTES_DRAIN_MARGIN > 1, f"the patched tree uses the drain margin ({ln['margin']})")
    ok(ln["safe_offset"] >= ln["margin"] * ln["safe_drain"] and sl.LEVEL_NOTES_FILL <= ln["safe_fill"] <= 1.0
       and ln["safe_no_ask"],
       f"a level that began beyond the drain's margin is not asked, at {ln['safe_fill']:.0%} of the budget (its first "
       f"turn sits {ln['safe_offset']} tokens in; drain {ln['safe_drain']} x {ln['margin']})")
    ok(ln["edge_drain"] <= ln["edge_offset"] < ln["margin"] * ln["edge_drain"]
       and sl.LEVEL_NOTES_FILL <= ln["edge_fill"] <= 1.0 and ln["edge_ask"],
       f"a level that began past the drain but inside its margin is asked, at {ln['edge_fill']:.0%} of the budget "
       f"(its first turn sits {ln['edge_offset']} tokens in; drain {ln['edge_drain']}): a real trim removes more")
    st = ln["stats"]
    ok(st["level_notes_asks"] == 3 and st["level_notes_captured"] == 2 and st["level_notes_missing"] == 0
       and st["level_notes_pinned"] >= 2,
       f"lever counters {st}")
    ok(ln["errors"] == 0, f"no swallowed errors ({ln['last_error'] or 'none'})")


def check_keepdata(kd: dict, levers: tuple[str, ...]) -> None:
    on = "keepdata" in levers
    s = {name: kd[name] for name, _ in KEEPDATA_STEPS}
    s["s7"] = kd["s7"]
    ok("S1 (4, 5)" in s["s1"]["stdout"], "real sandbox through the real ToolAgent: the first snippet runs")
    if not on:
        ok(not kd["installed"] and not kd["prompt"] and kd["pool_after"] == []
           and not any(s[k]["data_retention"] for k in s) and "Your kept data" not in kd["opener"],
           "kept data is off: nothing kept, no note, no opener line, no system-prompt line")
        ok("not retained" in s["s1"]["function_retention"] and "MOVES" in s["s1"]["function_retention"]
           and "NameError" in s["s2"]["error"] and "NameError" in s["s5"]["error"],
           "as upstream: a function that reads snippet data is refused, and the next call has no such data")
        return
    ok(kd["installed"] and kd["prompt"], "kept data wraps the real ToolAgent and the system prompt describes it")
    dr1 = s["s1"]["data_retention"]
    ok("MOVES" in dr1 and "BTN" in dr1 and "BIG" not in dr1 and "history" not in dr1,
       f"literal tables are kept; a literal over {1500} chars and a name the harness provides are not ({dr1!r})")
    ok("Retained your function move(p, d)" in s["s1"]["function_retention"],
       f"a function that reads kept data is retained ({s['s1']['function_retention']!r})")
    ok("S2 (1, 0) (56, 16) (6, 5)" in s["s2"]["stdout"] and not s["s2"]["error"],
       f"the next call restores the data and the function that reads it ({s['s2']['stdout'] or s['s2']['error']!r})")
    ok("S3 3" in s["s3"]["stdout"] and "BTN" in s["s3"]["data_retention"] and "pos" in s["s3"]["data_retention"],
       f"an in-place edit is kept, and a new literal joins ({s['s3']['data_retention']!r})")
    ok("no longer kept" in s["s4"]["data_retention"] and "MOVES" in s["s4"]["data_retention"]
       and "pos" in s["s4"]["data_retention"],
       f"a computed value and a loop target drop the names they rebind ({s['s4']['data_retention']!r})")
    ok("S5 no MOVES" in s["s5"]["stdout"] and "S5 no pos" in s["s5"]["stdout"]
       and "S5 BTN [(56, 12), (56, 16), (56, 24)]" in s["s5"]["stdout"],
       f"dropped names are gone from the next call, the rest is restored ({s['s5']['stdout']!r})")
    ok("move" in s["s5"]["function_retention"] and "MOVES" in s["s5"]["function_retention"],
       f"the function that read a dropped name is no longer retained ({s['s5']['function_retention']!r})")
    ok("ValueError" in s["s6"]["error"] and "KEY" in s["s6"]["data_retention"],
       "data assigned before an error is kept, and the error is reported as before")
    ok(kd["pool_after"] == ["BTN", "KEY"], f"the agent's pool holds what the calls left ({kd['pool_after']})")
    ok("Your kept data" in kd["opener"] and "BTN (list)" in kd["opener"] and "KEY (dict)" in kd["opener"],
       "the real opener names the kept data after the retained functions")
    ok(kd["pool_cleared"] and kd["cleared_text"] in kd["opener_cleared"]
       and kd["cleared_text"] not in kd["opener_after"] and "Your kept data" not in kd["opener_after"],
       "a level transition through the real prompt builder clears the pool; the next opener says so once")
    ok("S7 cleared" in s["s7"]["stdout"], "after the level transition nothing is restored")
    st = kd["stats"]
    ok(st == {"calls_restored": 5, "names_kept": 4, "names_dropped": 2, "level_clears": 1, "errors": 0},
       f"lever counters {st} ({kd['last_error'] or 'no errors'})")


def check_failcheck(fc: dict, levers: tuple[str, ...]) -> None:
    if "failcheck" not in levers:
        ok(not any(fc["has_ask"].values()) and not fc["items"] and not fc["pin_has_header"]
           and not fc["midturn_pinned"] and not any(fc["stats"].values()),
           f"the failure check is off: no ask, nothing captured or pinned ({fc['stats']})")
        return
    want = {k: k in ("ask1", "ask2", "ask3") for k in fc["has_ask"]}
    ok(fc["has_ask"] == want, f"asked after a deliberated plan that stayed on the level, and only then "
                              f"{ {k: v for k, v in fc['has_ask'].items() if v} }")
    ok(not fc["has_ask"]["gap"] and not fc["has_ask"]["after_missing"] and not fc["has_ask"]["gap2"],
       "no ask inside the gap after an ask")
    ok(not fc["has_ask"]["short_step"] and not fc["has_ask"]["short_think"] and not fc["has_ask"]["game_over"],
       "no ask after a short step, after brief reasoning, or after a game over (the harness asks its own)")
    ok(fc["ask_at_end"], "the ask ends the opener (the cached prefix is untouched)")
    ok(fc["items"] == fc["expected"], f"both checks captured, bullets only, oldest first ({fc['items']})")
    ok(fc["pinned"] and not fc["runoff_pinned"] and fc["fits"],
       "the real trimmer's eviction pins the checks under their header, oldest first, and the request fits")
    ok(fc["dropped_after_levelup"], "after a level-up the next eviction drops the old level's checks")
    ok(fc["midturn_ask"] and fc["midturn_pinned"],
       "a trim inside the ask's turn takes the check from the turn's own reply, before it is committed")
    st = fc["stats"]
    ok(st["fail_check_asks"] == 4 and st["fail_check_captured"] == 3 and st["fail_check_missing"] == 1
       and st["fail_check_pinned"] == 2, f"lever counters {st}")
    ok(fc["errors"] == 0, f"no swallowed errors ({fc['last_error'] or 'none'})")


def retro_rewords_standing() -> int:
    """How many of lever lean's standing opener lines lever retro rewords (read from both levers' sources)."""
    import importlib.util

    mods = {}
    for name in ("lean_prompts", "retro"):
        spec = importlib.util.spec_from_file_location(f"{name}_src", HERE / "levers" / f"{name}.py")
        mods[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[name])
    olds = {old for old, _ in mods["retro"].OPENER_EDITS}
    return sum(line in olds for line in mods["lean_prompts"].STANDING_LINES)


def check_retro(rt: dict, levers: tuple[str, ...]) -> None:
    ag, sbx, host, chain = rt["agent"], rt["sandbox"], rt["host"], rt["chain"]
    on = "retro" in levers
    ok(not (on and ("assay" in levers or "checkplan" in levers)), "lever retro is exclusive with assay and checkplan")
    ok(ag["colors_agree"], "lever retro's colour letters are the harness's ARC_COLOR_CHARS")
    ok(all(n == 1 for n in ag["system_anchors"] + ag["tool_anchors"] + ag["opener_anchors"]),
       "every text lever retro replaces occurs exactly once in Franzen's own system prompt, tool schema and opener "
       f"{ag['system_anchors']} {ag['tool_anchors']} {ag['opener_anchors']}")
    calls = sbx["expect"]["calls"]
    if not on:
        ok(not ag["installed"] and not any(ag["system_new"]) and not ag["method"] and not any(ag["tool_new"])
           and not any(ag["opener_new"]) and not ag["snap_fires"] and not ag["escalation"]["any"]
           and not ag["artifact"],
           "lever retro is off: Franzen's prompt, tool schema and openers; no snap-back fact, no escalation")
        ok(calls == [[{"action": "RIGHT"}, {"action": "LEFT"}]] and "NameError" in sbx["objects"]["out"]
           and "AFTER" in sbx["mismatch"]["out"],
           "without the lever an action's `expect` never reaches the host, and there is no board_objects()")
        ok(host["second_fails"]["executed_count"] == 3 and host["second_fails"]["stop_reason"] is None
           and host["bad_letter"]["executed_count"] == 1,
           "without the lever the solver ignores `expect`: every batch runs to its end")
        ok(chain["match"]["col"] == 12 and chain["mismatch"]["col"] == 13 and "AFTER" in chain["mismatch"]["text"]
           and "PredictionMismatchError" not in chain["mismatch"]["text"],
           "end to end (sandbox -> ToolAgent -> solver) without the lever: a wrong `expect` changes nothing")
        return
    ok(ag["installed"] and ag["qualname"].startswith("retro"), "lever retro wraps the real prompt builder, outermost")
    ok(all(ag["system_new"]) and not any(ag["system_old"]) and ag["method"],
       "the system prompt carries the C1/C3/C4 corrections, Retrodict's loop and its Method section")
    ok(all(ag["tool_new"]), "the python tool's description and code parameter carry the corrections and `expect`")
    ok(all(ag["opener_new"]) and not any(ag["opener_old"]),
       "an opener names the helpers and no longer bans scanning the ascii")
    ok(ag["snap_fires"] and ag["snap_first_quiet"] and ag["snap_quiet_on_reset_or_death"],
       "the snap-back fact appears when the play area returns to the level's start (edge timer ignored), and not on "
       "the model's own RESET or a reported game over")
    es = ag["escalation"]
    ok(all(es.values()), f"escalation: quiet on a fresh level, tier 1 in full at ~70K tokens then a reminder line, "
                         f"tier 2 at ~110K, and two of the model's own RESETs trigger it {es}")
    st = ag["stats"]
    ok(ag["artifact"] and st["system_misses"] == 0 and st["tool_misses"] == 0 and st["opener_misses"] == 0
       and st["errors"] == 0, f"per-game retro.json written; no missed edits or swallowed errors {st}")
    ok(calls == [[{"action": "RIGHT", "expect": [[8, 7, "R"]]},
                  {"action": "LEFT", "expect": [[8, 5, "R"]], "expect_level": 1}]],
       f"real sandbox: `expect` reaches the host as [row, col, letter] lists (a colour number and a dict converted) {calls}")
    ok(sbx["bad_letter"]["calls"] == [] and "is not one of the board letters" in sbx["bad_letter"]["out"],
       "an `expect` with a letter that is not a board colour is refused before anything runs")
    mm = sbx["mismatch"]
    ok("PredictionMismatchError: MISMATCH (8,3)" in mm["out"] and "SWALLOWED" not in mm["out"]
       and "AFTER" not in mm["out"] and len(mm["calls"]) == 1,
       "a failed prediction raises PredictionMismatchError through the model's own `except Exception:`")
    ok(sbx["plain"]["calls"] == [[{"action": "RIGHT"}, {"action": "LEFT"}]],
       "a batch without `expect` goes to the host exactly as before")
    ok("[('B', (0, 0, 0, 11), 12), ('b', (5, 9, 5, 9), 1), ('R', (8, 5, 8, 6), 2)]" in sbx["objects"]["out"],
       f"board_objects(): the timer bar, the counter and the 2-cell player with bbox and size {sbx['objects']['out'][-120:]!r}")
    ok("[(0, 11, 'W', 'B'), (5, 9, 'Y', 'b'), (8, 5, 'W', 'R'), (8, 7, 'R', 'W')]" in sbx["cell_diff"]["out"]
       and "MOVES 12" in sbx["level_moves"]["out"], "cell_diff() lists the last move's cells; level_moves() has 12")
    good = json.loads(next((ln for ln in sbx["retro_good"]["out"].splitlines() if ln.startswith("{")), "{}"))
    ok(good.get("moves") == 12 and good.get("accuracy") == 1.0 and good.get("counter_cells") == [[5, 9]],
       f"retrodict(step) explains all 12 moves; the edge timer and the (5,9) counter are interface {good}")
    ok('"accuracy": 0.0' in sbx["retro_identity"]["out"] and "(8,5) actual W predicted R" in sbx["retro_identity"]["out"],
       "an identity step() explains none and names the first wrong play-area cell")
    ok(host["plain"]["executed_count"] == 2 and host["plain"]["stop_reason"] is None
       and host["match"]["executed_count"] == 2 and host["match"]["col"] == 12,
       "the real solver: a batch without `expect`, and one whose predictions all hold, run to their end")
    sf = host["second_fails"]
    ok(sf["executed_count"] == 2 and sf["stop_reason"] == "prediction_mismatch" and sf["col"] == 12
       and "Action 2 of 3 ('RIGHT') EXECUTED" in sf["stop_detail"] and "(30,11) is 'W', you expected 'R'" in sf["stop_detail"]
       and "Action 3 (['RIGHT']) was SKIPPED" not in sf["stop_detail"] and "SKIPPED" in sf["stop_detail"],
       f"the real solver stops the batch at the first failed prediction and says which cells {sf['stop_detail'][:120]!r}")
    ok(host["level_not_reached"]["executed_count"] == 1 and "the level is 1, you expected 2" in host["level_not_reached"]["stop_detail"],
       "an `expect_level` that is not reached stops the batch")
    ok(host["bad_letter"]["executed_count"] == 0 and "is not one of the board letters" in host["bad_letter"]["stop_detail"],
       "the solver refuses a malformed `expect` without executing anything")
    ok(host["colors_agree"] and host["per_game"] == {"batches": 3, "checked": 5, "matched": 3, "mismatches": 2},
       f"expect counters, global and per game-run {host['stats']} {host['per_game']}")
    cm, cx = chain["match"], chain["mismatch"]
    ok("STOP None 2" in cm["text"] and cm["col"] == 12,
       f"end to end (real sandbox -> real ToolAgent python tool -> real step_env): predictions that hold run the "
       f"batch to its end {cm['text'][-160:]!r}")
    ok("PredictionMismatchError" in cx["text"] and "(30,11) is 'W', you expected 'R'" in cx["text"]
       and "SWALLOWED" not in cx["text"] and "AFTER" not in cx["text"] and cx["col"] == 12,
       f"end to end: a wrong prediction stops the batch after its action and raises PredictionMismatchError in the "
       f"model's code (the path that dropped every `expect` in retro-eval v1) {cx['text'][-200:]!r}")
    ok(chain["forwarded"] == 4, f"ToolAgent forwarded the 4 predicting actions to the solver ({chain['forwarded']})")


# ------------------------------------------------------------------------- 7. solvedmem unit tests

def solvedmem_unit_tests() -> None:
    import importlib.util

    import make_patches

    print("\n== solvedmem: patch reproducibility and unit tests")
    for name in make_patches.PATCHES:
        committed = (bn.PATCH_DIR / name).read_bytes().decode("utf-8") if (bn.PATCH_DIR / name).is_file() else None
        ok(committed == make_patches.generate(name), f"patches/{name} is exactly make_patches.py's output")
    spec = importlib.util.spec_from_file_location("solved_levels_unit", HERE / "levers" / "solved_levels.py")
    sl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sl)
    rule = "the goal is to stack every block on the marked cell using UP and DOWN"
    ok(sl.find_rule(f"thinking...\nRule for level 3: {rule}\nnext", 3) == rule, "find_rule: one-line rule")
    ok(sl.find_rule("Rule for level 2:\n- goal: reach the exit door\n- LEFT pushes crates\n\nother", 2)
       == "- goal: reach the exit door - LEFT pushes crates", "find_rule: bulleted rule stops at the blank line")
    ok(sl.find_rule(f"Rule for level 3: {rule}", 4) is None and sl.find_rule("Rule for level 4: short", 4) is None,
       "find_rule: wrong level or a too-short rule is not captured")
    # lever richmem: a long first line no longer ends the rule, and the cap is RICH_RULE_CHARS
    head = "Goal: cover the yellow target with the piece and its reflections; SPACE cycles the active object"
    tail = ["Plan that won: H-line DOWN x2, V-line RIGHT x9, piece UP x6.", "Applies whenever a mirror line is present."]
    multi = f"Rule for level 2: {head}\n{tail[0]}\n{tail[1]}\n\nNow acting on level 3."
    lesson = f"Rule for level 2: {head}\n{tail[0]}\nGeneral lesson: plan offline before acting"
    huge = "Rule for level 5: " + "word " * 500
    plain = (sl.find_rule(multi, 2), len(sl.find_rule(huge, 5)))
    os.environ[sl.RICH_ENV] = "1"
    try:
        rich = (sl.find_rule(multi, 2), sl.find_rule(lesson, 2), len(sl.find_rule(huge, 5)),
                sl.find_rule(f"thinking...\nRule for level 3: {rule}\nnext", 3))
    finally:
        os.environ.pop(sl.RICH_ENV)
    ok(plain[0] == head and plain[1] == sl.RULE_CHARS, "find_rule (richmem off): a long first line is the whole rule, "
                                                       f"cut at {sl.RULE_CHARS}")
    ok(rich[0] == " ".join([head, *tail]), "find_rule (richmem on): the following lines are kept, up to the blank line")
    ok(rich[1] == f"{head} {tail[0]}", "find_rule (richmem on): the 'General lesson:' line is not part of the rule")
    ok(rich[2] == sl.RICH_RULE_CHARS and rich[3] == f"{rule} next",
       f"find_rule (richmem on): cut at {sl.RICH_RULE_CHARS}; without a blank line the next line runs on "
       "(why richmem wants rawhist)")
    ok(sl.RICH_ASK.format(level=4).startswith("\n\nLEVEL 4 SOLVED.") and "'Rule for level 4:'" in sl.RICH_ASK.format(level=4)
       and sl.RICH_ASK.endswith("It is kept for the rest of the game."),
       "RICH_ASK names the level's rule header and ends like ASK (the notes ask follows it)")
    frame = lambda lv: types_ns(level=lv)  # noqa: E731
    entry = lambda a, lv: types_ns(action=a, frame=frame(lv))  # noqa: E731
    hist = [entry("", 1), entry("A", 1), entry("RESET", 1), entry("B", 1), entry("C", 2), entry("D", 2), entry("E", 3)]
    ok(sl.level_actions(hist, 1) == (4, ["B", "C"]) and sl.level_actions(hist, 2) == (2, ["D", "E"]),
       f"level_actions: an action belongs to the level before it; the attempt starts after the last RESET "
       f"{sl.level_actions(hist, 1)} {sl.level_actions(hist, 2)}")
    recs = [{"level": i, "n_actions": 50, "attempt": [f"a{j}" for j in range(40)], "reasoning": f"r{i}",
             "rule": f"rule {i}" if i != 2 else None} for i in range(1, 6)]
    block = sl.render_block(recs)
    ok(block.count("The attempt that cleared it") == sl.FULL_LEVELS and "(last 30; 10 earlier omitted)" in block
       and "Your rule: not stated" in block and block.startswith(sl.HEADER) and block.endswith(sl.FOOTER),
       f"render_block: newest {sl.FULL_LEVELS} levels in full, older ones rule-only, tail capped at {sl.ACTIONS_KEPT}")
    ok(sl.render_block([]) == "", "render_block: nothing to pin, empty block")
    ok(sl.records_file_name(Path("artifacts/tu93-0768757b_p0_tool_runtime_state.json")) == "tu93-0768757b_p0_solved_levels.json",
       "records_file_name: one file per game in the shared artifacts dir")
    # lever levelnotes
    bullets = ["- goal: line the three blocks up under the arrow", "- SPACE rotates the selected block 90 degrees",
               "- next: rotate the left block twice, then move it RIGHT"]
    fln = sl.find_level_notes
    ok(fln("Notes for level 2:\n" + "\n".join(bullets) + "\nNow I will act.", 2) == "\n".join(bullets),
       "find_level_notes: the bullets after the header, up to the first line that is not a bullet")
    ok(fln("**Notes for level 2:** blocks fall one row per action\n" + bullets[1] + "\n\n" + bullets[2], 2)
       == "blocks fall one row per action\n" + bullets[1],
       "find_level_notes: a markdown header with text on its line, then bullets up to a blank line")
    ok(fln("I should write 'Notes for level 2:' followed by bullets that cover the goal and controls", 2) is None,
       "find_level_notes: a quote of the ask in mid-line is not the notes")
    ok(fln("Notes for level 2:\n" + bullets[0], 3) is None and fln("Notes for level 2:\n- short", 2) is None,
       "find_level_notes: another level's notes, or too little text, are not taken")
    ok(fln("Notes for level 2:\n- old belief about the arrow being the goal\nNotes for level 2:\n" + "\n".join(bullets), 2)
       == "\n".join(bullets), "find_level_notes: the newest notes in a text win")
    many = "Notes for level 1:\n" + "\n".join(f"- point {i}: " + "word " * 40 for i in range(12))
    taken = fln(many, 1)
    ok(taken.count("\n") + 1 <= sl.LEVEL_NOTES_LINES and len(taken) <= sl.LEVEL_NOTES_CHARS,
       f"find_level_notes: at most {sl.LEVEL_NOTES_LINES} lines and {sl.LEVEL_NOTES_CHARS} chars")
    block = sl.render_block(recs, level_notes=(6, "\n".join(bullets)))
    ok(block.startswith(sl.HEADER) and block.endswith(sl.LEVEL_NOTES_FOOTER)
       and sl.LEVEL_NOTES_HEADER.format(level=6) + "\n" + "\n".join(bullets) in block,
       "render_block: the level notes come last, under their header, after the solved levels")
    ok(sl.STATE_LINE.search("No previous sequence.\nCurrent state: step 12, level 3.\nValid actions").group(1) == "3",
       "STATE_LINE reads the level off the opener's state line")
    # lever failcheck
    chk = ["- expected the bar to fill after the third click", "- refutes: each click adds one segment",
           "- probe: click once and diff the bar"]
    fch = sl.find_checks
    two = ("Check for level 4:\n" + "\n".join(chk) + "\nThen act.\n**Check for level 4:** the goal is the left door\n"
           + chk[2] + "\n\nlater")
    ok(fch(two, 4) == ["\n".join(chk), "the goal is the left door\n" + chk[2]],
       "find_checks: every check in a text, oldest first, bullets up to the first non-bullet or blank line")
    ok(fch("I will write 'Check for level 4:' with three bullets as asked by the harness", 4) == []
       and fch("Check for level 4:\n" + chk[0], 5) == [] and fch("Check for level 4:\n- short", 4) == [],
       "find_checks: a quote of the ask in mid-line, another level, or too little text is not a check")
    block = sl.render_block(recs, level_notes=(6, "\n".join(bullets)), checks=(6, ["\n".join(chk), chk[0]]))
    head = sl.FAIL_CHECK_HEADER.format(level=6)
    ok(block.endswith(sl.FAIL_CHECK_FOOTER) and block.find(sl.LEVEL_NOTES_FOOTER) < block.find(head)
       and "Check 1:\n" + "\n".join(chk) in block and "Check 2:\n" + chk[0] in block,
       "render_block: the checks come last, numbered, after the level notes")
    ok(sl.render_block([], checks=(2, [])) == "", "render_block: no checks, nothing pinned")
    ok(sl.FAIL_CHECK_ASK.format(actions=7, level=3).startswith("\n\nCHECK: your last 7 actions did not clear level 3.")
       and "'Check for level 3:'" in sl.FAIL_CHECK_ASK.format(actions=7, level=3),
       "FAIL_CHECK_ASK names the level's check header")
    # lever keepdata (host half; the sandbox half runs for real in every arm's child)
    spec = importlib.util.spec_from_file_location("keep_data_unit", HERE / "levers" / "keep_data.py")
    kdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kdm)
    ok([kdm.describe(t) for t in ("{'a': 1}", "{1, 2}", "[(1, 2)]", "(1,)", "'s'", "-3", "2.5", "None")]
       == ["dict", "set", "list", "tuple", "str", "number", "number", "value"],
       "keep_data.describe names each kept repr's type without evaluating it")
    kd_agent = types_ns()
    os.environ.pop(kdm.ENV, None)
    ok(kdm.restore(kd_agent) is None and kdm.context(kd_agent) == "",
       "keep_data off: the sandbox gets no pool (keeps nothing) and the opener gets no line")


def seednotes_unit_tests() -> None:
    import seed_lessons

    print("\n== seednotes: the dataset")
    folder = bn.LEVER_DATASET_DIRS[bn.SEED_DATASET]
    path = folder / seed_lessons.OUT_FILE
    ok(path.is_file(), f"{path.relative_to(REPO_ROOT)} exists (seed_lessons.py --write)")
    if not path.is_file():
        return
    lessons = json.loads(path.read_text(encoding="utf-8"))["lessons"]
    ok(len(lessons) >= 6 and all(30 <= len(l["text"]) < seed_lessons.CUT for l in lessons)
       and all(l["games"] and all(re.fullmatch(r"[a-z0-9]{4}", g) for g in l["games"]) for l in lessons),
       f"{len(lessons)} seeds, each a whole lesson (under the {seed_lessons.CUT}-char cut) with the game codes behind it")
    meta = json.loads((folder / "dataset-metadata.json").read_text(encoding="utf-8"))
    ok(meta["id"] == bn.SEED_DATASET and sorted(p.name for p in folder.iterdir()) == ["dataset-metadata.json", path.name],
       f"the folder uploads as {bn.SEED_DATASET} and holds only the seeds and the metadata")
    if all((seed_lessons.TRACES / r / "lessons.jsonl").is_file() for r in seed_lessons.RUNS):
        ok(path.read_text(encoding="utf-8") == seed_lessons.render(seed_lessons.select(seed_lessons.load())),
           "seed_lessons.json is exactly seed_lessons.py's output over the harvested lessons")
    else:
        print("  skip  reproducibility (no harvested lessons.jsonl under data/run_traces)")


def compaction_unit_tests() -> None:
    import importlib.util

    print("\n== compact: unit tests")
    spec = importlib.util.spec_from_file_location("compaction_unit", HERE / "levers" / "compaction.py")
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    img = {"type": "image_url", "image_url": {"url": "data:x"}}
    boiler = "Standing instruction: always use the python tool and keep its output compact."
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(8):
        msgs.append({"role": "user", "content": [{"type": "text", "text": f"Current state: step {i}.\n{boiler}"}, img]})
        msgs.append({"role": "assistant", "reasoning_content": "r" * 3300,
                     **({"tool_calls": [{"id": f"c{i}"}]} if i % 2 == 0 else {})})
        msgs.append({"role": "tool", "content": f"result {i}"})
    snapshot = copy.deepcopy(msgs)
    out, stats = cm.compact(msgs, keep_reasoning_tokens=2000, keep_images=2, keep_full_openers=2)
    assistants = [m for m in out if m["role"] == "assistant"]
    users = [m for m in out[1:] if m["role"] == "user"]
    ok(cm.boilerplate_lines(msgs) == {boiler}, "boilerplate_lines: the line repeated in every opener, nothing else")
    ok(msgs == snapshot, "compact: the input list and its messages are not mutated")
    ok([bool(m.get("reasoning_content")) for m in assistants] == [False] * 6 + [True] * 2,
       "compact: the newest ~2000 tokens of thinking (two turns) are kept verbatim, older thinking is stripped")
    ok(all(m.get("tool_calls") or m.get("content") == cm.STUB for m in assistants if not m.get("reasoning_content")),
       "compact: a stripped turn keeps its tool calls, or gets the stub when it had none")
    ok([sum(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"]) for m in users] == [0] * 6 + [1, 1],
       "compact: the newest 2 openers keep their images (the budget), older ones lose theirs")
    ok(all(boiler not in str(m["content"]) for m in users[:6]) and all(boiler in str(m["content"]) for m in users[6:])
       and all("Current state: step" in str(m["content"]) for m in users),
       "compact: old openers lose the repeated instruction, keep their own facts; the newest stay whole")
    ok(stats["stubs"] == 3 and stats["images_stripped"] == 6 and stats["reasoning_chars_stripped"] == 6 * 3300,
       f"compact: stats {stats}")


def schedidx_unit_tests() -> None:
    import importlib.util
    import math

    import level_costs
    import scheduler_replay as sr

    print("\n== schedidx: table reproducibility and unit tests")
    shipped = (HERE / "levers" / "priority_index_table.json").read_text(encoding="utf-8")
    model = sr.CostModel(*sr.load(level_costs.collect())[:2])
    ok(shipped == sr.table_text(model), "levers/priority_index_table.json is exactly scheduler_replay.py's output "
                                        "over the archived runs (seed and draws pinned)")
    spec = importlib.util.spec_from_file_location("priority_index_unit", HERE / "levers" / "priority_index.py")
    pidx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pidx)
    table = pidx.load_table(HERE / "levers" / "priority_index_table.json")
    want = {(L, lvl, b) for L in range(6, 11) for lvl in range(1, L + 1) for b in range(len(table.buckets))}
    ok(set(table.rate) == want, f"every (levels, level, bucket) cell is present ({len(table.rate)} of {len(want)})")
    ok(all(table.value(1, L, 0) > table.value(1, L, 150e3) for L in range(6, 11)),
       "a level 1 that has eaten 150k tokens is worth less than a fresh one, for every level count")
    ok(all(table.value(1, L, 0, 22e3) <= table.value(1, L, 0) for L in range(6, 11)),
       "dropping the horizons that no longer fit never raises a level 1's value")
    ok(table.value(3, 99, 1e9) >= 0 and table.value(-5, 0, -1) >= 0 and math.isfinite(table.value(12, 12, 5e4)),
       "out-of-range inputs clip into the table instead of raising")
    try:
        pidx.IndexTable({"horizons": [1, 2], "buckets": [0], "rate": {"6,1,0": [1.0]}})
        malformed = False
    except ValueError:
        malformed = True
    ok(malformed, "a malformed table is refused at load, so install() fails at import, not mid-run")


def types_ns(**kw):
    import types

    return types.SimpleNamespace(**kw)


# ------------------------------------------------------------------------------- 3 + 4. static checks

def compiles(nb: dict) -> None:
    from IPython.core.inputtransformer2 import TransformerManager

    tm = TransformerManager()
    codes = bn.code_cells(nb)
    bad = []
    for i, src in enumerate(codes):
        try:
            compile(tm.transform_cell(src), f"<cell {i}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except SyntaxError as exc:
            bad.append(f"cell {i}: {exc}")
    ok(not bad, f"all {len(codes)} code cells compile after IPython's transform" + (f" -- {bad}" if bad else ""))


def static_checks(arm: str, profile: str) -> Path | None:
    out_dir = HERE / (arm + bn.PROFILES[profile])
    nb_path, meta_path = out_dir / bn.NOTEBOOK_NAME, out_dir / "kernel-metadata.json"
    exists = nb_path.is_file() and meta_path.is_file()
    ok(exists, f"built files exist (build_notebook.py --arm {arm}{'' if profile == 'submit' else ' --' + profile})")
    if not exists:
        return None
    nb_expected, meta_expected = bn.build(arm, profile, verbose=False)
    on_disk = nb_path.read_text(encoding="utf-8")
    ok(on_disk == json.dumps(nb_expected, indent=1, ensure_ascii=True) + "\n", "notebook is exactly the generator's output")
    ok(json.loads(meta_path.read_text(encoding="utf-8")) == meta_expected, "kernel-metadata is exactly the generator's output")
    ok(on_disk.isascii(), "notebook file is pure ASCII (the Kaggle CLI reads it with the ANSI codepage)")
    ok(meta_expected["id"] == f"{bn.OWNER}/{bn.slug(arm, profile)}" and meta_expected["code_file"] == bn.NOTEBOOK_NAME,
       f"pushes to {meta_expected['id']}")
    nb = json.loads(on_disk)
    compiles(nb)
    if not ARM_LEVERS(arm) and profile == "submit":
        ok(bn.code_cells(nb) == bn.code_cells(bn.load_upstream()),
           "every code cell byte-identical to the notebook that drew 27.94")
    return nb_path


def ARM_LEVERS(arm: str) -> tuple[str, ...]:
    return bn.ARMS[arm]


# ------------------------------------------------------------------------- 2. lever machinery self-test

def franzen_new_file(rel: str) -> str:
    """Content of a file Franzen's patch creates, rebuilt from the patch's `+` lines."""
    patch = next(c for c in bn.code_cells(bn.load_upstream()) if c.startswith(bn.FRANZEN_PATCH_HEAD))
    section = patch.split(f"diff --git a/{rel} b/{rel}\n", 1)[1].split("\ndiff --git ", 1)[0]
    if "new file mode" not in section.split("@@", 1)[0]:
        raise SystemExit(f"{rel} is not a file Franzen's patch creates")
    body = section.split("\n@@", 1)[1].split("\n", 1)[1]
    return "".join(ln[1:] + "\n" for ln in body.split("\n") if ln.startswith("+"))


def lever_selftest() -> None:
    print("\n== lever machinery self-test (synthetic arm, eval profile)")
    rel = "ARC3-Inference/inference/utils/frame_diff.py"
    old = franzen_new_file(rel)
    new = old + "\nFRANZEN_BUILDER_SELFTEST = True\n"
    diff = "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        fromfile=f"a/{rel}", tofile=f"b/{rel}"))
    patch_dir = SCRATCH / "selftest_patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    (patch_dir / "selftest.patch").write_text(f"diff --git a/{rel} b/{rel}\n" + diff, encoding="utf-8")
    specs = {"t-env": {"env": {"ARC3_MAX_ACTIVE_STREAMS": 12}},
             "t-cfg": {"cfg": {"MAXREQ": 12, "CUDAGRAPH_MAXBS": 12}},
             "t-patch": {"patch": "selftest.patch"}}
    saved = (bn.LEVER_SPECS, bn.ARMS, bn.PATCH_DIR)
    try:
        bn.LEVER_SPECS, bn.ARMS, bn.PATCH_DIR = specs, {**bn.ARMS, "selftest": tuple(specs)}, patch_dir
        nb, meta = bn.build("selftest", "eval", verbose=False)
        # the build-time check must reject a lever whose evidence went missing
        broken = copy.deepcopy(nb)
        for c in broken["cells"]:
            if c["cell_type"] == "code":
                bn.set_cell(c, bn.cell_text(c).replace("    'ARC3_MAX_ACTIVE_STREAMS': 12,\n", ""))
        try:
            bn.check(broken, meta, "selftest", "eval", bn.code_cells(bn.load_upstream()))
            caught = False
        except SystemExit:
            caught = True
        ok(caught, "check() rejects a build whose lever env line is missing")
    finally:
        bn.LEVER_SPECS, bn.ARMS, bn.PATCH_DIR = saved
    codes = bn.code_cells(nb)
    cfg = bn.cfg_values(next(c for c in codes if "CFG = dict(" in c))
    ok(cfg["MAXREQ"] == "12" and cfg["CUDAGRAPH_MAXBS"] == "12", f"cfg lever: MAXREQ={cfg['MAXREQ']} CUDAGRAPH_MAXBS={cfg['CUDAGRAPH_MAXBS']}")
    heads = [i for i, c in enumerate(codes) if c.startswith("%%writefile ")]
    ok(len(heads) == 2 and codes[heads[0]].startswith(bn.FRANZEN_PATCH_HEAD) and heads[1] == heads[0] + 1,
       "patch lever: its %%writefile cell sits right after Franzen's")
    compiles(nb)
    nb_path = SCRATCH / "selftest.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    res = run_child(nb_path, SCRATCH / "selftest")
    if res:
        check_execution(res, "selftest", "eval", tuple(specs), specs)
        ok(res["selftest_attr"] is True, "patch lever is live: the patched frame_diff.py carries the self-test marker")


# ------------------------------------------------------------------------------------------------ main

def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        return child(Path(sys.argv[2]), Path(sys.argv[3]))
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("arm", nargs="?", choices=sorted(bn.ARMS))
    group.add_argument("--all", action="store_true", help="every arm, every profile")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--eval", action="store_true", help="validate the eval profile (with an arm)")
    which.add_argument("--rerun", action="store_true", help="validate the rerun profile (with an arm)")
    which.add_argument("--rerun4", action="store_true", help="validate the 4-pass rerun profile (with an arm)")
    which.add_argument("--long", action="store_true", help="validate the long single-pass profile (with an arm)")
    args = parser.parse_args()
    profile = ("eval" if args.eval else "rerun" if args.rerun else "rerun4" if args.rerun4 else "long" if args.long
               else "submit")
    targets = [(a, p) for a in sorted(bn.ARMS) for p in bn.PROFILES] if args.all else [(args.arm, profile)]
    if not MINGIT.joinpath("git.exe").is_file() and shutil.which("git") is None:
        print("git not found (MinGit expected at %LOCALAPPDATA%\\Programs\\MinGit)")
        return 1
    SCRATCH.mkdir(exist_ok=True)
    bundle_matches_stock()
    solvedmem_unit_tests()
    seednotes_unit_tests()
    compaction_unit_tests()
    schedidx_unit_tests()
    lever_selftest()
    for arm, profile in targets:
        name = bn.slug(arm, profile)
        print(f"\n== {name}")
        nb_path = static_checks(arm, profile)
        if nb_path:
            res = run_child(nb_path, SCRATCH / name)
            if res:
                check_execution(res, arm, profile, bn.ARMS[arm], bn.LEVER_SPECS)
    print("\n" + ("PASS" if not FAILS else f"FAIL ({len(FAILS)}): " + "; ".join(FAILS)))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
