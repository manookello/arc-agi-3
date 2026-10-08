"""Validate built sheetu12b arms before any of them is pushed. Never push without this passing.

    python kaggle_submission_sheet/_local_validate.py memory
    python kaggle_submission_sheet/_local_validate.py --all

What it proves, in order:
  1. the arm on disk is exactly what build_notebook.py produces now (reproducible, not hand-edited);
  2. every code cell compiles (top-level await allowed, as Kaggle's kernel does);
  3. kernel-metadata agrees with the notebook and pushes to nancyadhiambo; each lever module is inlined
     verbatim iff the arm has the lever; the KV dtype is bf16 (fp8 kills this model at init);
  4. the lever modules behave as specified on stub agents (F20 refresh, F21 memory carry, F23 panel
     selection and legend);
  5. cells 3 and 10 EXECUTE for real, in a fresh interpreter, against the local Duck tree -- which is
     byte-identical to the tree keithtyser's dataset ships (hash-compared 2026-09-27) -- after overlaying
     the setup env exactly as cell 9 does on Kaggle. The agentfix report must show precisely the arm's
     levers, the context window must come out at 32768, ARM P must be live at upscale 12, and the live
     levers are exercised on the REAL ToolAgent class: F21 carries the action model across a level-up,
     F23 renders a chronological sheet with a bordered END panel, F22 tags timing lines per game.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_notebook as bn  # noqa: E402

DUCK_ROOTS = [
    REPO_ROOT / "notebooks" / "taaf-source-stock" / "src" / "ARC3-Inference",
    REPO_ROOT / "notebooks" / "taaf-source-stock" / "src" / "tufa-arc-agi-framework" / "src",
    REPO_ROOT / "notebooks" / "taaf-source-stock" / "src" / "tufa-arc-agi-framework",
]
# The setup env the serving layer persisted in a real upstream run; cell 9 overlays it on os.environ.
SETUP_ENV = REPO_ROOT / "data" / "run_traces" / "sheetu12b_ours_0926" / "taaf_setup_env.json"
SCRATCH = HERE / "_validate_scratch"
OVERLAY_SKIP = ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "CUDA", "TORCH_CUDA", "VLLM_", "TAAF_KAGGLE")

EXPECT_ALWAYS = {"F1_images": True, "F3_memory": True, "F9_timing": True, "F13_anim": True, "F19_sheet": True,
                 "F22_instrument": True, "F2_result": False, "F4_loop": False, "F5_noimpact": False,
                 "F6_action7": False, "F7_ledger": False, "F11_dedup": False}
LEVER_FLAGS = {"refresh": "F20_refresh", "memory": "F21_memory", "chrono": "F23_chrono", "images": "F24_images",
               "reentry": "F25_reentry", "throttle": "F10_stall", "noop": "F26_noop", "idle": "F27_idle",
               "tools": "F28_tools"}
# Real boards for F28 (first frames of the memory v1 run): answers the model derived by hand in that run
TRACE_ARTIFACTS = REPO_ROOT / "data" / "run_traces" / "sheet_memory_v1" / "artifacts"


def trace_boards(game: str, n: int = 2) -> list[str]:
    """The first `n` distinct board_ascii frames of `game` in the memory v1 run."""
    path = next(TRACE_ARTIFACTS.glob(f"{game}-*_events.jsonl"))
    boards: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            board = json.loads(line).get("board_ascii")
            if board and (not boards or board != boards[-1]):
                boards.append(board)
                if len(boards) == n:
                    break
    return boards

FAILS: list[str] = []


def ok(cond: bool, what: str) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        FAILS.append(what)


# ------------------------------------------------------------------------------------ static checks

def static_checks(arm: str) -> bool:
    out_dir = HERE / arm
    nb_path, meta_path = out_dir / bn.NOTEBOOK_NAME, out_dir / "kernel-metadata.json"
    exists = nb_path.is_file() and meta_path.is_file()
    ok(exists, f"{arm}: built files exist (run build_notebook.py --arm {arm})")
    if not exists:
        return False
    nb_expected, meta_expected = bn.build(arm, verbose=False)
    on_disk = nb_path.read_text(encoding="utf-8")
    ok(on_disk == json.dumps(nb_expected, indent=1, ensure_ascii=True) + "\n", "notebook is exactly the generator's output")
    ok(json.loads(meta_path.read_text(encoding="utf-8")) == meta_expected, "kernel-metadata is exactly the generator's output")
    ok(on_disk.isascii(), "notebook file is pure ASCII (the Kaggle CLI reads it with the ANSI codepage)")
    ok(meta_expected["id"] == f"{bn.OWNER}/sheetu12b-{arm}" and meta_expected["code_file"] == bn.NOTEBOOK_NAME,
       f"pushes to {meta_expected['id']}")

    nb = json.loads(on_disk)
    codes = [bn.cell_text(c) for c in nb["cells"] if c.get("cell_type") == "code"]
    bad = []
    for i, src in enumerate(codes):
        try:
            compile(src, f"<cell {i}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except SyntaxError as exc:
            bad.append(f"cell {i}: {exc}")
    ok(not bad, f"all {len(codes)} code cells compile" + (f" -- {bad}" if bad else ""))

    joined = "\n".join(codes)
    levers = bn.levers_of(arm)
    for lever, spec in bn.LEVER_SPECS.items():
        if "module" not in spec:
            continue
        src = (HERE / spec["module"]).read_text(encoding="utf-8").rstrip("\n") + "\n"
        ok((src in joined) == (lever in levers), f"{spec['module']} inlined verbatim iff the arm has `{lever}` ({lever in levers})")
    ok("'TAAF_VLLM_KV_CACHE_DTYPE': 'auto'" in joined.replace('"', "'"),
       "KV dtype is upstream's auto (bf16): fp8 kills this model at init (sheetu12b-kvfp8 v1)")
    seqs = bn.LEVER_SPECS["seqs8"]["profile"]["TAAF_VLLM_MAX_NUM_SEQS"] if "seqs8" in levers else "16"
    ok(f"'TAAF_VLLM_MAX_NUM_SEQS': '{seqs}'" in joined.replace('"', "'"), f"max_num_seqs {seqs}")
    return True


# --------------------------------------------------------------------------- stub unit tests (no Duck)

_ENV_TOUCHED: dict[str, str | None] = {}


def load_module(filename: str, env: dict[str, str]) -> types.ModuleType:
    """A fresh copy of a lever module with `env` set; the env stays set until restore_env() (modules read
    some switches at import and the master switch at install time, as inside the notebook cell)."""
    for k, v in env.items():
        _ENV_TOUCHED.setdefault(k, os.environ.get(k))
        os.environ[k] = v
    spec = importlib.util.spec_from_file_location(f"{Path(filename).stem}_{len(_ENV_TOUCHED)}_{id(env)}", HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def restore_env() -> None:
    for k, v in _ENV_TOUCHED.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    _ENV_TOUCHED.clear()


def refresh_unit_tests() -> None:
    print("F20 refresh, stub agent")

    class FakeTA:
        def __init__(self):
            self.calls = []
            self._history_messages = [{"role": "user", "content": "x"}] * 5
            self._summarized_knowledge = {"world_model": "w", "goal_model": "g", "action_model": "a",
                                          "recent_findings": "r", "open_questions": "o", "current_plan": "p",
                                          "cross_level_notes": "keep me"}
            self._last_action_result = None

        def analyze(self, state_path, action_num, **kw):
            self.calls.append(kw.get("analysis_step"))
            return "result"

        def _summarized_knowledge_lines(self):
            return [f"- {k}: {v}" for k, v in self._summarized_knowledge.items() if v]

    mod = load_module("agentfix_refresh.py", {"AGENTFIX_REFRESH": "0"})
    fake_mod = types.SimpleNamespace(ToolAgent=FakeTA, _agentfix_report={})
    orig_analyze = FakeTA.analyze
    rep = mod.install_refresh(fake_mod, None, None, {})
    ok(rep["F20_refresh"] is False and FakeTA.analyze is orig_analyze, "AGENTFIX_REFRESH=0 patches nothing")

    mod = load_module("agentfix_refresh.py", {"AGENTFIX_REFRESH": "1", "AGENTFIX_REFRESH_STEPS": "16"})
    rep = mod.install_refresh(fake_mod, None, None, {})
    ok(rep["F20_refresh"] is True and rep["refresh_steps"] == 16, "installs with 16 steps")
    rep2 = mod.install_refresh(fake_mod, None, None, {})
    ok(rep2.get("note_refresh") == "already installed", "idempotent")
    ok(mod._rf_tag("/kaggle/working/artifacts/ar25-0c556536_p0_tool_runtime_state.json") == "ar25-0c556536",
       "event tag is the game id, not the shared artifacts dir")

    agent = FakeTA()
    game1 = Path("/runs/artifacts/g1_p0_state.json")
    fired, notes = [], []
    for step in range(1, 41):
        level = 1 if step < 20 else 2
        if step > 1:
            agent._last_action_result = {"level": level}
        before = len(agent._history_messages)
        agent.analyze(game1, step, analysis_step=step)
        agent.analyze(game1, step, analysis_step=step)          # a 60 s yield re-entry of the same step
        if len(agent._history_messages) == 0 and before > 0:
            fired.append(step)
        lines = agent._summarized_knowledge_lines()
        notes += [step for ln in lines if ln.startswith("Harness note:")]
        agent._history_messages = [{"role": "user", "content": "x"}] * 3
        agent._summarized_knowledge.update({"world_model": "w2", "goal_model": "g2"})
    # step 1 is the pre-action step (level unknown); level 1 then counts from step 2, so 16 steps are
    # spent at the start of step 18. Level 2 starts at step 20 (reset), 16 spent at the start of step 36.
    ok(fired == [18, 36], f"fires after 16 steps on a level, resets on level-up, yields not counted (fired at {fired})")
    ok(notes == [18, 36], f"the note reaches exactly one prompt per refresh (seen at {notes})")
    ok(agent.calls.count(18) == 2 and len(agent.calls) == 80, "the original analyze() runs on every call")

    agent2 = FakeTA()
    for step in range(1, 19):                     # step 18 is the first refresh (see above)
        agent2._last_action_result = {"level": 1}
        agent2.analyze(game1, step, analysis_step=step)
    ok(agent2._summarized_knowledge["cross_level_notes"] == "keep me"
       and all(agent2._summarized_knowledge[k] == "" for k in mod.REFRESH_LEVEL_KEYS),
       "per-level notes cleared, cross-level notes kept")
    game2 = Path("/runs/artifacts/g2_p0_state.json")
    agent2._history_messages = [{"role": "user"}] * 4
    agent2.analyze(game2, 0, analysis_step=1)
    ok(agent2._agentfix_refresh["session"] == str(game2) and agent2._agentfix_refresh["count"] == 1
       and len(agent2._history_messages) == 4, "a new game restarts the count and does not refresh")

    class Broken(FakeTA):
        @property
        def _last_action_result(self):
            raise RuntimeError("boom")

        @_last_action_result.setter
        def _last_action_result(self, value):
            pass

    mod_b = load_module("agentfix_refresh.py", {"AGENTFIX_REFRESH": "1"})
    mod_b.install_refresh(types.SimpleNamespace(ToolAgent=Broken, _agentfix_report={}), None, None, {})
    b = Broken()
    b.analyze(game1, 0, analysis_step=1)
    res = b.analyze(game1, 1, analysis_step=2)
    ok(res == "result" and mod_b._REFRESH_STATS["errors"] >= 1, "a failing tick falls through to the original analyze()")
    restore_env()


def memory_unit_tests() -> None:
    print("F21 memory carry, stub agent")
    mod = load_module("agentfix_memory.py", {"AGENTFIX_MEMORY_CARRY": "1"})
    ok(mod.memory_carry_text("", 1) == "", "nothing to carry -> nothing")
    first = mod.memory_carry_text("UP moves the block one cell", 1)
    ok(first == "[carried from level 1; re-test on this level] UP moves the block one cell", f"tagged: {first!r}")
    again = mod.memory_carry_text(first, 2)
    ok(again == "[carried from level 2; re-test on this level] UP moves the block one cell", "a stale tag is replaced, not stacked")

    class FakeTA:
        def __init__(self):
            self._summarized_knowledge = {"world_model": "w", "goal_model": "g", "action_model": "UP moves up",
                                          "recent_findings": "r", "open_questions": "o", "current_plan": "p",
                                          "cross_level_notes": "c"}
            self._last_step_summary = None

        def _update_summarized_knowledge_from_step_summary(self):     # F3's behaviour
            s = self._last_step_summary
            if s and (s.get("level_transition") or s.get("run_complete")):
                for k in ("world_model", "goal_model", "action_model", "recent_findings", "open_questions", "current_plan"):
                    self._summarized_knowledge[k] = ""

    fake_mod = types.SimpleNamespace(ToolAgent=FakeTA, STRUCTURED_RUNTIME_STATE_ADDENDUM="x", _agentfix_report={})
    rep = mod.install_memory(fake_mod, None, None, {})
    ok(rep["F21_memory"] is True and mod.MEMORY_NOTE in fake_mod.STRUCTURED_RUNTIME_STATE_ADDENDUM, "installs + one addendum line")
    a = FakeTA()
    a._last_step_summary = {"level_transition": True, "level": 3, "run_complete": False}
    a._update_summarized_knowledge_from_step_summary()
    k = a._summarized_knowledge
    ok(k["action_model"].startswith("[carried from level 2;") and k["world_model"] == k["current_plan"] == ""
       and k["cross_level_notes"] == "c", "level-up: action model carried + tagged, level-specific keys cleared")
    a._summarized_knowledge.update({"world_model": "w"})
    a._last_step_summary = {"game_over": True, "level": 3}
    a._update_summarized_knowledge_from_step_summary()
    ok(a._summarized_knowledge["world_model"] == "w", "GAME_OVER wipes nothing (F3 unchanged)")
    a._last_step_summary = {"level_transition": True, "run_complete": True, "level": 4}
    a._update_summarized_knowledge_from_step_summary()
    ok(a._summarized_knowledge["action_model"] == "", "run complete: stock wipe, nothing carried")
    restore_env()


def chrono_unit_tests() -> None:
    print("F23 chrono, pure functions")
    mod = load_module("agentfix_chrono.py", {"AGENTFIX_CHRONO": "1"})
    frame = object()
    step = [types.SimpleNamespace(action="MOUSE(row=3, col=4)", frame=frame,
                                  frames=({"index": 0}, {"index": 1}, {"index": 2}), frame_count=3),
            types.SimpleNamespace(action="UP", frame=frame, frames=(), frame_count=0)]
    items, actions = mod.chrono_items(step, types.SimpleNamespace(frame=frame))
    labels = [lab for lab, _, _ in items]
    ok(labels == ["0", "1.1", "1.2", "1.3", "1.E", "2.E"], f"chronological labels {labels}")
    ok(actions == [(1, "MOUSE(row=3, col=4)", 3, 3), (2, "UP", 0, 0)], "actions listed with original coordinates")
    ok(mod.chrono_select(items, 8) == list(range(6)), "under the cap everything is shown")
    many = [types.SimpleNamespace(action=f"ACTION{i}", frame=frame, frames=tuple({"index": j} for j in range(6)),
                                  frame_count=6) for i in range(1, 4)]
    items2, _ = mod.chrono_items(many, types.SimpleNamespace(frame=frame))
    keep = mod.chrono_select(items2, 8)
    kinds = [items2[i][2] for i in keep]
    ok(len(keep) == 8 and keep == sorted(keep) and kinds[0] == "start" and kinds[-1] == "final"
       and kinds.count("end") == 2, f"over the cap: start + final + both action ends + spaced frames ({[items2[i][0] for i in keep]})")
    line = mod.chrono_line("Frame sheet:", actions, labels, 6, 6, 4, True)
    ok(line.startswith("Frame sheet: chronological") and "1=MOUSE(row=3, col=4) (3 frames)" in line
       and "2=UP (no animation)" in line and "2.E (black border) = current board" in line
       and "0 = board before the step" in line and "ORIGINAL board coordinates" in line,
       "legend: actions verbatim, final board identified, coordinates rule")
    ok("panels shown" not in line and "panels shown" in mod.chrono_line("Frame sheet:", actions, labels, 5, 6, 4, True),
       "'K of N panels shown' appears exactly when panels were dropped")
    restore_env()


def images_unit_tests() -> None:
    print("F24 distinct boards, pure function")
    mod = load_module("agentfix_images.py", {"AGENTFIX_IMAGES_DISTINCT": "1", "AGENTFIX_IMAGES_HISTORY": "2"})
    board = lambda url: {"type": "image_url", "image_url": {"url": url}}
    user = lambda text, url, sheet=None: {"role": "user", "content": (
        ([{"type": "text", "text": "Frame sheet: x"}, board(sheet)] if sheet else [])
        + [{"type": "text", "text": f"{text}\n\nCurrent grid image:"}, board(url)])}
    asst = {"role": "assistant", "content": "a"}
    msgs = [{"role": "system", "content": "s"}, user("u1", "data:B"), asst, user("u2", "data:C"), asst,
            user("u3", "data:A"), asst, user("u4", "data:A"), asst, user("u5", "data:D", sheet="data:SHEET"), asst,
            user("u6", "data:A")]
    out, dupes, old = mod.distinct_boards(msgs)
    urls = lambda m: [p["image_url"]["url"] for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"] \
        if isinstance(m["content"], list) else []
    ok(urls(out[11]) == ["data:A"], "the current board stays on the newest message")
    ok(urls(out[7]) == [] and urls(out[5]) == [], "copies of the current board are dropped from history")
    ok(urls(out[9]) == ["data:SHEET", "data:D"] and urls(out[3]) == ["data:C"], "the 2 newest distinct previous boards are kept")
    ok(urls(out[1]) == [] and dupes == 2 and old == 1, f"older boards beyond 2 are dropped (dupes={dupes}, old={old})")
    ok(out[7]["content"] == "u4" and not str(out[5]["content"]).endswith("Current grid image:"),
       "a dropped board takes its dangling 'Current grid image:' label with it")
    ok(msgs[7]["content"][1]["image_url"]["url"] == "data:A", "the input list is not mutated")
    restore_env()


def noop_unit_tests() -> None:
    print("F26 no-op feedback, stub session")
    mod = load_module("agentfix_noop.py", {"AGENTFIX_NOOP": "1", "AGENTFIX_NOOP_BORDER": "2"})
    base = [[0] * 10 for _ in range(10)]
    inner_change = [row[:] for row in base]
    inner_change[5][5] = 3
    border_change = [row[:] for row in inner_change]
    border_change[0][0] = 7                                   # a HUD tick on the edge only

    class State:
        def __init__(self, grid, lc=0):
            self.grid, self.levels_completed = grid, lc

    class Session:
        def __init__(self, agent, script):
            self.analyzer, self.script = agent, list(script)
            self.game = types.SimpleNamespace(current_state=State(base))

        def _execute_action(self, action, **kw):
            grid, lc, display, completed = self.script.pop(0)
            self.game.current_state = State(grid, lc)
            return {"action_display": display, "level_completed": completed}

    class Agent:
        def _summarized_knowledge_lines(self):
            return ["- World model: x"]

    fake_solv = types.SimpleNamespace(_HarnessGameSession=Session, _grid_from_state=lambda s: s.grid)
    fake_ta = types.SimpleNamespace(ToolAgent=Agent, _agentfix_report={})
    rep = mod.install_noop(fake_ta, None, fake_solv, {})
    ok(rep["F26_noop"] is True, "installs")
    agent = Agent()
    act = lambda name: types.SimpleNamespace(id=types.SimpleNamespace(name=name))
    session = Session(agent, [(inner_change, 0, "UP", False),          # changes the play area: not a no-op
                              (border_change, 0, "MOUSE(row=60, col=29)", False),   # only the border moved: no-op
                              (border_change, 0, "MOUSE(row=60, col=29)", False),   # same again: no-op, 2nd time
                              (border_change, 0, "RESET", False),       # RESET is never judged
                              (border_change, 1, "SPACE", True)])       # a level completion is never a no-op
    for name in ("ACTION1", "ACTION6", "ACTION6", "RESET", "ACTION5"):
        session._execute_action(act(name))
    lines = agent._summarized_knowledge_lines()
    again = agent._summarized_knowledge_lines()
    ok(len(lines) == 2 and lines[1] == "No visible effect from these actions (nothing changed outside the border "
       "rows/cols): MOUSE(row=60, col=29) (2nd time on this level).", f"one factual line, counted per level: {lines[-1]!r}")
    ok(again == ["- World model: x"], "the line is shown once, then cleared")
    ok(mod.noop_line([("A", 1), ("B", 4), ("C", 2), ("D", 1)]).endswith("+1 more."), "at most 3 actions listed")
    restore_env()


def idle_unit_tests() -> None:
    print("F27 investigation budget, stub agent")
    mod = load_module("agentfix_idle.py", {"AGENTFIX_IDLE": "1", "AGENTFIX_IDLE_CALLS": "3"})
    agent = types.SimpleNamespace(_last_action_result={"action_num": 5})
    seq = [(1, 5, False), (1, 5, False), (1, 5, False), (1, 5, True), (1, 5, False), (1, 7, False),
           (2, 7, False), (2, 7, False), (2, 7, False), (2, 7, True)]
    got = []
    for step, done, _ in seq:
        agent._last_action_result = {"action_num": done}
        got.append(mod.idle_tick(agent, step, "g1"))
    ok(got == [s[2] for s in seq], f"fires after 3 non-acting calls, once per step, reset by an action or a new step ({got})")
    ok(agent._agentfix_idle_note.startswith("Harness note: this step has used 3 turns"), "the note text")
    restore_env()


def tools_unit_tests() -> None:
    print("F28 sandbox helpers, stub sandbox + real boards")
    mod = load_module("agentfix_tools.py", {"AGENTFIX_TOOLS": "1"})
    try:
        ok(mod.tools_selftest() is True, "self-test: tiles/changes/path/search on a synthetic lattice")
    except AssertionError as exc:
        ok(False, f"self-test: {exc}")
    stub = 'x = 1\n\ndef main():\n    runtime_globals = {}\n    runtime_globals["action"] = action\n'
    patched = mod.tools_patch_sandbox_source(stub)
    ok(patched.count("_tools_install(runtime_globals)") == 1 and mod.tools_patch_sandbox_source(patched) == patched,
       "patch inserts the helpers once and is idempotent")
    try:
        mod.tools_patch_sandbox_source(stub + stub)
        ok(False, "a doubled anchor must refuse to patch")
    except RuntimeError:
        ok(True, "a doubled anchor refuses to patch (the stock sandbox is left alone)")
    _, g = mod.tools_namespace()
    m0r0 = g["tiles"](trace_boards("m0r0", 1)[0], pitch=5)
    ok(m0r0["origin"] == (4, 4) and m0r0.rows[9][3] == "S" and m0r0.rows[9][7] == "S",
       f"m0r0 at pitch 5: origin {m0r0['origin']} and the two bodies at tiles (9,3),(9,7), as the model derived")
    wa30 = g["tiles"](trace_boards("wa30", 1)[0], pitch=4)
    ok(wa30["origin"] == (0, 0) and wa30["shape"] == (16, 16), f"wa30 at pitch 4: the model's 16x16 grid ({wa30['shape']})")
    g50t = trace_boards("g50t", 1)[0]
    ok(g["tiles"](g50t, pitch=6)["origin"] == (1, 1) and not g["tiles"](g50t)["rows"],
       "g50t: phase (1,1) = the model's (7,13) mod 6; no lattice is claimed without a pitch")
    tu93 = g["tiles"](trace_boards("tu93", 1)[0])
    ok(tu93["pitch"] == (3, 3), f"tu93: an obvious lattice is found unaided ({tu93['pitch']})")
    before, after = trace_boards("sp80", 2)
    moved = g["changes"](before, after)
    ok(moved["count"] == 32 and [r["count"] for r in moved["regions"]] == [16, 16]
       and dict(moved["regions"][0]["colors"]).keys() <= {"b>O", "O>b"}, f"sp80: one 16-cell object moved ({moved['count']} cells)")
    ok(str(g["changes"](None, after)) == "changes: no previous frame yet", "no previous frame -> says so")
    restore_env()


def reentry_unit_tests() -> None:
    print("F25 re-entry detection, stub agent")
    mod = load_module("agentfix_reentry.py", {"AGENTFIX_REENTRY": "1"})
    agent = types.SimpleNamespace()
    agent._last_action_result = {"action_num": 7}
    seq = [(3, 7, False), (3, 7, True), (3, 7, True), (3, 9, False), (4, 9, False), (4, 9, True), (None, 9, False)]
    got = []
    for step, action_num, _ in seq:
        agent._last_action_result = {"action_num": action_num}
        got.append(mod.reentry_tick(agent, step))
    ok(got == [s[2] for s in seq], f"yield re-entries flagged, new steps and new actions not ({got})")
    text = mod.continuation_text(4, "Current state: x\nValid actions right now: UP, DOWN.\nOnly tool: ...")
    ok(text.startswith("Continuing the same turn (analysis step 4)") and text.endswith("Valid actions right now: UP, DOWN.")
       and "Only tool" not in text, "continuation keeps only the valid-actions line of the stock prompt")
    restore_env()


# --------------------------------------------------------------------- real execution (child process)

def child(arm: str) -> int:
    """Runs in a fresh interpreter: exec cells 3 and 10 of the built notebook against the local Duck tree."""
    import base64
    import contextlib
    import io

    for root in reversed(DUCK_ROOTS):
        sys.path.insert(0, str(root))
    nb = json.loads((HERE / arm / bn.NOTEBOOK_NAME).read_text(encoding="utf-8"))
    codes = [bn.cell_text(c) for c in nb["cells"] if c.get("cell_type") == "code"]
    cell3 = next(c for c in codes if "PUBLIC25_VLLM_PROFILE_ENV" in c and "TRUE_SUBMISSION =" in c)
    cell10 = next(c for c in codes if "AGENTFIX" in c and "install(_ta, _an, _solv)" in c)
    SCRATCH.mkdir(exist_ok=True)
    ns: dict = {"__name__": "__notebook__"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(cell3.replace('Path("/kaggle/working")', f'Path(r"{SCRATCH}")'), "<cell 3>", "exec"), ns)
        overlay = json.loads(SETUP_ENV.read_text(encoding="utf-8"))   # cell 9: persisted setup env over os.environ
        os.environ.update({k: v for k, v in overlay.items() if not k.startswith(OVERLAY_SKIP)})
        exec(compile(cell10, "<cell 10>", "exec"), ns)
    printed = buf.getvalue()
    ta, rep = ns["_ta"], ns["_rep"]
    levers = bn.levers_of(arm)
    result = {
        "report": {k: v for k, v in rep.items() if isinstance(v, (bool, int, float, str))},
        "context_window": ta._LOCAL_ANALYZER_CONTEXT_WINDOW,
        "safety_margin": ta._REQUEST_SAFETY_MARGIN_TOKENS,
        "upscale_env": os.environ.get("MULTIMODAL_UPSCALE"),
        "armp_live": "ARM P VERIFIED" in printed,
        "context_pin_printed": "CONTEXT_PIN window=32768" in printed,
        "banner": [ln for ln in printed.splitlines() if ln.startswith("SHEET_ARM")],
        "image_keep": ns.get("IMAGE_KEEP"),
        "anim_keep": ns.get("KEEP_ENTRIES"),
        "state_tag": ns["_state_tag"]("/kaggle/working/artifacts/ar25-0c556536_p0_tool_runtime_state.json"),
        "trim_wrapped": getattr(ta.ToolAgent._trim_messages_for_context, "__qualname__", "").startswith("install_instrument"),
        "stall": [ns.get("STALL_STEPS"), ns.get("STALL_FRAC"), ns.get("STALL_MAX_SLEEP")],
    }
    if "images" in levers:
        rs = sys.modules["inference.agent.runtime_state"]
        grid = lambda v: tuple(tuple((v + r * c) % 10 for c in range(64)) for r in range(64))
        agent = object.__new__(ta.ToolAgent)
        build = lambda text, v: ta.ToolAgent._build_user_message(agent, text, rs.Frame(grid=grid(v), step=1, level=1))
        msgs = [{"role": "system", "content": "s"}, build("u1", 1), {"role": "assistant", "content": "a"},
                build("u2", 2), {"role": "assistant", "content": "a"}, build("u3", 3),
                {"role": "assistant", "content": "a"}, build("u4", 3)]
        out, dupes, old = ns["distinct_boards"](msgs)
        n_img = lambda m: sum(1 for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url") \
            if isinstance(m["content"], list) else 0
        result["images_ok"] = (dupes == 1 and old == 0 and n_img(out[7]) == 1 and n_img(out[5]) == 0
                               and n_img(out[3]) == 1 and n_img(out[1]) == 1
                               and getattr(ta.ToolAgent._chat_completion, "__qualname__", "").startswith("install_images"))
    if "noop" in levers or "idle" in levers:
        solv = sys.modules["inference.framework.solver"]
        agent = object.__new__(ta.ToolAgent)
        agent._summarized_knowledge = ta._empty_world_model()
        agent._summarized_knowledge["action_model"] = "UP moves the player"
        if "noop" in levers:
            agent.__dict__["_agentfix_noop_pending"] = [("MOUSE(row=60, col=29)", 2)]
        if "idle" in levers:
            agent.__dict__["_agentfix_idle_note"] = ns["idle_note"](3)
        with contextlib.redirect_stdout(io.StringIO()):
            lines = ta.ToolAgent._summarized_knowledge_lines(agent)
            again = ta.ToolAgent._summarized_knowledge_lines(agent)
        result["noop_idle_lines"] = [ln for ln in lines if ln.startswith(("No visible effect", "Harness note: this step"))]
        result["noop_idle_once"] = not any(ln.startswith(("No visible effect", "Harness note: this step")) for ln in again)
        result["noop_wired"] = getattr(solv._HarnessGameSession._execute_action, "__qualname__", "").startswith("install_noop")
        result["grid_of"] = callable(getattr(solv, "_grid_from_state", None))
        result["idle_wired"] = "install_idle" in getattr(ta.ToolAgent.analyze, "__qualname__", "")
    if "tools" in levers:
        # spawn the REAL sandbox (the bootstrap as cells 10's F13 + F28 left it) on real frames
        rs = sys.modules["inference.agent.runtime_state"]
        sb = sys.modules["inference.agent.python_tool_sandbox"]
        from inference.utils.grid_utils import ARC_COLOR_CHARS
        index = {ch: i for i, ch in enumerate(ARC_COLOR_CHARS)}
        frame = lambda board, step: ta._ascii_frame_view_payload(rs.Frame(
            grid=tuple(tuple(index[ch] for ch in row) for row in board.split("\n") if row), step=step, level=1))
        m0r0 = trace_boards("m0r0", 1)[0]
        before, after = trace_boards("sp80", 2)
        state = {"current_frame": frame(after, 2), "valid_actions": ["UP", "RIGHT"], "last_action_result": {},
                 "history": [{"action": "", "frame": frame(m0r0, 0)}, {"action": "UP", "frame": frame(before, 1)},
                             {"action": "RIGHT", "frame": frame(after, 2)}]}
        code = ("d = changes()\nprint(d)\nt = tiles(history[0].frame, pitch=5)\nprint(t)\n"
                "moves = search(1, lambda s: [('inc', s + 1), ('dbl', 2 * s)], 10)\n"
                "route = path(['WBW', 'WBW', 'WWW'], (0, 0), (0, 2), 'W')\n"
                "result = {'count': d['count'], 'origin': list(t.origin), 'rows': t.rows, 'moves': moves, 'route': route}\n")
        if os.name == "nt":
            # Windows caps a whole command line at 32767 chars and the patched bootstrap is ~35k; Kaggle is
            # Linux (128 KiB per argv string, asserted below). Same bootstrap, same flags, read from a file.
            import subprocess as _sp
            import tempfile

            class _ArgvShim:
                def __getattr__(self, name):
                    return getattr(_sp, name)

                @staticmethod
                def Popen(args, **kw):
                    if len(args) >= 2 and args[-2] == "-c":
                        handle = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8")
                        with handle:
                            handle.write(args[-1])
                        args = [*args[:-2], handle.name]
                    return _sp.Popen(args, **kw)

            sb.subprocess = _ArgvShim()
        out = sb.run_sandboxed_python(code=code, timeout_seconds=30, initial_state=state,
                                      action_handler=lambda actions: {"action_result": {}, "state": state})
        _, local = ns["tools_namespace"](ARC_COLOR_CHARS)
        want = local["tiles"](m0r0, pitch=5)
        result["tools_sandbox"] = {"error": out.get("error"), "result": out.get("result"),
                                   "stdout_head": str(out.get("stdout", ""))[:400]}
        result["tools_ok"] = (not out.get("error") and out.get("result") == {
            "count": 32, "origin": [4, 4], "rows": want.rows, "moves": ["inc", "dbl", "inc", "dbl"],
            "route": ["D", "D", "R", "R", "U", "U"]} and "changes: 32 cells in 2 region(s)" in str(out.get("stdout")))
        result["tools_bootstrap"] = [len(sb._SANDBOX_BOOTSTRAP), "self.frame_count" in sb._SANDBOX_BOOTSTRAP,
                                     sb._SANDBOX_BOOTSTRAP.count("_tools_install(runtime_globals)")]
        result["tools_prompt"] = ns["TOOLS_NOTE"].strip() in ta._build_system_prompt(tool_output_tokens=1024)
    if "reentry" in levers:
        rs = sys.modules["inference.agent.runtime_state"]
        agent = object.__new__(ta.ToolAgent)
        agent._summarized_knowledge = ta._empty_world_model()
        agent._last_step_summary = None
        frame = rs.Frame(grid=tuple(tuple(0 for _ in range(8)) for _ in range(8)), step=4, level=1)
        kw = dict(valid_actions=["ACTION1", "ACTION2"], current_frame=frame, history_entries=[], previous_step_summary=None)
        agent.__dict__.update(_agentfix_reentry=False, _agentfix_reentry_prev=(3, 5))
        full = ta.ToolAgent._build_user_prompt(agent, 4, **kw)
        agent.__dict__.update(_agentfix_reentry=True)
        with contextlib.redirect_stdout(io.StringIO()):
            slim = ta.ToolAgent._build_user_prompt(agent, 4, **kw)
        result["reentry_ok"] = ("Only tool:" in full and slim.startswith("Continuing the same turn (analysis step 3)")
                                and "Valid actions right now:" in slim and "Only tool:" not in slim
                                and len(slim) < len(full) / 4)
        result["reentry_chars"] = [len(full), len(slim)]
    if "refresh" in levers:
        agent = object.__new__(ta.ToolAgent)
        agent._summarized_knowledge = ta._empty_world_model()
        agent._summarized_knowledge["cross_level_notes"] = "carry"
        agent._history_messages = [{"role": "user", "content": "x"}]
        agent._last_action_result = None
        sess = str(SCRATCH / "artifacts" / "g1_p0_tool_runtime_state.json")
        ns["refresh_tick"](agent, 1, sess)
        for step in range(2, 19):
            agent._last_action_result = {"level": 1}
            ns["refresh_tick"](agent, step, sess)
        lines = ta.ToolAgent._summarized_knowledge_lines(agent)
        again = ta.ToolAgent._summarized_knowledge_lines(agent)
        result["refresh_ok"] = (sum(ln.startswith("Harness note:") for ln in lines) == 1
                                and not any(ln.startswith("Harness note:") for ln in again)
                                and agent._history_messages == [] and any("carry" in ln for ln in lines))
    if "memory" in levers:
        agent = object.__new__(ta.ToolAgent)
        agent._summarized_knowledge = ta._empty_world_model()
        agent._summarized_knowledge.update({"world_model": "red box at (3,4)", "action_model": "UP moves the player",
                                            "cross_level_notes": "c"})
        agent._last_step_summary = {"level_transition": True, "level": 2, "run_complete": False, "game_over": False}
        with contextlib.redirect_stdout(io.StringIO()):
            ta.ToolAgent._update_summarized_knowledge_from_step_summary(agent)
        k = agent._summarized_knowledge
        lines = ta.ToolAgent._summarized_knowledge_lines(agent)
        system = ta._build_system_prompt(tool_output_tokens=1024)
        result["memory_ok"] = (k["action_model"] == "[carried from level 1; re-test on this level] UP moves the player"
                               and k["world_model"] == "" and k["cross_level_notes"] == "c"
                               and any("[carried from level 1" in ln for ln in lines)
                               and ns["MEMORY_NOTE"].strip() in system)
    if "chrono" in levers:
        rs = sys.modules["inference.agent.runtime_state"]
        grid = lambda v: tuple(tuple((v + r + c) % 10 for c in range(64)) for r in range(64))
        fr = lambda v, step: rs.Frame(grid=grid(v), step=step, level=1)
        asc = lambda v: {"ascii": rs.Frame(grid=grid(v), step=0, level=1).ascii, "index": v}
        entries = [rs.HistoryEntry(action="", frame=fr(0, 0)),
                   types.SimpleNamespace(action="MOUSE(row=3, col=4)", frame=fr(5, 1), frames=(asc(0), asc(1)), frame_count=2),
                   types.SimpleNamespace(action="UP", frame=fr(6, 2), frames=(), frame_count=0)]
        agent = types.SimpleNamespace(_sheet_entries=entries, _last_step_summary={"executed_count": 2})
        with contextlib.redirect_stdout(io.StringIO()):
            built = ns["_sheet_build"](agent, fr(6, 2))
            quiet = ns["_sheet_build"](types.SimpleNamespace(
                _sheet_entries=[entries[0], types.SimpleNamespace(action="UP", frame=fr(1, 1), frames=(), frame_count=0)],
                _last_step_summary={"executed_count": 1}), fr(1, 1))
        from PIL import Image
        line, part, meta = built
        img = Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))).convert("RGB")
        rendered_labels = meta["labels"]
        result["chrono_ok"] = (line.startswith("Frame sheet: chronological") and "1=MOUSE(row=3, col=4) (2 frames)" in line
                               and rendered_labels == ["0", "1.1", "1.2", "1.E", "2.E"] and quiet is None
                               and img.size == tuple(meta["canvas"]))
        # the final panel carries a black border in its padding (left, right, bottom edges, mid-length),
        # and the start panel -- same geometry -- does not
        def ring(box):
            x0, y0, x1, y1 = box
            mx, my = (x0 + x1) // 2, (y0 + y1) // 2
            return [img.getpixel((x0 - 2, my)), img.getpixel((x1 + 1, my)), img.getpixel((mx, y1 + 1))]
        s_box = meta["boxes"][rendered_labels.index("0")]
        result["chrono_border"] = (all(p == (0, 0, 0) for p in ring(meta["end_box"]))
                                   and not any(p == (0, 0, 0) for p in ring(s_box)))
        img.save(SCRATCH / f"chrono_sample_{arm}.png")
    print("VALIDATE_RESULT " + json.dumps(result, default=str))
    return 0


def real_execution(arm: str) -> None:
    print(f"{arm}: executing cells 3 + 10 against the local Duck tree (fresh interpreter)")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run([sys.executable, str(Path(__file__)), "--child", arm], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, cwd=str(REPO_ROOT), timeout=600)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("VALIDATE_RESULT ")), None)
    ok(proc.returncode == 0 and line is not None, "cells 3 and 10 execute cleanly"
       + ("" if line else f" -- rc={proc.returncode}\n{proc.stderr[-3000:]}"))
    if line is None:
        return
    res = json.loads(line[len("VALIDATE_RESULT "):])
    rep, levers = res["report"], bn.levers_of(arm)
    wrong = {k: rep.get(k) for k, v in EXPECT_ALWAYS.items() if bool(rep.get(k)) != v}
    ok(not wrong, f"agentfix report: F1/F3/F9/F13/F19/F22 on, every other upstream fix off {wrong or ''}")
    for lever, flag in LEVER_FLAGS.items():
        ok(bool(rep.get(flag)) == (lever in levers), f"{flag}={rep.get(flag)} matches the arm")
    ok(res["context_window"] == 32768 and res["context_pin_printed"], f"context window {res['context_window']} (pinned 32768, asserted in-cell)")
    ok(res["safety_margin"] == 6144, f"F1 reply reserve {res['safety_margin']}")
    ok(res["upscale_env"] == "12" and res["armp_live"], f"ARM P live at upscale {res['upscale_env']}")
    ok(len(res["banner"]) == 1 and f"name={arm}" in res["banner"][0], f"banner {res['banner']}")
    ok(res["image_keep"] == (1 if "img1" in levers else 4 if "images" in levers else 2),
       f"history images kept at persist time: {res['image_keep']}")
    want_stall = [16, 2.0, 600.0] if "throttle" in levers else [40, 1.0, 240.0]
    ok(res["stall"] == want_stall, f"F10 stall settings {res['stall']} (upstream 40/1.0/240; throttle 16/2.0/600)")
    if "images" in levers:
        ok(res.get("images_ok"), "F24 on boards built by the real _build_user_message: the copy of the current board dropped, distinct ones kept, wrapper live")
    if "noop" in levers:
        ok(res.get("noop_wired") and res.get("grid_of"), "F26 wraps the real _HarnessGameSession._execute_action (per action), _grid_from_state exists")
        ok(any(ln.startswith("No visible effect") for ln in res.get("noop_idle_lines", [])) and res.get("noop_idle_once"),
           f"F26 line through the real _summarized_knowledge_lines, shown once ({res.get('noop_idle_lines')})")
    if "idle" in levers:
        ok(res.get("idle_wired"), "F27 wraps the real ToolAgent.analyze")
        ok(any(ln.startswith("Harness note: this step") for ln in res.get("noop_idle_lines", [])) and res.get("noop_idle_once"),
           "F27 note through the real _summarized_knowledge_lines, shown once")
    if "tools" in levers:
        size, anim, installs = res.get("tools_bootstrap") or [0, False, 0]
        ok(res.get("tools_ok"), f"F28 in the REAL spawned sandbox on real frames: changes/tiles/search/path answer "
                                f"as in-process ({res.get('tools_sandbox')})")
        ok(anim and installs == 1 and size < 100_000,
           f"F28 on top of F13's sandbox edits, installed once, bootstrap {size} chars (< 100k; one argv string is capped at 128 KiB)")
        ok(res.get("tools_prompt"), "F28 line is in the real system prompt")
    if "reentry" in levers:
        ok(res.get("reentry_ok"), f"F25 through the real _build_user_prompt: continuation line + valid actions "
                                  f"(prompt chars full/slim {res.get('reentry_chars')})")
    ok(res["anim_keep"] == (8 if "chrono" in levers else 3), f"history entries carrying animation frames: {res['anim_keep']}")
    ok(res["state_tag"] == "ar25-0c556536", f"timing lines tagged per game ({res['state_tag']!r})")
    ok(res["trim_wrapped"], "F22 trim events wired on the real class")
    if "refresh" in levers:
        ok(res.get("refresh_ok"), "F20 on the real ToolAgent class: history cleared, note once, cross-level notes kept")
    if "memory" in levers:
        ok(res.get("memory_ok"), "F21 on the real ToolAgent class: action model carried + tagged, world model reset, system prompt carries the rule")
    if "chrono" in levers:
        ok(res.get("chrono_ok"), "F23 on the real sheet renderer: 0,1.1,1.2,1.E,2.E; no sheet when nothing animated")
        ok(res.get("chrono_border"), "F23 final panel has its black border, the start panel does not")


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("arm", nargs="?", choices=sorted(bn.ARMS))
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    arms = sorted(bn.ARMS) if args.all else [args.arm]
    refresh_unit_tests()
    memory_unit_tests()
    chrono_unit_tests()
    images_unit_tests()
    reentry_unit_tests()
    noop_unit_tests()
    idle_unit_tests()
    tools_unit_tests()
    for arm in arms:
        print(f"\n== {arm}")
        if static_checks(arm):
            real_execution(arm)
    print("\n" + ("PASS" if not FAILS else f"FAIL ({len(FAILS)}): " + "; ".join(FAILS)))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
