"""Local checks for the visited-state instrument (no GPU, no vLLM, no arcengine needed).

Two halves:
  1. Unit behaviour of the key/streak/budget logic.
  2. Replay of REAL logged frames from a past 25-game offline run through the shipped
     `_interior_state_key`, asserting it reproduces the diagnosis it was built from
     (e.g. cd82 spent 118 scored actions across 4 distinct interior boards).

Run:  python kaggle_submission_llm_hud/_test_visited_states.py [path/to/run_dir]
The replay half is skipped when no run directory with intermediate_states.pkl is given
or found, so this stays runnable on a clean checkout.
"""
from __future__ import annotations

import importlib
import json
import pickle
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TAAF = REPO / "notebooks" / "taaf-source" / "src"


def _bootstrap() -> None:
    """Make the vendored TAAF sources importable and stub the only absent third-party
    dependency (imageio, used solely by taaf.diagnostics for movie export)."""
    for root in (TAAF / "ARC3-Inference", TAAF / "tufa-arc-agi-framework" / "src"):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    for name in ("imageio", "imageio.v3"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            module.__getattr__ = lambda _attr: types.SimpleNamespace()
            sys.modules[name] = module


def _load(name: str, dotted: str):
    return importlib.import_module(dotted)


FAILURES: list[str] = []


def check(label: str, got, want) -> None:
    if got == want:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}: got {got!r}, want {want!r}")
        FAILURES.append(label)


# --------------------------------------------------------------------------------------
# 1. interior key
# --------------------------------------------------------------------------------------
def grid(fill: int = 0, size: int = 12) -> list[list[int]]:
    return [[fill] * size for _ in range(size)]


def test_prediction_contract(agent_mod) -> None:
    """Predict-then-verify: the model must say what it expects, and be told when it was wrong.

    Transcript evidence: ~7 of 16 level-1 clears were LUCKY, and the agent then invented a
    mechanism to explain the win and spent the next level testing that fiction. Predictions ran
    0-4 per game against 68-356 'let me try'. The prompt already forbade unpredicted actions;
    nothing checked it.
    """
    print("\n[predict-then-verify contract]")
    from types import SimpleNamespace

    grade = agent_mod.ToolAgent._grade_prediction

    def agent(pred=None):
        return SimpleNamespace(_pending_prediction=pred)

    # Retargeted 2026-08-08. CHANGE/NOCHANGE had a 74.9% base rate and scored 77.0% — +2.1 points
    # over always guessing. "Did this land on a board already visited this level" is 40.6%.
    REPEATED = {"executed": True, "repeat_state": True}
    FRESH = {"executed": True, "repeat_state": False}

    # The four grading quadrants.
    r = grade(agent((True, "REPEAT back to the start board")), dict(REPEATED))
    check("REPEAT predicted, landed on a seen board -> correct", r.get("prediction_correct"), True)
    check("and it is told it wasted a known-dead action",
          "wasted" in r.get("prediction_note", ""), True)
    r = grade(agent((True, "REPEAT back to the start board")), dict(FRESH))
    check("REPEAT predicted, reached somewhere new -> wrong", r.get("prediction_correct"), False)
    check("and the feedback says so plainly", "Prediction WRONG" in r.get("prediction_note", ""), True)
    r = grade(agent((False, "NEW the block should slide left")), dict(FRESH))
    check("NEW predicted, reached somewhere new -> correct", r.get("prediction_correct"), True)
    r = grade(agent((False, "NEW the block should slide left")), dict(REPEATED))
    check("NEW predicted, landed on a seen board -> wrong", r.get("prediction_correct"), False)

    # The parser must accept the ways the model actually writes it, including as a code comment
    # above the action() call - 132 predictions in v20 were invisible purely because of channel.
    for text, want, why in (
        ("Predict: REPEAT we were here at action 12", True, "plain"),
        ("# Predict: NEW the frame pours white downward", False, "code comment"),
        ("Prediction: REPEAT this undoes the last move", True, "Prediction: alias"),
        ("**Predict:** NEW something shifts", False, "bold markdown"),
        ("- Predict: SEEN board 4 again", True, "SEEN synonym, bulleted"),
    ):
        got, raw = agent_mod._parse_prediction(text)
        check(f"parses {why}", got, want)
    check("an unlabelled sentence is not a prediction",
          agent_mod._parse_prediction("I think it will move left")[1], "")

    # Absent and unparseable are tracked separately, never silently correct.
    r = grade(agent(None), dict(FRESH))
    check("acting with no prediction is flagged MISSING", r.get("prediction"), "MISSING")
    check("MISSING is not scored as correct", "prediction_correct" in r, False)
    r = grade(agent((None, "Predict: maybe")), dict(FRESH))
    check("an unclassifiable prediction is flagged UNPARSED", r.get("prediction"), "UNPARSED")
    check("UNPARSED is not scored as correct", "prediction_correct" in r, False)

    # A level transition resets the visited set, so "already visited" has no meaning across it.
    r = grade(agent((True, "REPEAT")), {"executed": True, "level_completed": True})
    check("a level transition is unscorable, not a free win", r, {})

    # One prediction must not be credited to a whole batch.
    # batch_index is ONE-based (solver.py: `enumerate(requested_actions, start=1)`). Using 0 here
    # tested a value the runtime never produces, and hid a filter bug that skipped EVERY action.
    a = agent((True, "REPEAT block returns"))
    first = grade(a, dict(REPEATED, batch_index=1))
    check("first action of a batch (index 1) IS graded", first.get("prediction_correct"), True)
    check("the prediction is consumed", a._pending_prediction, None)
    later = grade(a, dict(REPEATED, batch_index=2))
    check("later actions in the batch are not graded", later, {})
    # A lone action carries no batch_index at all.
    check("an unbatched action is graded",
          grade(agent((True, "REPEAT")), dict(REPEATED)).get("prediction_correct"), True)

    # The off switch.
    saved = agent_mod._PREDICTION_ENABLED
    try:
        agent_mod._PREDICTION_ENABLED = 0
        check("PREDICTION=0 disables grading entirely",
              grade(agent((True, "REPEAT")), dict(REPEATED)), {})
    finally:
        agent_mod._PREDICTION_ENABLED = saved

    # The summary line must expose coverage - a silent zero is how the world-model note failed.
    line = agent_mod.prediction_summary()
    check("summary line is greppable and reports coverage",
          line.startswith("taaf.predict:") and "coverage=" in line and "accuracy=" in line, True)


def test_world_model_retention(agent_mod) -> None:
    """What survives a level change and a death.

    The old code erased six of seven fields on level_transition OR run_complete OR game_over,
    including `action_model` — the record of what each action DOES, which is level-invariant.
    Measured on one 25-game run: 14 level-ups + 25 game-overs = 39 wipes, and in 3 of 4 observed
    collapses the model never rebuilt the block for the rest of the game. Depth is the only lever
    that pays (a level-2 is worth exactly two level-1s), so erasing the mechanics at the level
    boundary works against the one thing we are trying to buy.
    """
    print("\n[world-model retention across levels and deaths]")
    from types import SimpleNamespace

    upd = agent_mod.ToolAgent._update_summarized_knowledge_from_step_summary
    MECHANICS = ("world_model", "goal_model", "action_model", "open_questions", "cross_level_notes")
    LEVEL_SPECIFIC = ("current_plan", "recent_findings")

    def agent(**summary):
        know = {k: f"value-of-{k}" for k in agent_mod._empty_world_model()}
        return SimpleNamespace(
            _summarized_knowledge=know,
            _last_step_summary=dict(summary),
            _level_just_changed=False,
        )

    # --- level change: mechanics survive, level-specific state is cleared
    a = agent(level_transition=True)
    upd(a)
    for k in MECHANICS:
        check(f"level change keeps {k}", bool(a._summarized_knowledge[k]), True)
    for k in LEVEL_SPECIFIC:
        check(f"level change clears {k}", a._summarized_knowledge[k], "")
    check("level change arms the re-verify briefing", a._level_just_changed, True)

    # --- game over: only the plan dies with you
    a = agent(game_over=True)
    upd(a)
    for k in MECHANICS + ("recent_findings",):
        check(f"death keeps {k}", bool(a._summarized_knowledge[k]), True)
    check("death clears current_plan", a._summarized_knowledge["current_plan"], "")
    check("death does NOT arm the level briefing", a._level_just_changed, False)

    # --- nothing happened: untouched
    a = agent(level_transition=False, game_over=False)
    upd(a)
    check("an ordinary step changes nothing",
          all(a._summarized_knowledge[k] for k in agent_mod._empty_world_model()), True)

    # --- the control arm must restore the old total wipe
    saved = agent_mod._KEEP_MODEL_ACROSS_LEVELS
    try:
        agent_mod._KEEP_MODEL_ACROSS_LEVELS = 0
        a = agent(level_transition=True)
        upd(a)
        wiped = [k for k in agent_mod._empty_world_model() if not a._summarized_knowledge[k]]
        check("KEEP=0 restores the old total wipe (6 of 7 fields)", len(wiped), 6)
        check("cross_level_notes still survives even then",
              bool(a._summarized_knowledge["cross_level_notes"]), True)
    finally:
        agent_mod._KEEP_MODEL_ACROSS_LEVELS = saved

    # --- the block must never render as nothing
    lines_fn = agent_mod.ToolAgent._summarized_knowledge_lines
    empty = SimpleNamespace(_summarized_knowledge=agent_mod._empty_world_model(), _level_just_changed=False)
    out = lines_fn(empty)
    check("an empty world model still renders a heading", len(out) >= 1, True)
    check("and says it is empty rather than looking like there is nothing to know",
          "EMPTY" in out[0], True)

    # --- after a level change the heading reframes and asks for re-verification
    a = agent(level_transition=True)
    upd(a)
    out = lines_fn(a)
    check("post-level heading names the previous level", "PREVIOUS LEVEL" in out[0], True)
    check("post-level footer asks to re-verify the action model",
          any("Re-verify the Action model" in ln for ln in out), True)
    check("the briefing fires only once", "PREVIOUS LEVEL" in lines_fn(a)[0], False)


def test_world_model_note(agent_mod) -> None:
    """The carry-over note must be ASKED FOR in the same words the parser reads.

    This mechanism shipped fully built — parse, store, clear-on-level-change, re-inject — and
    never fired once, because nothing in the prompt ever requested it. Across a whole 25-game run
    the string "World model:" appeared zero times. A prompt/parser mismatch is silent by nature,
    so assert the round trip rather than either half.
    """
    print("\n[world-model carry-over note]")
    import os

    os.environ.setdefault("MULTIMODAL_CONTEXT", "current_grid")
    prompt = agent_mod._build_system_prompt(tool_output_tokens=1024)
    labels = [
        "World model:", "Goal model:", "Action model:",
        "Recent findings:", "Open questions:", "Plan:", "Cross-level notes:",
    ]
    for label in labels:
        check(f"prompt asks for {label!r}", label in prompt, True)

    sample = (
        "World model: a grid of blocks.\n"
        "Goal model: clear the red ones.\n"
        "Action model: SPACE selects the active piece.\n"
        "Recent findings: LEFT does nothing until something is selected.\n"
        "Open questions: what the timer bar does.\n"
        "Plan: click the green square then press LEFT.\n"
        "Cross-level notes: selection persists across levels.\n"
    )
    note = agent_mod._extract_scientist_note(sample)
    for key in ("world_model", "goal_model", "action_model", "recent_findings",
                "open_questions", "current_plan", "cross_level_notes"):
        check(f"parser recovers {key}", bool(note.get(key)), True)
    check("a reply with no note yields nothing", agent_mod._extract_scientist_note("just prose"), {
        "world_model": "", "goal_model": "", "action_model": "", "recent_findings": "",
        "open_questions": "", "current_plan": "", "cross_level_notes": "",
    })


def test_time_cut_loss(solver_mod) -> None:
    """The budget-relative cut. The action-count cut it sits in front of fired 0 times in every
    shipped config (floor 250 vs 56-103 actions/game), while 12 of 25 games burned their full
    132-minute cap to score 0.00."""
    print("\n[budget-relative cut_loss]")
    import time as _time
    from types import SimpleNamespace

    session_cls = solver_mod._HarnessGameSession

    def session(*, levels: int, elapsed_frac: float, budget: float = 7920.0, actions: int = 40):
        run = SimpleNamespace(levels_completed=levels, solver_note=None, state="playing", history=[0] * actions)
        obj = SimpleNamespace(
            solver=SimpleNamespace(max_runtime_s_per_game=budget),
            game=SimpleNamespace(game_run=run),
            started_at=_time.monotonic() - budget * elapsed_frac,
            cut_loss_note=None,
        )
        obj.action_count = actions
        return obj, run

    pct = solver_mod._TIME_CUT_LOSS_PCT
    check("a percent threshold is configured", pct > 0, True)

    # Zero levels, past the threshold -> cut.
    obj, run = session(levels=0, elapsed_frac=(pct + 5) / 100.0)
    check("zero-level game past the threshold is cut", session_cls._time_cut_loss_reached(obj, run), True)
    check("it explains itself in solver_note", "cut_loss" in str(run.solver_note), True)

    # Zero levels, still early -> keep playing.
    obj, run = session(levels=0, elapsed_frac=(pct - 20) / 100.0)
    check("zero-level game before the threshold is spared", session_cls._time_cut_loss_reached(obj, run), False)

    # Has banked a level -> spared regardless of clock, because deeper levels carry weight i+1.
    obj, run = session(levels=1, elapsed_frac=0.99)
    check("a game that cleared a level is never time-cut", session_cls._time_cut_loss_reached(obj, run), False)

    # No budget configured -> inert.
    obj, run = session(levels=0, elapsed_frac=0.99, budget=0)
    check("no per-game budget -> inert", session_cls._time_cut_loss_reached(obj, run), False)

    # The off switch must really switch it off.
    saved = solver_mod._TIME_CUT_LOSS_PCT
    try:
        solver_mod._TIME_CUT_LOSS_PCT = 0
        obj, run = session(levels=0, elapsed_frac=0.99)
        check("PCT=0 disables the cut entirely", session_cls._time_cut_loss_reached(obj, run), False)
    finally:
        solver_mod._TIME_CUT_LOSS_PCT = saved


def test_interior_key(solver_mod) -> None:
    print("\n[interior state key]")
    key = solver_mod._interior_state_key
    border = solver_mod._INTERIOR_BORDER

    a = grid()
    check("empty grid -> None", key(()), None)
    check("identical grids hash equal", key(tuple(map(tuple, a))), key(tuple(map(tuple, a))))

    # A change inside the masked border band must NOT register (that is the HUD/timer).
    hud = [row[:] for row in a]
    hud[0][5] = 7
    check(
        "HUD-band change is invisible",
        key(tuple(map(tuple, hud))) == key(tuple(map(tuple, a))),
        True,
    )
    hud2 = [row[:] for row in a]
    hud2[len(a) - 1][5] = 7
    check(
        "opposite-edge HUD change is invisible",
        key(tuple(map(tuple, hud2))) == key(tuple(map(tuple, a))),
        True,
    )

    # A change in the interior MUST register.
    interior = [row[:] for row in a]
    interior[border + 1][border + 1] = 7
    check(
        "interior change is visible",
        key(tuple(map(tuple, interior))) != key(tuple(map(tuple, a))),
        True,
    )
    # A board smaller than the band is hashed whole rather than collapsing to a constant.
    small_a = ((1, 2), (3, 4))
    small_b = ((1, 2), (3, 5))
    check("tiny board still discriminates", key(small_a) != key(small_b), True)


# --------------------------------------------------------------------------------------
# 2. session bookkeeping  (drive _note_visited_state via a stand-in with the real methods)
# --------------------------------------------------------------------------------------
class FakeSession:
    """Borrows the real methods; supplies only the two attributes they touch."""

    def __init__(self, solver_mod):
        self._solver_mod = solver_mod
        self._seen_states = {}
        self._seen_level = -1
        self._level_actions = 0
        self._level_dead_actions = 0
        self._dead_streak = 0
        self.action_count = 0

    _reset_visited_states = None  # bound below
    _note_visited_state = None

    def act(self, g, completed=0, action_name="ACTION1"):
        self.action_count += 1
        return self._note_visited_state(tuple(map(tuple, g)), completed, action_name)

    def move(self, frm, to, action_display, completed=0, action_name="ACTION1"):
        """Take `action_display` from board `frm`, landing on board `to`."""
        self.action_count += 1
        return self._note_visited_state(
            tuple(map(tuple, to)),
            completed,
            action_name,
            previous_key=self._solver_mod._interior_state_key(tuple(map(tuple, frm))),
            action_display=action_display,
        )


def test_session(solver_mod) -> None:
    print("\n[visited-state bookkeeping]")
    from types import MethodType

    session_cls = solver_mod._HarnessGameSession
    FakeSession._reset_visited_states = session_cls._reset_visited_states
    FakeSession._note_visited_state = session_cls._note_visited_state
    s = FakeSession(solver_mod)
    b = solver_mod._INTERIOR_BORDER

    def board(mark):
        g = grid()
        g[b + 1][b + 1] = mark
        return g

    s._reset_visited_states(0, seed_grid=tuple(map(tuple, board(0))))

    r1 = s.act(board(1))
    check("first new board is novel", r1["repeat_state"], False)
    check("level_actions counts it", r1["level_actions"], 1)
    check("novel_states = seed + new", r1["novel_states"], 2)

    r2 = s.act(board(2))
    check("second new board is novel", r2["repeat_state"], False)

    r3 = s.act(board(1))
    check("returning to board 1 is a repeat", r3["repeat_state"], True)
    check("repeat names the earlier action", r3["repeat_of_action_num"], 1)
    check("streak starts at 1", r3["dead_action_streak"], 1)
    check("novel_states does not grow on a repeat", r3["novel_states"], 3)

    r4 = s.act(board(2))
    r5 = s.act(board(1))
    check("streak accumulates", r5["dead_action_streak"], 3)
    check("dead_actions total", r5["dead_actions"], 3)

    r6 = s.act(board(9))
    check("a novel board clears the streak", r6["dead_action_streak"], 0)

    # RESET returns to a visited board by construction; report it, do not trip loop mode.
    s.act(board(1))
    before = s._dead_streak
    r_reset = s.act(board(1), action_name="RESET")
    check("RESET is still flagged as a repeat", r_reset["repeat_state"], True)
    check("RESET does not raise the streak", r_reset["dead_action_streak"], before)

    # Level transition wipes the set and does not charge the transition action.
    r_lvl = s.act(board(1), completed=1)
    check("level change is not a repeat", r_lvl["repeat_state"], False)
    check("level change resets level_actions", r_lvl["level_actions"], 0)
    check("level change reseeds with the new board", r_lvl["novel_states"], 1)
    r_after = s.act(board(1), completed=1)
    check("revisiting the new level's start board is a repeat", r_after["repeat_state"], True)


# --------------------------------------------------------------------------------------
# 3. cross-turn novelty frontier
# --------------------------------------------------------------------------------------
def test_frontier(solver_mod, agent_mod) -> None:
    print("\n[cross-turn novelty frontier]")
    session_cls = solver_mod._HarnessGameSession
    FakeSession._reset_visited_states = session_cls._reset_visited_states
    FakeSession._note_visited_state = session_cls._note_visited_state
    FakeSession._frontier_payload = session_cls._frontier_payload
    s = FakeSession(solver_mod)
    b = solver_mod._INTERIOR_BORDER
    # Build this the way solver.py:step_env does -- `to_model_actions(_engine_action_names(...))`
    # -- rather than hand-writing it. This fixture used to list the ENGINE name "ACTION6", which
    # is a list the real code can never produce, and that is exactly why it missed the bug below:
    # the frontier filtered on "ACTION6" while the live list carries the MODEL label "MOUSE", so
    # the filter matched nothing and "MOUSE" sat in `untried_here` on every board forever.
    valid = solver_mod.to_model_actions(["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION6"])
    check("fixture mirrors the live valid_actions (model labels)", valid,
          ["UP", "DOWN", "LEFT", "RIGHT", "MOUSE"])

    def board(mark):
        g = grid()
        g[b + 1][b + 1] = mark
        return g

    A, B, C = board(1), board(2), board(3)
    s._reset_visited_states(0, seed_grid=tuple(map(tuple, A)))

    # Nothing tried yet: every non-click valid action is on the frontier, clicks excluded
    # (a click is per-target, so "ACTION6" as a whole is never "already tried").
    f0 = s._frontier_payload(tuple(map(tuple, A)), valid)
    check("untried frontier starts as all non-click actions", f0.get("untried_here"),
          ["UP", "DOWN", "LEFT", "RIGHT"])
    check("no dead moves before anything is tried", "dead_moves_here" in f0, False)

    # UP from A reaches a new board B -> exploratory, not dead.
    s.move(A, B, "UP")
    fA = s._frontier_payload(tuple(map(tuple, A)), valid)
    check("a tried action leaves the untried list", fA.get("untried_here"), ["DOWN", "LEFT", "RIGHT"])
    check("an action that found a new board is not dead", fA.get("dead_moves_here"), None)
    check("it is recorded as explored", fA.get("tried_here"), ["UP"])

    # DOWN from B returns to A, which the level has already seen -> a proven dead move at B.
    s.move(B, A, "DOWN")
    fB = s._frontier_payload(tuple(map(tuple, B)), valid)
    check("returning to a seen board marks the move dead at its origin", fB.get("dead_moves_here"), ["DOWN"])
    check("dead move is not also listed as untried", "DOWN" in (fB.get("untried_here") or []), False)

    # The frontier is per-board: A's record is untouched by what happened at B.
    fA2 = s._frontier_payload(tuple(map(tuple, A)), valid)
    check("frontier is keyed per board, not global", fA2.get("dead_moves_here"), None)

    # Clicks are tracked by coordinate and reported separately from the move frontier.
    s.move(A, C, "MOUSE(row=5, col=6)", action_name="ACTION6")
    fA3 = s._frontier_payload(tuple(map(tuple, A)), valid)
    check("clicks are counted at this board", fA3.get("clicks_tried_here"), 1)
    check("click coordinates are reported", fA3.get("click_targets_here"), ["MOUSE(row=5, col=6)"])
    check("clicks do not pollute the move frontier", fA3.get("untried_here"), ["DOWN", "LEFT", "RIGHT"])
    # THE REGRESSION. Clicks are recorded per target ("MOUSE(row=, col=)"), so the bare click
    # label can never appear in `non_clicks` -- it must be excluded explicitly. Otherwise
    # `untried_here` advertises MOUSE on every board for the whole run, while prompts.py tells
    # the model to treat `untried_here` as the cheapest source of new information: a permanent
    # standing order to click, quadratically punished by (baseline/actions)^2.
    check("the click action is never advertised as untried, before any click",
          solver_mod._CLICK_MODEL_LABEL in (f0.get("untried_here") or []), False)
    check("the click action is never advertised as untried, after a click",
          solver_mod._CLICK_MODEL_LABEL in (fA3.get("untried_here") or []), False)

    # A new level must wipe the frontier â€” a fresh scene has no history.
    s.act(board(1), completed=1)
    f_lvl = s._frontier_payload(tuple(map(tuple, A)), valid)
    check("level change clears the frontier", f_lvl.get("dead_moves_here"), None)
    check("level change restores the full untried list", f_lvl.get("untried_here"),
          ["UP", "DOWN", "LEFT", "RIGHT"])
    check("the click action is never advertised as untried, after a level change",
          solver_mod._CLICK_MODEL_LABEL in (f_lvl.get("untried_here") or []), False)

    # It must reach the model: whitelisted into the compact result and named in the prose.
    compact = agent_mod.ToolAgent._compact_action_result(
        object.__new__(agent_mod.ToolAgent),
        {"executed": True, "dead_moves_here": ["DOWN"], "untried_here": ["LEFT"],
         "clicks_tried_here": 2, "click_targets_here": ["MOUSE(row=1, col=1)"]},
    )
    check("frontier survives into the compact action result", compact.get("dead_moves_here"), ["DOWN"])
    check("untried list survives too", compact.get("untried_here"), ["LEFT"])
    check("click count survives", compact.get("clicks_tried_here"), 2)

    prose = agent_mod.ToolAgent._describe_last_outcome(
        object.__new__(agent_mod.ToolAgent),
        {"executed_count": 1, "board_changed": True, "dead_moves_here": ["DOWN"], "untried_here": ["LEFT"]},
    )
    check("prose names the dead moves", "DOWN" in prose and "deterministic" in prose, True)
    check("prose names the untried moves", "Never tried from this board: LEFT" in prose, True)

    # Informational only: the frontier must never shrink a batch. That is the distinction
    # from loop mode (the pre-turn cap that scored 1.03 by suppressing novel actions).
    moves = [{"action": "LEFT"} for _ in range(3)]
    kept, _ = agent_mod._apply_batch_policy(moves, actions_used=0, clicks_used=0, dead_action_streak=0)
    # The frontier prose lived in `_describe_last_outcome`, which was DEFINED AND NEVER CALLED —
    # so for its whole life the frontier reached the model only as JSON buried in
    # last_action_result. Assert the call site exists, or it silently becomes dead code again.
    import inspect

    prompt_src = inspect.getsource(agent_mod.ToolAgent._build_user_prompt)
    check("frontier prose is actually wired into the user prompt",
          "_describe_last_outcome" in prompt_src, True)

    check("frontier does not suppress actions",len(kept), 3)


# --------------------------------------------------------------------------------------
# 4. loop-mode budget
# --------------------------------------------------------------------------------------
def test_budget(agent_mod) -> None:
    print("\n[loop-mode budget]")
    policy = agent_mod._apply_batch_policy
    thresh = agent_mod._LOOP_STREAK_THRESHOLD
    moves = [{"action": "LEFT"} for _ in range(5)]

    kept, note = policy(moves, actions_used=0, clicks_used=0, dead_action_streak=0)
    check("no streak -> normal cap keeps the batch", len(kept), min(5, agent_mod._MAX_ACTIONS_PER_CALL))
    check("no streak -> no loop note", note is None or "loop mode" not in note, True)

    kept, note = policy(moves, actions_used=0, clicks_used=0, dead_action_streak=thresh - 1)
    check("just under threshold stays normal", len(kept), min(5, agent_mod._MAX_ACTIONS_PER_CALL))

    kept, note = policy(moves, actions_used=0, clicks_used=0, dead_action_streak=thresh)
    check("at threshold -> loop mode trims to 1", len(kept), agent_mod._LOOP_MODE_MAX_ACTIONS)
    check("loop note explains why", "loop mode" in (note or ""), True)

    clicks = [{"action": "MOUSE", "row": 3, "col": 4} for _ in range(4)]
    kept, note = policy(clicks, actions_used=0, clicks_used=0, dead_action_streak=thresh + 5)
    check("loop mode also clamps clicks", len(kept), agent_mod._LOOP_MODE_MAX_CLICKS)

    # Budget already spent this turn still wins.
    kept, note = policy(moves, actions_used=agent_mod._MAX_ACTIONS_PER_CALL, clicks_used=0, dead_action_streak=0)
    check("exhausted turn budget keeps nothing", len(kept), 0)

    # A refusal must carry the streak forward, or a snippet whose first action(...) tripped
    # loop mode would read streak=0 on its next call and get the full budget back.
    refused = agent_mod._budget_exhausted_action_result(
        {"dead_action_streak": thresh + 2, "novel_states": 4, "level_actions": 30}, "note"
    )
    check("refusal preserves the streak", refused.get("dead_action_streak"), thresh + 2)
    check("refusal preserves novelty counters", refused.get("novel_states"), 4)
    check("refusal with no prior state is still well formed",
          agent_mod._budget_exhausted_action_result(None, "note").get("executed"), False)


# --------------------------------------------------------------------------------------
# 4. replay real logged frames
# --------------------------------------------------------------------------------------
def test_replay(solver_mod, run_dir: Path) -> None:
    print(f"\n[replay real frames from {run_dir.name}]")
    pkl = run_dir / "intermediate_states.pkl"
    bench = run_dir / "benchmark.json"
    if not pkl.exists() or not bench.exists():
        print("  SKIP  no intermediate_states.pkl / benchmark.json")
        return

    class _Stub:
        def __init__(self, *a, **k): pass
        def __setstate__(self, s): self.__dict__.update(s if isinstance(s, dict) else {"_s": s})

    class _Unp(pickle.Unpickler):
        def find_class(self, mod, name):
            try:
                return super().find_class(mod, name)
            except Exception:
                return type(name, (_Stub,), {})

    states = _Unp(open(pkl, "rb")).load()
    runs = json.load(open(bench))["game_runs"]
    key = solver_mod._interior_state_key

    total = dead = 0
    per_game = {}
    for st_list, run in zip(states, runs):
        gid = run["game_id"].split("-")[0]
        keys = []
        for st in st_list:
            frame = st.raw.frame[-1]
            rows = frame.tolist() if hasattr(frame, "tolist") else frame
            keys.append(key(tuple(tuple(int(c) for c in row) for row in rows)))
        seen = {keys[0]}
        d = 0
        for k in keys[1:]:
            if k in seen:
                d += 1
            seen.add(k)
        per_game[gid] = (len(keys) - 1, len(set(keys)), d)
        total += len(keys) - 1
        dead += d

    print(f"  fleet: {dead}/{total} = {dead/total*100:.1f}% of scored actions landed on a seen board")
    for gid in ("cd82", "s5i5", "vc33"):
        if gid in per_game:
            acts, uniq, d = per_game[gid]
            print(f"  {gid}: {acts} actions, {uniq} distinct interior boards, {d} repeats")

    # The instrument must reproduce the diagnosis it was built from. The cd82 numbers below
    # are specific to the v5log run (118 actions across 4 interior boards); a different run
    # is a different config and legitimately looks different (v8out gives cd82 222 actions
    # across 106 boards), so only assert them when this IS that run. Asserting them against
    # any run directory made the suite fail on a healthy instrument.
    if "cd82" in per_game and 110 <= per_game["cd82"][0] <= 125:
        acts, uniq, _ = per_game["cd82"]
        check("cd82 collapses to a handful of boards", uniq <= 6, True)
        check("cd82 still spent >100 actions", acts > 100, True)

    # Run-independent: pathological cycling must be visible SOMEWHERE, or the key is not
    # discriminating. This is the property the metric exists to detect.
    worst = min(
        (uniq / max(1, acts), gid) for gid, (acts, uniq, _) in per_game.items() if acts >= 40
    )
    check(
        f"some game shows pathological collapse (worst: {worst[1]} at "
        f"{worst[0] * 100:.0f}% distinct)",
        worst[0] <= 0.25,
        True,
    )
    check("fleet dead-rate is in the 40-55% band measured", 0.40 <= dead / total <= 0.55, True)


_PROMPT_PROBE = r'''
import json
from inference.agent import prompts as P
from inference.agent.vision_context import current_grid_image_enabled
from inference.agent.tool_agent import (
    _build_system_prompt, _PROMPT_EXTRAS, _PREDICTION_ENABLED, _FRONTIER_ENABLED,
)

built = _build_system_prompt(tool_output_tokens=1024)

# The flat concatenation _build_system_prompt replaced. With every gate at its default the
# two must be byte-identical, or today's refactor silently changed what the model reads.
legacy = "You are a coding agent solving a grid-based puzzle game."
legacy += P.GAME_OVERVIEW_ADDENDUM
legacy += P.STRUCTURED_RUNTIME_STATE_ADDENDUM
if current_grid_image_enabled():
    legacy += P.MULTIMODAL_CONTEXT_ADDENDUM
legacy += P.VISUAL_GAME_ADDENDUM
legacy += P.PYTHON_ADDENDUM
legacy += P.COMPACT_TOOL_SESSION_ADDENDUM.format(tool_output_tokens=1024)
legacy += P.PREDICT_ADDENDUM
legacy += P.WORLD_MODEL_NOTE_ADDENDUM

GATED = {
    "predict_block":   "Predict before you act (required):",
    "carry_over_note": "Carry-over note",
    "frontier_lines":  "also carries a novelty frontier",
    "untried_rule":    "Treat `untried_here` as the cheapest source",
    "fingerprints":    "The runner fingerprints the interior board",
    "bought_nothing":  "A `repeat_state` action bought nothing",
    "two_situations":  "Two situations produce repeats.",
    "mode_discovery":  "If a cardinal move (UP/DOWN/LEFT/RIGHT)",
    "efficiency_cap":  "BUT efficiency stops paying at the baseline.",
    "depth_pays":      "What pays is DEPTH.",
    "budget_rule":     "Read that as a budget rule:",
}
# Never gated: if a strip ever removes this, it is matching far more than it was told to.
CONTROL = "`current_frame.segmentation` parses the board into objects"

print(json.dumps({
    "flags": [_PROMPT_EXTRAS, _PREDICTION_ENABLED, _FRONTIER_ENABLED],
    "chars": len(built),
    "identical_to_legacy": built == legacy,
    "gated_present": sorted(k for k, v in GATED.items() if v in built),
    "control_present": CONTROL in built,
}))
'''


def test_prompt_gates() -> None:
    """Each block of prompt text must disappear when its runtime is switched off.

    A prompt that describes `untried_here` while `LOCAL_ANALYZER_FRONTIER=0` promises fields
    the payload will never carry, and one that demands `Predict:` lines while
    `LOCAL_ANALYZER_PREDICTION=0` buys nothing but tokens. Both are worse than either setting
    alone, and neither is visible from a score.

    Run in subprocesses: all three flags are read at import time.
    """
    print("\n[prompt gates]")
    import os
    import subprocess

    def probe(**overrides: str) -> dict:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(TAAF / "ARC3-Inference"), env.get("PYTHONPATH", "")]
        )
        env.update(overrides)
        proc = subprocess.run(
            [sys.executable, "-c", _PROMPT_PROBE], env=env, capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise AssertionError(f"prompt probe failed:\n{proc.stderr}")
        return json.loads(proc.stdout)

    on = probe()
    check("defaults leave the prompt byte-identical", on["identical_to_legacy"], True)
    check("defaults keep every gated block", len(on["gated_present"]), 11)

    off = probe(
        LOCAL_ANALYZER_PROMPT_EXTRAS="0",
        LOCAL_ANALYZER_PREDICTION="0",
        LOCAL_ANALYZER_FRONTIER="0",
    )
    check("all gates off removes every gated block", off["gated_present"], [])
    check("all gates off keeps ungated text", off["control_present"], True)

    # Each gate must move only its own text, or the arms are not isolated.
    frontier_off = probe(LOCAL_ANALYZER_FRONTIER="0")
    check(
        "frontier gate removes exactly its two lines",
        sorted(set(on["gated_present"]) - set(frontier_off["gated_present"])),
        ["frontier_lines", "untried_rule"],
    )
    predict_off = probe(LOCAL_ANALYZER_PREDICTION="0")
    check(
        "prediction gate removes exactly the predict block",
        sorted(set(on["gated_present"]) - set(predict_off["gated_present"])),
        ["predict_block"],
    )

    saved = on["chars"] - off["chars"]
    print(f"  ....  stripped prompt drops {saved} chars (~{saved // 4} tokens, "
          f"{saved / on['chars'] * 100:.1f}%) -> {off['chars']} chars")

    # A reworded line must break the gate loudly rather than stay in the shipped prompt.
    from inference.agent.prompts import strip_prompt_lines

    try:
        strip_prompt_lines("- a\n- b\n", ("- no longer present",))
    except AssertionError:
        check("stale fragment raises", True, True)
    else:
        check("stale fragment raises", False, True)


def main() -> int:
    _bootstrap()
    solver_mod = _load("_vs_solver", "inference.framework.solver")
    agent_mod = _load("_vs_tool_agent", "inference.agent.tool_agent")

    test_prompt_gates()
    test_prediction_contract(agent_mod)
    test_world_model_retention(agent_mod)
    test_world_model_note(agent_mod)
    test_time_cut_loss(solver_mod)
    test_interior_key(solver_mod)
    test_session(solver_mod)
    test_frontier(solver_mod, agent_mod)
    test_budget(agent_mod)

    run_dir = None
    if len(sys.argv) > 1:
        run_dir = Path(sys.argv[1])
    if run_dir and run_dir.exists():
        test_replay(solver_mod, run_dir)
    else:
        print("\n[replay real frames]\n  SKIP  pass a run directory to enable")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S): {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
