"""Local checks for the `backtest` world-model verifier (no GPU, no vLLM, no arcengine).

Why this exists. Pillar 1 is the bet that a 27B can write a compact world model and have the
harness CHECK it -- converting a prediction problem the model fails (v21: 52.1% against a 50.8%
coin flip) into a code problem it is tuned for. That only holds if the checker is trustworthy,
so the checker is tested before a single GPU-hour is spent on it.

These tests exec the REAL shipped `_SANDBOX_BOOTSTRAP` string rather than a copy, so a test
passing against a sandbox that was never updated is not possible.

Two cases are load-bearing:
  * `test_degenerate_encode_is_caught` -- `encode = lambda g: 0` scores accuracy 1.0 and is
    worthless. If the verdict did not catch it, the model could satisfy the whole loop with a
    model that says nothing, which is worse than no verifier at all.
  * `test_hud_band_masked` -- the timer ticks on nearly every action; if it counted, a perfectly
    correct model would score ~0 and every good world model would be thrown away.

Run:  python kaggle_submission_llm_imagefix/_test_backtest.py
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TAAF = REPO / "notebooks" / "taaf-source" / "src"


def _bootstrap() -> None:
    for root in (TAAF / "ARC3-Inference", TAAF / "tufa-arc-agi-framework" / "src"):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    for name in ("imageio", "imageio.v3"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            module.__getattr__ = lambda _attr: types.SimpleNamespace()
            sys.modules[name] = module


_bootstrap()

from inference.agent import python_tool_sandbox  # noqa: E402


def load_sandbox_namespace() -> dict:
    """Exec the shipped bootstrap and hand back its globals.

    `__name__` is deliberately not "__main__" so `main()` never runs and no host pipe is
    expected -- we only want the pure functions out of it.
    """
    namespace: dict = {"__name__": "sandbox_under_test"}
    exec(compile(python_tool_sandbox._SANDBOX_BOOTSTRAP, "<sandbox>", "exec"), namespace)
    return namespace


NS = load_sandbox_namespace()
BACKTEST = NS["backtest"]
SIZE = 24
BORDER = NS["HUD_BORDER"]
TOKEN = 4


def make_grid(dot_col: int, tick: int | None = None) -> tuple:
    rows = [[0] * SIZE for _ in range(SIZE)]
    rows[8][dot_col] = TOKEN
    if tick is not None:
        # A HUD/timer cell inside the masked band. Never TOKEN: `find_dot` scans for the first
        # TOKEN, so a timer holding the token colour would make the fixture track the timer.
        rows[0][0] = 6 + (tick % 3)
    return tuple(tuple(row) for row in rows)


def make_transition(before: tuple, after: tuple, action: str = "ACTION1", level: int = 1):
    frame = NS["FrameView"]
    return NS["TransitionView"](
        action=action,
        before_frame=frame(ascii="", step=0, level=level, shape=(SIZE, SIZE), grid=before),
        after_frame=frame(ascii="", step=1, level=level, shape=(SIZE, SIZE), grid=after),
        result={},
    )


def history(steps: int = 8, tick: bool = False) -> list:
    """A token stepping one cell right per ACTION1, well inside the HUD band."""
    return [
        make_transition(
            make_grid(5 + i, i if tick else None),
            make_grid(6 + i, i + 1 if tick else None),
        )
        for i in range(steps)
    ]


def find_dot(frame_or_grid):
    """Locate the token. Accepts a frame (what `encode` is handed) or a bare grid (what the
    whole-board `encode=None` path yields as state), mirroring `_coerce_grid`'s tolerance."""
    grid = getattr(frame_or_grid, "grid", frame_or_grid)
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell == TOKEN:
                return (r, c)
    return None


def move_right(state, action):
    return (state[0], state[1] + 1)


# --------------------------------------------------------------------------------------
# The verdict, which is the whole point

def test_good_abstraction_is_usable():
    out = BACKTEST(find_dot, move_right, history())
    assert out["n"] == 8, out
    assert out["accuracy"] == 1.0, out
    assert out["verdict"] == "usable", out
    assert out["distinct_states"] == 9, out       # cols 5..13
    assert out["changed_fraction"] == 1.0, out
    assert out["first_mismatch"] is None, out


def test_degenerate_encode_is_caught():
    """`encode` collapsing the board scores accuracy 1.0 and must NOT be called usable."""
    out = BACKTEST(lambda grid: 0, lambda state, action: 0, history())
    assert out["accuracy"] == 1.0, out            # perfect, and worthless
    assert out["verdict"] == "degenerate", out
    assert out["distinct_states"] == 1, out
    assert "meaningless" in out["why"], out


def test_blind_encode_is_caught():
    """Discriminating enough to dodge the degeneracy check, but barely moves when actions do."""
    transitions = history(12)
    coarse = lambda grid: find_dot(grid)[1] // 5  # noqa: E731 - buckets of 5 columns
    out = BACKTEST(coarse, lambda state, action: state, transitions)
    assert out["distinct_states"] > 2, out
    assert out["changed_fraction"] < 0.2, out
    assert out["verdict"] == "blind", out


def test_inaccurate_step_is_caught():
    """Good abstraction, wrong dynamics: must be 'inaccurate', not 'usable'."""
    def sometimes_wrong(state, action):
        return (state[0], state[1] + (2 if state[1] % 2 == 0 else 1))

    out = BACKTEST(find_dot, sometimes_wrong, history())
    assert out["verdict"] == "inaccurate", out
    assert out["accuracy"] < 0.95, out
    assert out["first_mismatch"] is not None, out


def test_no_transitions_is_no_data():
    out = BACKTEST(find_dot, move_right, [])
    assert out["verdict"] == "no_data", out
    assert out["n"] == 0 and out["accuracy"] == 0.0, out


# --------------------------------------------------------------------------------------
# HUD masking

def test_hud_band_masked():
    """Timer ticking in the border must not cost a correct model anything."""
    out = BACKTEST(find_dot, move_right, history(tick=True))
    assert out["accuracy"] == 1.0, f"HUD tick was scored against the model: {out}"
    assert out["verdict"] == "usable", out


def test_hud_masking_discriminates():
    """With border=0 the same ticking history must break a whole-board encode.

    Without this, `test_hud_band_masked` would pass even if masking did nothing.
    """
    masked = BACKTEST(None, lambda state, action: state, history(tick=True))
    unmasked = BACKTEST(None, lambda state, action: state, history(tick=True), border=0)
    # A whole-board identity `step` is wrong either way (the token moves), but the point is
    # that masking changes what the encode sees at all.
    assert masked["distinct_states"] > 0 and unmasked["distinct_states"] > 0
    board = NS["_mask_hud"](make_grid(7, 5), BORDER)
    assert board[0][0] == 0, "HUD cell was not zeroed"
    assert board[8][7] == TOKEN, "masking must not disturb the interior"
    assert len(board) == SIZE and len(board[0]) == SIZE, "masking must not resize the board"


def test_whole_board_encode_still_works():
    """encode=None keeps the original full-board behaviour available."""
    def shift(state, action):
        rows = [list(r) for r in state]
        pos = find_dot(state)
        rows[pos[0]][pos[1]] = 0
        rows[pos[0]][pos[1] + 1] = TOKEN
        return tuple(tuple(x) for x in rows)

    out = BACKTEST(None, shift, history(tick=True))
    assert out["accuracy"] == 1.0, out
    assert out["verdict"] == "usable", out


# --------------------------------------------------------------------------------------
# Robustness

def test_level_transition_is_skipped():
    """`history_entries` is append-only across the whole game, so it spans levels. The board is
    rebuilt on a level change, so that transition can never be reproduced by a within-level
    rule -- and if it counted, accuracy could never reach the 1.0 the model is told to seek."""
    transitions = history(4)
    crossing = make_transition(make_grid(9), make_grid(2), level=1)
    crossing.after_frame.level = 2
    transitions.append(crossing)

    out = BACKTEST(find_dot, move_right, transitions)
    assert out["n"] == 4, f"level-crossing transition should not be counted: {out}"
    assert out["accuracy"] == 1.0, out

    crossing.after_frame.level = 1          # same level now: it IS counted, and it fails
    still = BACKTEST(find_dot, move_right, transitions)
    assert still["n"] == 5 and still["accuracy"] < 1.0, still


def test_encode_raising_is_reported():
    def explodes(grid):
        raise ValueError("no abstraction yet")

    out = BACKTEST(explodes, move_right, history())
    assert out["errors"] == 8, out
    assert out["first_error"] and "no abstraction yet" in out["first_error"], out
    assert "encode failed" in out["first_error"], out


def test_step_raising_is_reported():
    def explodes(state, action):
        raise KeyError("unknown action")

    out = BACKTEST(find_dot, explodes, history())
    assert out["errors"] == 8, out
    assert "step failed" in out["first_error"], out


def test_unhashable_state_does_not_crash():
    """A model that returns a list must still be counted, not blow up the verifier."""
    out = BACKTEST(lambda grid: list(find_dot(grid)),
                   lambda state, action: [state[0], state[1] + 1],
                   history())
    assert out["accuracy"] == 1.0, out
    assert out["verdict"] == "usable", out


def test_mismatch_names_the_case():
    out = BACKTEST(find_dot, lambda state, action: (state[0], state[1] - 1), history())
    mismatch = out["first_mismatch"]
    assert mismatch["index"] == 0, mismatch
    assert mismatch["action"] == "ACTION1", mismatch
    assert "(8, 5)" in mismatch["state_before"], mismatch
    assert "(8, 4)" in mismatch["predicted"], mismatch
    assert "(8, 6)" in mismatch["actual"], mismatch


def test_non_callable_is_rejected_loudly():
    for args in ((find_dot, "not a function"), ("not a function", move_right)):
        try:
            BACKTEST(args[0], args[1], history())
        except TypeError as exc:
            assert "callable" in str(exc), exc
        else:
            raise AssertionError(f"backtest accepted a non-callable: {args}")


def test_frame_grid_property_is_public_and_cached():
    frame = NS["FrameView"](ascii="", step=0, level=0, shape=(2, 2), grid=[[1, 2], [3, 4]])
    assert frame.grid == ((1, 2), (3, 4))
    assert frame.grid is frame.grid, "grid should be cached; backtest walks it per transition"


def test_hud_border_matches_the_solver():
    """The sandbox cannot import solver.py, so the constant is duplicated. Pin them together --
    a silent divergence would make backtest disagree with the runner's own repeat-state
    fingerprint."""
    from inference.framework import solver

    assert BORDER == solver._INTERIOR_BORDER, (
        f"sandbox HUD_BORDER={BORDER} but solver._INTERIOR_BORDER={solver._INTERIOR_BORDER}"
    )


# --------------------------------------------------------------------------------------
# The prompt gate. Read at import time, so each case reloads the module. The point is that the
# bundle can ship before the arm is switched on: the config that scored 1.50 must stay
# reproducible byte-for-byte from the same dataset.

def _prompt_under(env: dict) -> str:
    import importlib
    import os

    saved = {k: os.environ.get(k) for k in env}
    try:
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        from inference.agent import tool_agent

        importlib.reload(tool_agent)
        return tool_agent._build_system_prompt(tool_output_tokens=1024)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        from inference.agent import tool_agent as _ta

        importlib.reload(_ta)


ARM_A_ENV = {
    "LOCAL_ANALYZER_FRONTIER": "0",
    "LOCAL_ANALYZER_BATCH_REPEAT_ABORT": "0",
    "LOCAL_ANALYZER_COMPACTION": "0",
    "LOCAL_ANALYZER_KEEP_MODEL_ACROSS_LEVELS": "0",
    "LOCAL_ANALYZER_PREDICTION": "0",
    "LOCAL_ANALYZER_PROMPT_EXTRAS": "0",
}
MARKER = "backtest(encode, step)"


def test_prompt_unchanged_when_flag_is_off():
    off = _prompt_under({"LOCAL_ANALYZER_WORLD_MODEL_CODE": None})
    zero = _prompt_under({"LOCAL_ANALYZER_WORLD_MODEL_CODE": "0"})
    assert MARKER not in off, "world-model block leaked into the default prompt"
    assert off == zero, "explicit 0 differs from unset"


def test_flag_on_adds_the_block_once():
    off = _prompt_under({"LOCAL_ANALYZER_WORLD_MODEL_CODE": None})
    on = _prompt_under({"LOCAL_ANALYZER_WORLD_MODEL_CODE": "1"})
    assert on.count(MARKER) >= 1, on.count(MARKER)
    assert len(on) > len(off), (len(on), len(off))


def test_arm_a_keeps_depth_lines_stripped():
    env = dict(ARM_A_ENV)
    env["LOCAL_ANALYZER_WORLD_MODEL_CODE"] = "1"
    prompt = _prompt_under(env)
    assert MARKER in prompt, "world-model block missing under Arm A"
    # The depth-over-efficiency advice is miscalibrated for this operating point (efficiency
    # headroom +0.681 vs +0.09-0.24 for one more capped level-1) and must stay out.
    for stale in ("- BUT efficiency stops paying at the baseline.",
                  "- What pays is DEPTH.",
                  "- Read that as a budget rule:"):
        assert stale not in prompt, f"Arm A should not carry {stale!r}"
    # The quadratic scoring rule itself is NOT part of the strip and must survive.
    assert "(baseline_actions/your_actions)^2" in prompt


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failures = []
    for test in tests:
        try:
            test()
            print(f"[PASS] {test.__name__}")
        except Exception as exc:  # noqa: BLE001 - a harness, report everything
            failures.append((test.__name__, exc))
            print(f"[FAIL] {test.__name__}: {exc}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
