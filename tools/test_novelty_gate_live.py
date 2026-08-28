"""Does the SHIPPED step_env actually halt a batch that goes in circles?

Run: `python tools/test_novelty_gate_live.py`. No GPU, no LLM, no network.

`tools/test_novelty_gate.py` lifts the gate's constants out of the generated
solver and replays archived frames through an equivalent state machine. That
proves the arithmetic and the calibration agree. It does not prove the patch is
wired into the code path that runs.

This drives the real `_HarnessGameSession.step_env` from
`notebooks/corvid-source/.../solver.py` -- the exact function the notebook calls
-- against a scripted environment, and asserts the batch stops with
`stop_reason="revisited_state"` at the right action.
"""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "notebooks" / "corvid-source" / "src"
for _p in (SRC / "ARC3-Inference", SRC / "corvid-framework" / "src"):
    sys.path.insert(0, str(_p))

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


try:
    import arcengine
    import corvid.game
    import inference.framework.solver as S
except Exception as exc:  # noqa: BLE001
    print(f"  [skip] cannot import the solver ({type(exc).__name__}: {exc})")
    print("         needs arcengine and imageio installed locally.")
    raise SystemExit(0)

if not hasattr(S, "_interior_state_key"):
    print("  [skip] novelty-gate is not in ACTIVE_ARMS, so the code is not in the tree.")
    raise SystemExit(0)

PATIENCE = S._NOVELTY_PATIENCE
SIZE = 20


def grid(tag: int):
    """A board whose INTERIOR encodes `tag`, so distinct tags are distinct states."""
    g = [[0] * SIZE for _ in range(SIZE)]
    g[SIZE // 2][SIZE // 2] = tag
    return g


class FakeRaw:
    def __init__(self, g, state):
        self.frame = [g, g]
        self.state = state
        self.available_actions = [arcengine.GameAction.ACTION1.value]
        self.levels_completed = 0


class FakeFrame:
    def __init__(self, g):
        self.data = g


class FakeState:
    """Mirrors the surface of corvid.game.GameState that step_env touches."""

    def __init__(self, g, state):
        self.raw = FakeRaw(g, state)
        self.frame = FakeFrame(g)
        self.levels_completed = 0
        self.just_won_level = False
        self.won = False
        self.available_actions = [arcengine.GameAction.ACTION1.value]


class FakeGame:
    """Replays a scripted list of board tags, one per action."""

    def __init__(self, tags):
        self.tags = list(tags)
        self.index = 0
        self.number_of_levels = 4
        self.game_id = "fake-0000"
        # The real record type, not a stub -- the solver writes into it.
        self.game_run = corvid.game.GameRun(
            game_id=self.game_id,
            number_of_levels=self.number_of_levels,
            base_actions_per_level=[10] * self.number_of_levels,
        )
        self._state = FakeState(grid(self.tags[0]), arcengine.GameState.NOT_FINISHED)

    @property
    def current_state(self):
        return self._state

    def execute_action(self, action, generated_tokens=0, uncached_input_tokens=0):
        self.index += 1
        tag = self.tags[min(self.index, len(self.tags) - 1)]
        self._state = FakeState(grid(tag), arcengine.GameState.NOT_FINISHED)
        return self._state


def make_session(tags):
    game = FakeGame(tags)
    sess = S._HarnessGameSession.__new__(S._HarnessGameSession)
    sess.solver = types.SimpleNamespace(max_runtime_s_per_game=9999.0, label="test")
    sess.game = game
    sess.analyzer = types.SimpleNamespace()
    sess.game_index = 0
    sess.pass_index = 0
    sess.state_path = Path("nul")
    sess.transcript_path = Path("nul")
    sess.analysis_html_relpath = ""
    sess.stop_event = threading.Event()
    sess.viewer_data_path = Path("nul")
    sess.started_at = 0.0
    sess.history_entries = []
    sess.viewer_events = []
    sess.analysis_step = 0
    sess.last_engine_action = None
    sess.token_baseline = 0
    # `action_count` is a read-only property derived from history_entries.
    # Neutralise only the I/O, never the decision logic under test.
    sess.write_runtime_state = lambda *a, **k: None
    sess.write_viewer_payload = lambda *a, **k: None
    sess.should_stop = lambda: False
    return sess, game


def run_batch(tags, n_actions):
    sess, game = make_session(tags)
    actions = [{"action": "ACTION1"} for _ in range(n_actions)]
    payload = sess.step_env({"actions": actions})
    return payload, game


print(f"=== the shipped gate (patience {PATIENCE}) on a batch that goes in circles")

# Every action returns the board to tag 1: dead from action 2 onward.
payload, game = run_batch([1] * 40, 30)
executed = payload.get("executed_count")
chk("the batch was cut short", bool(payload.get("stopped_early")),
    f"executed {executed} of {payload.get('requested_count')}")
chk("the reason names the gate", payload.get("stop_reason") == "revisited_state",
    str(payload.get("stop_reason")))
chk("it explains itself to the model",
    "circles" in str(payload.get("stop_detail", "")),
    str(payload.get("stop_detail"))[:80])
# PATIENCE + 2, not + 1. The visited set is not seeded with the board the batch
# STARTS from, so the first action always lands on an unseen state and only
# populates the set; the dead streak can begin no earlier than action 2, and the
# halt lands one action later than the patience alone suggests. Conservative --
# it delays the first possible halt of a game by exactly one action -- and worth
# pinning so a future change to the seeding is not silently absorbed here.
chk(f"it stopped at the patience boundary ({PATIENCE} + 2)",
    executed == PATIENCE + 2, f"executed {executed}, expected {PATIENCE + 2}")

print("\n=== a batch that keeps finding new states must run to completion")
payload, game = run_batch(list(range(1, 60)), 30)
chk("nothing was cut short", not payload.get("stopped_early"),
    f"executed {payload.get('executed_count')} of 30, "
    f"stop_reason={payload.get('stop_reason')}")
chk("no revisited_state reason", payload.get("stop_reason") != "revisited_state")

print("\n=== a streak that breaks before patience must not trip the gate")
# 5 dead, then novel, then 5 dead: neither streak reaches PATIENCE+1 at 8.
tags = [1] + [1] * 5 + list(range(50, 56)) + [70] * 5
payload, game = run_batch(tags, len(tags) - 1)
chk("short streaks are tolerated", payload.get("stop_reason") != "revisited_state",
    f"stop_reason={payload.get('stop_reason')}, executed={payload.get('executed_count')}")

print("\n=== the visited set must be per level, not per game")
sess, game = make_session([1] * 40)
seen = {}
sess._novelty_seen = seen
sess.step_env({"actions": [{"action": "ACTION1"} for _ in range(12)]})
chk("states were recorded under a level key", bool(seen), f"levels tracked: {list(seen)}")
chk("only one level was touched", len(seen) == 1, str(list(seen)))

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)

