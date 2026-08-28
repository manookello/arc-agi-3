"""Play all 25 local games through the REAL Corvid harness, with no GPU.

Run: `python tools/offline_harness_test.py [--actions N] [--games N]`

What this is and is not. Corvid's policy is Qwen3.8-27B behind vLLM, which needs
a GPU; this machine has an Intel HD 520, so play *quality* cannot be measured
here at all. What can be measured is everything else, and it is the part that
breaks: whether the harness drives all 25 real games end to end, whether
`novelty-gate` engages on real boards rather than only on the scripted fixtures
in `test_novelty_gate_live.py`, and what the gate does to a real trajectory.

The policy is a fixed-seed pseudo-random one, so the arm can be A/B'd against
itself deterministically: the same seed with the gate on and off differs only by
the gate. A random policy is a weak agent, but it is an honest one for this
purpose -- it generates exactly the aimless revisiting the gate exists to cut,
and it cannot flatter the result by being clever.

Reported RHAE is the official formula, and is a property of the random policy,
NOT of Corvid. Do not compare it to a real run.
"""

from __future__ import annotations

import argparse
import random
import sys
import threading
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "notebooks" / "corvid-source" / "src"
for _p in (SRC / "ARC3-Inference", SRC / "corvid-framework" / "src"):
    sys.path.insert(0, str(_p))
sys.path.insert(0, str(REPO))

import arcengine  # noqa: E402
import arc_agi  # noqa: E402
import corvid.game_api as game_api  # noqa: E402
import inference.framework.solver as S  # noqa: E402
from run_offline_test import game_score  # noqa: E402

ENV_DIR = REPO / "data" / "environment_files"


def make_session(game):
    """A harness session with the I/O stubbed and the decision logic intact."""
    sess = S._HarnessGameSession.__new__(S._HarnessGameSession)
    sess.solver = types.SimpleNamespace(max_runtime_s_per_game=1e9, label="offline")
    sess.game = game
    sess.analyzer = types.SimpleNamespace(generated_tokens=0)
    sess.game_index = 0
    sess.pass_index = 0
    sess.state_path = Path("nul")
    sess.transcript_path = Path("nul")
    sess.analysis_html_relpath = ""
    sess.stop_event = threading.Event()
    sess.viewer_data_path = Path("nul")
    sess.started_at = time.time()
    sess.history_entries = []
    sess.viewer_events = []
    sess.analysis_step = 0
    sess.last_engine_action = None
    sess.token_baseline = 0
    sess.write_runtime_state = lambda *a, **k: None
    sess.write_viewer_payload = lambda *a, **k: None
    sess.should_stop = lambda: False
    return sess


def interior(game):
    return S._interior_state_key(S._grid_from_state(game.current_state))


def play(env_name, max_actions, batch, seed, gate):
    """Play one game. `gate` False neutralises the halt without touching anything else."""
    spec = game_api.ArcadeSpec(operation_mode=arc_agi.OperationMode.OFFLINE,
                              environments_dir=str(ENV_DIR))
    game = game_api.GameAPI(env_name=env_name, arcade_spec=spec)
    game.start_game()
    sess = make_session(game)
    rng = random.Random(seed)

    original = S._NOVELTY_PATIENCE
    if not gate:
        S._NOVELTY_PATIENCE = 10**9  # unreachable -> the halt can never fire

    halts = 0
    seen: set = set()
    dead = 0
    actions = 0
    try:
        while actions < max_actions:
            names = S._engine_action_names(game)
            if not names:
                break
            plan = []
            for _ in range(min(batch, max_actions - actions)):
                name = rng.choice(names)
                item = {"action": name}
                if name == "ACTION6":
                    item["row"] = rng.randrange(64)
                    item["col"] = rng.randrange(64)
                plan.append(item)
            before = len(sess.history_entries)
            payload = sess.step_env({"actions": plan})
            done = len(sess.history_entries) - before
            if done <= 0:
                break
            actions += done
            for entry in sess.history_entries[before:]:
                key = S._interior_state_key(
                    tuple(tuple(int(c) for c in row) for row in entry.frame.grid))
                if key in seen:
                    dead += 1
                seen.add(key)
            if payload.get("stop_reason") == "revisited_state":
                halts += 1
            if payload.get("run_complete") or payload.get("game_over"):
                break
    finally:
        S._NOVELTY_PATIENCE = original

    run = game.game_run
    levels = int(run.levels_completed or 0)
    rhae = game_score(list(run.actions_per_level or []),
                      list(game.base_actions_per_level or []),
                      levels, int(game.number_of_levels))
    return {"game": env_name, "actions": actions, "dead": dead, "levels": levels,
            "rhae": rhae, "halts": halts}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions", type=int, default=300, help="action cap per game")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--games", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=20260828)
    args = ap.parse_args(argv[1:])

    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                            environments_dir=str(ENV_DIR))
    names = [e.game_id for e in arcade.get_environments()]
    if args.games:
        names = names[: args.games]
    print(f"{len(names)} local games, cap {args.actions} actions/game, "
          f"batches of {args.batch}, seed {args.seed}\n")

    arms = {}
    for gate in (True, False):
        label = "gate ON" if gate else "gate OFF"
        t0 = time.time()
        rows = [play(n, args.actions, args.batch, args.seed, gate) for n in names]
        arms[label] = rows
        print(f"{label:9} {sum(r['actions'] for r in rows):>6} actions  "
              f"{sum(r['levels'] for r in rows):>3} levels  "
              f"{sum(r['halts'] for r in rows):>4} halts  "
              f"dead {100 * sum(r['dead'] for r in rows) / max(1, sum(r['actions'] for r in rows)):.1f}%  "
              f"({time.time() - t0:.0f}s)")

    on, off = arms["gate ON"], arms["gate OFF"]
    print(f"\n{'game':7}{'acts ON':>9}{'acts OFF':>10}{'halts':>7}{'dead% ON':>10}{'dead% OFF':>11}{'levels':>8}")
    print("-" * 62)
    for a, b in zip(on, off):
        print(f"{a['game'].split('-')[0]:7}{a['actions']:>9}{b['actions']:>10}{a['halts']:>7}"
              f"{100 * a['dead'] / max(1, a['actions']):>10.1f}"
              f"{100 * b['dead'] / max(1, b['actions']):>11.1f}{a['levels']:>8}")

    for label, rows in arms.items():
        acts = sum(r["actions"] for r in rows)
        print(f"\n{label}: {acts} actions, {sum(r['dead'] for r in rows)} dead "
              f"({100 * sum(r['dead'] for r in rows) / max(1, acts):.1f}%), "
              f"{sum(r['levels'] for r in rows)} levels, "
              f"mean RHAE {sum(r['rhae'] for r in rows) / len(rows):.3f} "
              f"(random policy -- NOT a Corvid score)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
