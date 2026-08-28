"""Score an offline 25-game run by DEAD-ACTION RATE — the offline A/B gate.

Why this metric and not `benchmark.json` mean score: the offline run is token-bound while
the leaderboard is action-bound, so mean score is measuring the wrong regime. Over the four
runs whose leaderboard result we know, mean score ranked them correctly in 1 of 5
discriminating pairs; pooled dead-action rate got 5 of 5, including correctly flagging the
known ACTION7 regression as the worst config.

    config            LB     offline mean   dead%
    hud-signal        1.05   0.96           54.6
    ACTION7           0.83   2.45           57.2   <- worst, correctly identified
    revert            1.05   1.98           52.0
    batch-cap (v5)    1.15   1.10           47.4   <- best, correctly identified

An action is DEAD when the board it produced — with a `--border` cell band masked out, so
HUD/timer ticks don't fake novelty — is one this level has already been in. Those actions
bought nothing, and scoring is (baseline/actions)^2 per level.

Gate on the POOLED rate (~2500-3800 actions per run), not the per-game mean: the paired
per-game delta for revert -> batch-cap was only -1.3pp with sd 20.9pp, i.e. not significant,
while the pooled delta was -4.6pp. Pooling is what makes this readable off a single run.

Usage:
    python tools/dead_action_rate.py RUN_DIR                 # score one run
    python tools/dead_action_rate.py BASELINE_DIR NEW_DIR    # A/B against a baseline
    python tools/dead_action_rate.py --per-game RUN_DIR      # add the per-game table

RUN_DIR is a directory holding `benchmark.json` and `intermediate_states.pkl` (the Kaggle
run output). Requires numpy; `arcengine` if installed makes unpickling exact, otherwise
missing classes fall back to attribute-only stubs, which is all this needs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import statistics
import sys
from pathlib import Path

import numpy as np

#: Reference points, so a new run can be read against known ground truth without hunting.
KNOWN_RUNS = [
    ("hud-signal", 1.05, 54.6),
    ("ACTION7 (regression)", 0.83, 57.2),
    ("revert", 1.05, 52.0),
    ("batch-cap v5", 1.15, 47.4),
]
BASELINE_DEAD_RATE = 47.4  # the config that scored 1.15


class _Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"_state": state})


class _Unpickler(pickle.Unpickler):
    """Load the run pickle even when a class it references isn't importable here."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return type(name, (_Stub,), {})


def interior_key(frame, border: int) -> str:
    """Hash the gameplay interior of a board, masking a `border`-cell band on every side.

    Mirrors `_interior_state_key` in the solver; kept independent on purpose so this stays
    a measurement of the logs rather than a re-run of the code being measured.
    """
    grid = np.asarray(frame)
    if grid.ndim != 2:
        grid = np.asarray(frame[-1])
    if grid.shape[0] > 2 * border and grid.shape[1] > 2 * border:
        grid = grid[border:-border, border:-border]
    return hashlib.md5(np.ascontiguousarray(grid).tobytes()).hexdigest()


def score_run(run_dir: Path, border: int) -> dict:
    bench_path = run_dir / "benchmark.json"
    pkl_path = run_dir / "intermediate_states.pkl"
    for path in (bench_path, pkl_path):
        if not path.is_file():
            raise SystemExit(f"{run_dir}: missing {path.name}")

    runs = json.loads(bench_path.read_text(encoding="utf-8"))["game_runs"]
    with pkl_path.open("rb") as handle:
        states = _Unpickler(handle).load()

    total = dead = novel = levels = 0
    per_game = []
    for state_list, run in zip(states, runs):
        keys = [interior_key(state.raw.frame[-1], border) for state in state_list]
        if not keys:
            continue
        seen = {keys[0]}
        game_dead = 0
        for key in keys[1:]:
            if key in seen:
                game_dead += 1
            seen.add(key)
        actions = len(keys) - 1
        total += actions
        dead += game_dead
        novel += actions - game_dead
        levels += run["levels_completed"]
        per_game.append(
            {
                "game": run["game_id"].split("-")[0],
                "actions": actions,
                "distinct": len(seen),
                "dead": game_dead,
                "rate": game_dead / actions if actions else 0.0,
                "levels": run["levels_completed"],
                "score": run["final_score"],
            }
        )

    if not total:
        raise SystemExit(f"{run_dir}: no actions found")
    return {
        "dir": run_dir,
        "actions": total,
        "dead": dead,
        "dead_rate": dead / total * 100,
        "novel_per_100": novel / total * 100,
        "levelups_per_100": levels / total * 100,
        "levels": levels,
        "mean_score": statistics.mean(r["final_score"] for r in runs),
        "per_game": per_game,
    }


def print_run(result: dict, per_game: bool) -> None:
    print(f"\n=== {result['dir'].name} ===")
    print(f"  actions                {result['actions']}")
    print(f"  dead actions           {result['dead']}")
    print(f"  DEAD-ACTION RATE       {result['dead_rate']:.1f}%   <- the gate")
    print(f"  novel states /100 act  {result['novel_per_100']:.1f}")
    print(f"  level-ups /100 act     {result['levelups_per_100']:.2f}  ({result['levels']} levels)")
    print(f"  offline mean score     {result['mean_score']:.2f}  (NOT a valid gate — see module docstring)")
    if per_game:
        print(f"\n  {'game':6}{'actions':>8}{'distinct':>9}{'dead':>6}{'dead%':>7}{'lvls':>6}{'score':>7}")
        for row in sorted(result["per_game"], key=lambda r: -r["rate"]):
            print(
                f"  {row['game']:6}{row['actions']:>8}{row['distinct']:>9}{row['dead']:>6}"
                f"{row['rate']*100:>7.1f}{row['levels']:>6}{row['score']:>7.2f}"
            )


def compare(base: dict, new: dict) -> int:
    delta = new["dead_rate"] - base["dead_rate"]
    print("\n=== A/B ===")
    print(f"  baseline {base['dir'].name:28} {base['dead_rate']:.1f}%")
    print(f"  candidate {new['dir'].name:27} {new['dead_rate']:.1f}%")
    print(f"  delta                                {delta:+.1f} pp")

    common = {r["game"]: r["rate"] for r in base["per_game"]}
    paired = [(r["rate"] - common[r["game"]]) for r in new["per_game"] if r["game"] in common]
    if len(paired) > 1:
        improved = sum(1 for d in paired if d < 0)
        print(
            f"  paired per-game: mean {statistics.mean(paired)*100:+.1f} pp, "
            f"sd {statistics.stdev(paired)*100:.1f} pp, improved in {improved}/{len(paired)} games"
        )
        print("  (per-game is noisy by design — the pooled rate above is the gate)")

    print()
    if delta <= -2.0:
        print("  VERDICT: PASS — pooled dead-action rate dropped materially. Worth submitting.")
        return 0
    if delta < 0:
        print("  VERDICT: WEAK — moved the right way but under the 2pp bar. Not clearly signal.")
        return 0
    print("  VERDICT: FAIL — dead-action rate did not improve. Do not submit.")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="run directory, or BASELINE then CANDIDATE")
    parser.add_argument("--border", type=int, default=3, help="HUD band width masked out (default 3)")
    parser.add_argument("--per-game", action="store_true", help="print the per-game table")
    args = parser.parse_args()

    if len(args.run_dirs) > 2:
        raise SystemExit("pass one run directory, or two (baseline then candidate)")

    results = [score_run(d, args.border) for d in args.run_dirs]
    for result in results:
        print_run(result, args.per_game)

    if len(results) == 2:
        return compare(results[0], results[1])

    print("\n  reference points (leaderboard vs pooled dead-action rate):")
    for label, lb, rate in KNOWN_RUNS:
        print(f"    {label:22} LB {lb:.2f}   dead {rate:.1f}%")
    delta = results[0]["dead_rate"] - BASELINE_DEAD_RATE
    print(f"\n  vs the 1.15 config ({BASELINE_DEAD_RATE}%): {delta:+.1f} pp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
