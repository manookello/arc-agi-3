"""Paired per-game comparison of two offline runs, with a bootstrap confidence interval.

Why paired, and why not `final_score`: the 25 games differ enormously from each other, so
an unpaired difference of means is swamped by which games are in the set. Pairing by
`game_id` removes that. And the primary metric is `levels_completed` (per-game sd ~0.73),
NOT `final_score` (sd ~3.73) -- the quadratic efficiency term plus level weighting gives
final_score roughly 5x the relative variance, which is most of why single runs kept reading
as signal. One 25-game run resolves only ~+/-1.2 in mean per-game final_score.

Gate: ship only at P(true delta > 0) >= 0.90 on levels_completed.

This is the tool PLAN.md Phase 0 asked for. Treat its verdict as necessary, not sufficient:
under the old token-bound offline shape the benchmark disagreed with leaderboard ground
truth on 3 of 3 comparisons, so also run tools/dead_action_rate.py, which ranked all four
known runs the way the leaderboard did.

Usage:
    python tools/paired_compare.py BASELINE_DIR CANDIDATE_DIR
    python tools/paired_compare.py BASELINE_DIR CANDIDATE_DIR --per-game

Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

CONFIDENCE = 0.90
BOOTSTRAP_SAMPLES = 10_000
SEED = 0
GATE_P = 0.90


def load_runs(run_dir: Path) -> dict[str, dict]:
    path = run_dir / "benchmark.json"
    if not path.is_file():
        raise SystemExit(f"no benchmark.json under {run_dir}")
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = data.get("game_runs") or data.get("runs") or []
    if isinstance(runs, dict):
        runs = list(runs.values())
    out: dict[str, dict] = {}
    for run in runs:
        # Game ids carry a per-run suffix (`ft09-0d8bbf25`); the 4-char prefix is the game.
        key = str(run.get("game_id", "?")).split("-")[0]
        out[key] = run
    return out


def metrics(run: dict) -> dict[str, float]:
    actions = sum(run.get("actions_per_level") or []) or 0
    levels = float(run.get("levels_completed") or 0)
    return {
        "levels_completed": levels,
        "final_score": float(run.get("final_score") or 0.0),
        # Immune to a time box that holds tokens fixed and lets actions float.
        "levelups_per_100_actions": (levels / actions * 100.0) if actions else 0.0,
    }


def bootstrap(deltas: list[float]) -> tuple[float, float, float, float]:
    """Return (mean, lo, hi, P(true mean > 0)) by resampling the paired deltas."""
    rng = random.Random(SEED)
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.5
    means = []
    for _ in range(BOOTSTRAP_SAMPLES):
        means.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    tail = (1.0 - CONFIDENCE) / 2.0
    lo = means[int(tail * BOOTSTRAP_SAMPLES)]
    hi = means[min(BOOTSTRAP_SAMPLES - 1, int((1.0 - tail) * BOOTSTRAP_SAMPLES))]
    better = sum(1 for m in means if m > 0) / BOOTSTRAP_SAMPLES
    return sum(deltas) / n, lo, hi, better


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    parser.add_argument("--per-game", action="store_true", help="show the per-game breakdown")
    args = parser.parse_args()

    base = load_runs(args.baseline_dir)
    cand = load_runs(args.candidate_dir)
    shared = sorted(set(base) & set(cand))
    if not shared:
        raise SystemExit("no game_ids in common - are these the same benchmark?")

    only_base = sorted(set(base) - set(cand))
    only_cand = sorted(set(cand) - set(base))
    print(f"\nbaseline  {args.baseline_dir.name}  ({len(base)} games)")
    print(f"candidate {args.candidate_dir.name}  ({len(cand)} games)")
    print(f"paired on {len(shared)} shared games")
    if only_base or only_cand:
        print(f"  dropped: baseline-only {only_base or '-'}, candidate-only {only_cand or '-'}")

    verdict_p = None
    for name in ("levels_completed", "final_score", "levelups_per_100_actions"):
        deltas = [metrics(cand[g])[name] - metrics(base[g])[name] for g in shared]
        mean, lo, hi, better = bootstrap(deltas)
        wins = sum(1 for d in deltas if d > 0)
        losses = sum(1 for d in deltas if d < 0)
        ties = len(deltas) - wins - losses
        tag = "  <-- PRIMARY" if name == "levels_completed" else ""
        print(f"\n  {name}{tag}")
        print(f"    mean delta {mean:+.3f}   90% CI [{lo:+.3f}, {hi:+.3f}]   "
              f"P(better) {better:.2f}")
        print(f"    won {wins}, lost {losses}, tied {ties}")
        if name == "levels_completed":
            verdict_p = better

    print()
    if verdict_p is None:
        print("VERDICT: no primary metric computed")
        return 1
    if verdict_p >= GATE_P:
        print(f"VERDICT: PASS - P(better) {verdict_p:.2f} >= {GATE_P:.2f} on levels_completed")
        rc = 0
    else:
        print(f"VERDICT: NOT PROVEN - P(better) {verdict_p:.2f} < {GATE_P:.2f} on levels_completed")
        print("  A single 25-game run cannot resolve a small effect. Either pool more runs")
        print("  or gate on tools/dead_action_rate.py, which tracked the leaderboard 5/5.")
        rc = 1

    if args.per_game:
        print("\n  per game (levels, final_score):")
        for g in shared:
            b, c = metrics(base[g]), metrics(cand[g])
            print(f"    {g:6s} levels {b['levels_completed']:.0f} -> {c['levels_completed']:.0f}"
                  f"   score {b['final_score']:6.2f} -> {c['final_score']:6.2f}"
                  f"   ({c['final_score'] - b['final_score']:+.2f})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
