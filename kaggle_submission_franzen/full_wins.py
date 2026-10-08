"""Full wins (every level of a game cleared) and levels per pass, over every crowded pass of this stack.

    python kaggle_submission_franzen/full_wins.py

The 2026-10-07 target is >= 15 of 25 games fully won and >= 130 levels per pass. This prints where each pass
stands against both, which games have ever been fully won, and how often, so a strategy can be judged by which
games it must flip.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import mean

from walls import FRANZEN, OTHER, SCHED, load


def main() -> int:
    passes = []
    depth, L = defaultdict(list), {}
    for run in FRANZEN + SCHED + OTHER:
        for p in load(run):
            passes.append((run, p))
            for r in p:
                g = r["game_id"][:4]
                depth[g].append(r["levels_completed"])
                L[g] = r["number_of_levels"]
    wins = [sum(r["levels_completed"] >= r["number_of_levels"] for r in p) for _, p in passes]
    levels = [sum(r["levels_completed"] for r in p) for _, p in passes]
    print(f"{len(passes)} crowded passes, {sum(L.values())} levels in the public 25")
    print(f"full wins per pass: mean {mean(wins):.1f}, min {min(wins)}, max {max(wins)}")
    print(f"levels per pass   : mean {mean(levels):.1f}, min {min(levels)}, max {max(levels)}")
    print(f"passes with >=15 full wins: {sum(w >= 15 for w in wins)}; with >=130 levels: {sum(v >= 130 for v in levels)}")
    ever = [g for g in L if max(depth[g]) >= L[g]]
    print(f"games ever fully won in any pass: {len(ever)} of 25")
    print(f"\n{'game':5s} {'L':>2s} {'P(full)':>7s} {'best':>4s} {'mean':>5s}  depth distribution")
    for g in sorted(L, key=lambda g: (-sum(d >= L[g] for d in depth[g]) / len(depth[g]), -mean(depth[g]) / L[g])):
        v = depth[g]
        hist = " ".join(f"{k}:{v.count(k)}" for k in range(L[g] + 1) if v.count(k))
        print(f"{g:5s} {L[g]:2d} {sum(d >= L[g] for d in v) / len(v):7.0%} {max(v):4d} {mean(v):5.2f}  {hist}")
    by_p = sorted(L, key=lambda g: -sum(d >= L[g] for d in depth[g]) / len(depth[g]))
    p15 = [sum(d >= L[g] for d in depth[g]) / len(depth[g]) for g in by_p[:15]]
    print(f"\nthe 15 most-often-won games: P(full win) {', '.join(f'{p:.0%}' for p in p15)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
