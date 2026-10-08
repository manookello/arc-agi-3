"""How many levels would a given analysis-step budget buy? A Kaplan-Meier view of level clearing.

    python kaggle_submission_sheet/steps_curve.py <run_dir> [<run_dir> ...]

Every level attempt is (steps spent, cleared?). The level a game was on when the clock ran out is
right-censored -- not a failure -- so the per-step clearing hazard is estimated without assuming those
levels were hopeless. The curve is then rolled forward: a game plays levels in sequence, each one taking
a number of steps drawn from the fitted distribution (with its plateau of never-clearing), until its
step budget is spent. Games differ (depth, zero-level games), so this is a pooled, rough model -- read
the ratios between budgets, not the absolute numbers, and compare the 23-step row to reality (~42/run).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_levels import segments  # noqa: E402


def km(attempts):
    """[(steps, cleared)] -> hazard per step index h[s] = P(clear at step s | not cleared before s)."""
    horizon = max(s for s, _ in attempts)
    h = []
    for s in range(1, horizon + 1):
        at_risk = sum(1 for d, _ in attempts if d >= s)
        events = sum(1 for d, c in attempts if c and d == s)
        h.append(events / at_risk if at_risk else 0.0)
    return h


def simulate(h, budget, games=25, trials=4000, tail_hazard=None, seed=7):
    rnd = random.Random(seed)
    tail = h[-1] if tail_hazard is None else tail_hazard
    total = 0
    for _ in range(trials):
        for _ in range(games):
            left, levels = budget, 0
            while left > 0:
                s = 0
                cleared = False
                while left > 0:
                    s += 1
                    left -= 1
                    hz = h[s - 1] if s - 1 < len(h) else tail
                    if rnd.random() < hz:
                        cleared = True
                        break
                if cleared:
                    levels += 1
                else:
                    break
            total += levels
    return total / trials


def main() -> int:
    attempts = []
    for run in sys.argv[1:]:
        for path in sorted((Path(run) / "artifacts").glob("*_events.jsonl")):
            segs = segments(path)
            for i, s in enumerate(segs):
                steps = max(1, len(s["steps"]))
                attempts.append((steps, bool(s["cleared"]) and i < len(segs) - 1))
    h = km(attempts)
    surv, curve = 1.0, []
    for s, hz in enumerate(h, 1):
        surv *= 1 - hz
        curve.append((s, 1 - surv))
    print(f"level attempts {len(attempts)}  (cleared {sum(c for _, c in attempts)}, censored {sum(not c for _, c in attempts)})")
    print("P(level cleared within s steps | reached):  " + "  ".join(f"s={s}: {p:.2f}" for s, p in curve if s in (3, 5, 8, 10, 15, 20, 25, 30)))
    late = [hz for s, hz in enumerate(h, 1) if s > 16]
    tail = sum(late) / len(late) if late else 0.0
    print(f"hazard past step 16 (per step): {tail:.3f}")
    print("\nsteps per game -> expected levels per 25 games (pooled model; reality at ~23 steps is ~42)")
    base = simulate(h, 23, tail_hazard=tail)
    for budget in (23, 25, 30, 35, 40, 46, 60):
        v = simulate(h, budget, tail_hazard=tail)
        print(f"  {budget:3d} steps/game: {v:5.1f} levels  ({100 * (v / base - 1):+.0f}% vs 23)")
    print("\nfaster clearing: every level's hazard scaled up (smarter steps), budget fixed at 23")
    for factor in (1.25, 1.5, 2.0):
        v = simulate([min(0.95, x * factor) for x in h], 23, tail_hazard=min(0.95, tail * factor))
        print(f"  hazard x{factor}: {v:5.1f} levels  ({100 * (v / base - 1):+.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
