"""Where do the levels and the score go? A diagnosis over sheetu12b runs.

    python kaggle_submission_sheet/diagnose.py <run_dir> [<run_dir> ...]

Per game and pooled over runs:
  * score decomposition: the depth ceiling 100*k(k+1)/(L(L+1)) at the depth reached, vs the score actually
    earned -- the gap is action inefficiency on cleared levels (the scorer squares baseline/actions);
  * time: when the last action and the last level-up happened, and how much of the 2 h clock ran after
    the game's last action (idle) or after its last level-up (stuck);
  * idle stretches: the longest gap between consecutive actions;
  * reachability: each game's best depth across the runs, and the score that best-of-runs would earn.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

CLOCK = 7200.0


def game_rows(run: Path) -> list[dict]:
    bench = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    score = json.loads((run / "score.json").read_text(encoding="utf-8"))["games"]
    rows = []
    for r in bench["game_runs"]:
        L = int(r["number_of_levels"])
        k = int(r.get("levels_completed") or 0)
        base = list(r.get("base_actions_per_level") or [])
        used = list(r.get("actions_per_level") or [])
        hist = r.get("history") or []
        times = [float(h.get("wallclock_seconds") or 0) for h in hist]
        # level-up times: cumulative action counts per level
        ups, acc = [], 0
        for i in range(k):
            acc += used[i]
            ups.append(times[acc - 1] if 0 < acc <= len(times) else None)
        eff = []
        for i in range(k):
            a, b = used[i], base[i]
            eff.append(min(1.15, (b / a) ** 2) if a > 0 else 1.15)
        denom = L * (L + 1) / 2
        ceiling = 100.0 * k * (k + 1) / (L * (L + 1))
        earned = float(score.get(r["game_id"], {}).get("score", 0.0))
        gaps = [b - a for a, b in zip(times, times[1:])]
        rows.append({
            "run": run.name, "game": r["game_id"][:4], "L": L, "k": k, "actions": len(hist),
            "ceiling": ceiling, "earned": earned, "eff": eff, "base": base[:k], "used": used[:k],
            "first_action": times[0] if times else None, "last_action": times[-1] if times else None,
            "last_up": ups[-1] if ups else None, "ups": ups,
            "idle_end": CLOCK - (times[-1] if times else 0.0),
            "stuck_end": CLOCK - (ups[-1] if ups and ups[-1] is not None else 0.0),
            "max_gap": max(gaps) if gaps else None,
            "next_level_score": 100.0 * (k + 1) * (k + 2) / (L * (L + 1)) - ceiling if k < L else 0.0,
            "denom": denom,
        })
    return rows


def main() -> int:
    runs = [Path(p) for p in sys.argv[1:]]
    rows = [row for run in runs for row in game_rows(run)]
    n_runs = len(runs)

    print("== score decomposition, pooled (per run means)")
    for run in runs:
        rr = [r for r in rows if r["run"] == run.name]
        ceil = sum(r["ceiling"] for r in rr) / 25
        earned = sum(r["earned"] for r in rr) / 25
        print(f"  {run.name:22s} earned {earned:5.2f} of a depth ceiling {ceil:5.2f}  -> efficiency keeps "
              f"{100 * earned / ceil:4.1f}%  | levels {sum(r['k'] for r in rr)}")
    effs = [e for r in rows for e in r["eff"]]
    print(f"  per cleared level, the scorer's efficiency factor min(1.15,(base/actions)^2): p25 {st.quantiles(effs, n=4)[0]:.2f} "
          f"median {st.median(effs):.2f} p75 {st.quantiles(effs, n=4)[2]:.2f}; share >= 1.0: "
          f"{100 * sum(e >= 1.0 for e in effs) / len(effs):.0f}%; share < 0.25 (>2x baseline actions): "
          f"{100 * sum(e < 0.25 for e in effs) / len(effs):.0f}%  (n={len(effs)} cleared levels)")
    by_level = {}
    for r in rows:
        for i, e in enumerate(r["eff"]):
            by_level.setdefault(i + 1, []).append(e)
    print("  efficiency by level index: " + ", ".join(f"L{i}: {st.median(v):.2f} (n={len(v)})" for i, v in sorted(by_level.items())))

    print("\n== the clock: when do games stop acting / stop levelling (minutes into the 120)")
    idle = [r["idle_end"] / 60 for r in rows if r["last_action"] is not None]
    stuck = [r["stuck_end"] / 60 for r in rows]
    print(f"  minutes of clock left after a game's LAST ACTION: median {st.median(idle):.0f}, "
          f"games idle >= 30 min at the end: {sum(i >= 30 for i in idle)}/{len(idle)}, >= 60 min: {sum(i >= 60 for i in idle)}")
    print(f"  minutes left after the LAST LEVEL-UP (or the start): median {st.median(stuck):.0f}; "
          f"games whose last level-up came in the final 30 min (still progressing): "
          f"{sum(1 for r in rows if r['last_up'] is not None and r['last_up'] >= CLOCK - 1800)}/{len(rows)}")
    gaps = [r["max_gap"] / 60 for r in rows if r["max_gap"] is not None]
    print(f"  longest gap between two actions in a game: median {st.median(gaps):.0f} min, >= 30 min in "
          f"{sum(g >= 30 for g in gaps)}/{len(gaps)} game-runs")
    ups = [u / 60 for r in rows for u in r["ups"] if u is not None]
    print(f"  level-ups by minute: " + ", ".join(f"{a}-{a + 30}: {sum(a <= u < a + 30 for u in ups)}" for a in range(0, 120, 30)))

    print("\n== per game over all runs")
    print(f"  {'game':5s} {'L':>2s}  depth per run   best  ceiling-at-best  mean earned  idle-at-end(min)  final-level actions")
    best_total_levels, best_total_score = 0, 0.0
    for game in sorted({r["game"] for r in rows}):
        g = [r for r in rows if r["game"] == game]
        L = g[0]["L"]
        depths = [r["k"] for r in g]
        best = max(depths)
        best_total_levels += best
        best_total_score += max(r["earned"] for r in g)
        final_actions = [r["actions"] - sum(r["used"]) for r in g]
        print(f"  {game:5s} {L:2d}  {str(depths):14s} {best:4d}  {100 * best * (best + 1) / (L * (L + 1)):14.1f}  "
              f"{st.mean(r['earned'] for r in g):11.2f}  {str([round(r['idle_end'] / 60) for r in g]):17s} {final_actions}")
    print(f"\n  best-of-{n_runs} per game: {best_total_levels} levels, public-25 score {best_total_score / 25:.2f} "
          f"(the lottery ceiling of this exact harness)")
    zero = [r for r in rows if r["k"] == 0]
    print(f"  zero-level game-runs: {len(zero)} ({sorted({r['game'] for r in zero})}); "
          f"actions they took: {[r['actions'] for r in zero]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
