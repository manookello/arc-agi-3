"""Project the public-25 score of "model + model-free explorer on the levels it fails" from measured pieces.

    python kaggle_submission_franzen/explorer_projection.py [--bench data/run_traces/explorer_bench.json]

- p(k): the model's chance to clear level k once it reaches it, from the 32 crowded passes (walls.py's runs).
  For a level it never reached, use the game's own deepest observed rate (an assumption, flagged).
- e(k): 1 if the explorer cleared level k from its start within the bench budget, else 0 (explorer_bench.py).
- Chain: reach(k+1) = reach(k) * (p(k) + (1 - p(k)) * e(k)). Points: only model-cleared levels score (weight k);
  an explorer-cleared level scores ~0 (squared action efficiency) but lets the chain continue.
- Optimistic in one way: p(k) at deep levels comes from trajectories that got there on their own (selection), and
  the model may do worse on a level it reached without solving the one before. Conservative in another: the
  explorer's demonstration (Csaky passes the shortest winning sequence to the model) is not credited.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import walls  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, default=HERE.parent / "data" / "run_traces" / "explorer_bench.json")
    args = parser.parse_args()
    bench = json.loads(args.bench.read_text(encoding="utf-8")) if args.bench.is_file() else {}
    depth, L, gid = {}, {}, {}
    for run in walls.FRANZEN + walls.SCHED + walls.OTHER:
        for p in walls.load(run):
            for r in p:
                g = r["game_id"][:4]
                depth.setdefault(g, []).append(r["levels_completed"])
                L[g], gid[g] = r["number_of_levels"], r["game_id"]
    base_total, new_total, rows = 0.0, 0.0, []
    for g in sorted(depth):
        v, n = depth[g], L[g]
        p = []
        for k in range(1, n + 1):
            reached = sum(1 for d in v if d >= k - 1)
            cleared = sum(1 for d in v if d >= k)
            p.append(cleared / reached if reached else None)
        last = next((x for x in reversed(p) if x is not None), 0.0)
        p = [x if x is not None else last for x in p]
        e = [1.0 if bench.get(f"{gid[g]}:{k}", {}).get("cleared") else 0.0 for k in range(n)]
        tested = sum(1 for k in range(n) if f"{gid[g]}:{k}" in bench)
        denom = n * (n + 1) / 2
        reach_b = reach_n = 1.0
        sb = sn = 0.0
        for k in range(1, n + 1):
            sb += reach_b * p[k - 1] * k
            sn += reach_n * p[k - 1] * k
            reach_b *= p[k - 1]
            reach_n *= p[k - 1] + (1 - p[k - 1]) * e[k - 1]
        sb, sn = 100 * sb / denom, 100 * sn / denom
        base_total += sb
        new_total += sn
        rows.append((g, n, mean(v), sb, sn, tested, int(sum(e))))
    print(f"{'game':5s} {'L':>2s} {'mean depth':>10s} {'model only':>10s} {'+ explorer':>10s} {'levels tested':>13s} {'explorer clears':>15s}")
    for g, n, md, sb, sn, t, c in rows:
        print(f"{g:5s} {n:2d} {md:10.2f} {sb:10.1f} {sn:10.1f} {t:13d} {c:15d}")
    print(f"\npublic-25 score: model only {base_total / 25:.2f} (chain model of the 32 passes), "
          f"model + explorer {new_total / 25:.2f}  ({new_total / 25 - base_total / 25:+.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
