"""Pooled crowded-regime evidence: Franzen's code vs schedidx, and the wall / luck census per (game, level).

    python kaggle_submission_franzen/walls.py

Pass = one play of all 25 public games in the crowded (rerun-like) regime. Franzen's scored code: his own 4-pass run,
four public 4-pass reproductions (anthonyxlyu, hknight888, lizw1233, sigeward) and our control. schedidx: our three
2-pass runs. Prints the comparison at pass and run level, then the ceilings (best-ever depth, never-cleared levels).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

TRACES = Path(__file__).resolve().parent.parent / "data" / "run_traces"
FRANZEN = ["franzen_own_v3_4pass", "public_anthonyxlyu", "public_hknight888", "public_lizw1233", "public_sigeward",
           "franzen_solvedmem_truth_rerun_v1"]
SCHED = ["franzen_solvedmem_truth_sched_rerun_v1", "franzen_solvedmem_truth_sched_assay_rerun_v1",
         "franzen_solvedmem_truth_sched_rerun_v2"]
OTHER = ["public_vladimiryakunin"]          # df-wm: Franzen + world-model tools


def load(run: str):
    grs = json.loads((TRACES / run / "benchmark.json").read_text(encoding="utf-8"))["game_runs"]
    by, seen = defaultdict(list), defaultdict(int)
    for r in grs:
        g = r["game_id"][:4]
        by[seen[g]].append(r)
        seen[g] += 1
    return [v for _, v in sorted(by.items()) if len(v) == 25]


def score(game_run) -> float:
    return game_run["final_score"]


def summarize(name, runs):
    passes, run_means = [], []
    for run in runs:
        ps = load(run)
        sc = [mean(score(r) for r in p) for p in ps]
        passes += [(sum(r["levels_completed"] for r in p), s) for p, s in zip(ps, sc)]
        run_means.append(mean(sc))
    lv, sc = [p[0] for p in passes], [p[1] for p in passes]
    print(f"{name:36s} passes {len(passes):2d} | levels {mean(lv):6.1f} (sd {stdev(lv):4.1f}) | score {mean(sc):6.2f} "
          f"(sd {stdev(sc):4.2f}) | run means sd {stdev(run_means) if len(run_means) > 1 else 0:4.2f}")
    return passes, run_means


def main() -> int:
    fp, fr = summarize("Franzen's scored code (6 runs)", FRANZEN)
    sp, sr = summarize("schedidx (3 runs)", SCHED)
    op, _ = summarize("df-wm (world model + BFS tools)", OTHER)
    fs, ss = [p[1] for p in fp], [p[1] for p in sp]
    fl, sl = [p[0] for p in fp], [p[0] for p in sp]
    se_p = (stdev(ss) ** 2 / len(ss) + stdev(fs) ** 2 / len(fs)) ** .5
    se_r = (stdev(sr) ** 2 / len(sr) + stdev(fr) ** 2 / len(fr)) ** .5
    d = mean(ss) - mean(fs)
    print(f"\nschedidx - Franzen: score {d:+.2f} | pass-level se {se_p:.2f} ({d / se_p:.1f} se) | run-level se {se_r:.2f} "
          f"({(mean(sr) - mean(fr)) / se_r:.1f} se) | levels {mean(sl) - mean(fl):+.1f}")
    print(f"df-wm - Franzen: score {mean(p[1] for p in op) - mean(fs):+.2f} over {len(op)} passes")

    # census over every crowded pass of this stack (all three families)
    depth = defaultdict(list)
    L = {}
    for run in FRANZEN + SCHED + OTHER:
        for p in load(run):
            for r in p:
                g = r["game_id"][:4]
                depth[g].append(r["levels_completed"])
                L[g] = r["number_of_levels"]
    n = len(next(iter(depth.values())))
    best = {g: max(v) for g, v in depth.items()}
    total = sum(L.values())
    cap = lambda g, k: 100.0 * k * (k + 1) / (L[g] * (L[g] + 1))  # noqa: E731
    print(f"\n{n} crowded passes per game. Levels in the public 25: {total}")
    print(f"mean per pass: {mean(sum(v[i] for v in depth.values()) for i in range(n)):.1f} levels")
    print(f"best-ever depth on every game: {sum(best.values())} levels, score {mean(cap(g, best[g]) for g in best):.1f}")
    print(f"never cleared in {n} passes: {total - sum(best.values())} levels")
    print(f"\n{'game':5s} {'L':>2s} {'best':>4s} {'mean':>5s} {'P(reach best)':>13s}  depth distribution")
    for g in sorted(best, key=lambda g: (best[g] - mean(depth[g])), reverse=True):
        v = depth[g]
        hist = " ".join(f"{k}:{v.count(k)}" for k in range(L[g] + 1) if v.count(k))
        print(f"{g:5s} {L[g]:2d} {best[g]:4d} {mean(v):5.2f} {v.count(best[g]) / len(v):13.0%}  {hist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
