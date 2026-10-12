"""What are a game's next tokens worth? Two free checks on logged rerun-profile runs, for in-run levers.

    python kaggle_submission_franzen/forward_yield.py [run ...]      # default: every rerun-profile run in RUNS

1. Signal. Each game-run's token timeline is walked in 2K steps. At each point: s = tokens on the current level,
   k = tokens since the last executed action (the current thinking stretch), and the score points the game banked
   in the next H tokens. Points whose window runs past the game's logged tokens are dropped, unless it had won.
   A gate signal is only worth building if it separates forward points at equal s, which schedidx already ranks by.
2. Margin. Score banked in the last 5% / 10% of each unfinished game-run's tokens: about what a few percent more
   tokens per game (throughput) would buy.

Read 2026-10-12: neither 'long stretch' nor 'more tokens' is a lever (run archive README).
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

TRACES = Path(__file__).resolve().parent.parent / "data" / "run_traces"
RUNS = ["franzen_own_v3_4pass", "franzen_solvedmem_truth_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v1",
        "franzen_solvedmem_truth_sched_rerun_v2", "franzen_solvedmem_truth_sched_assay_rerun_v1",
        "franzen_solvedmem_truth_notes_rerun4_v1", "franzen_solvedmem_truth_sched_notes_rerun4_v1",
        "franzen_sched_notes_rawhist_richmem_rerun4_v1", "franzen_sched_notes_seed_rerun4_v1"]
STEP = 2000
HORIZONS = (20e3, 40e3, 80e3)
S_EDGES = (0, 10e3, 30e3, 60e3, 120e3, float("inf"))
K_EDGES = (0, 4e3, 12e3, 24e3, float("inf"))


def bucket(v: float, edges: tuple) -> int:
    return next(i for i in range(len(edges) - 1) if edges[i] <= v < edges[i + 1])


def timeline(gr: dict) -> tuple[int, list[tuple[int, int]], list[int], int, bool]:
    """Levels, thinking stretches as (start, end) token marks, level-clear token marks, total tokens, won."""
    L, done = int(gr["number_of_levels"]), int(gr["levels_completed"])
    ends, acc = set(), 0
    for n in list(gr["actions_per_level"])[:done]:
        acc += n
        ends.add(acc)
    cum, stretches, ups = 0, [], []
    for i, h in enumerate(gr["history"], 1):
        t = int(h.get("generated_tokens") or 0)
        if t:
            stretches.append((cum, cum + t))
            cum += t
        if i in ends:
            ups.append(cum)
    note = re.search(r"tokens=(\d+)", gr.get("solver_note") or "")
    total = max(cum, int(note.group(1)) if note else cum)
    if total > cum:
        stretches.append((cum, total))          # tokens after the last action: the unfinished stretch
    return L, stretches, ups, total, done >= L


def weights(L: int) -> list[float]:
    return [100.0 * 2 * j / (L * (L + 1)) for j in range(1, L + 1)]


def signal(game_runs: list[dict], H: float) -> None:
    acc: dict = defaultdict(lambda: [0.0, 0])
    for gr in game_runs:
        L, stretches, ups, total, won = timeline(gr)
        w, si = weights(L), 0
        for x in range(0, total, STEP):
            if x + H > total and not won:
                break
            cleared = [u for u in ups if u <= x]
            if len(cleared) >= L:
                break
            while si + 1 < len(stretches) and stretches[si][1] <= x:
                si += 1
            k = x - stretches[si][0] if stretches and stretches[si][0] <= x < stretches[si][1] else 0
            s = x - (cleared[-1] if cleared else 0)
            cell = acc[bucket(s, S_EDGES), bucket(k, K_EDGES)]
            cell[0] += sum(w[j] for j, u in enumerate(ups) if x < u <= x + H)
            cell[1] += 1
    print(f"\nforward score points in the next {H / 1e3:.0f}K tokens (points sampled), rows: tokens on the level, "
          f"columns: tokens into the current stretch")
    label = lambda lo, hi: f"{lo / 1e3:.0f}-{'' if hi == float('inf') else f'{hi / 1e3:.0f}'}K"
    print(" " * 12 + "".join(f"k {label(K_EDGES[i], K_EDGES[i + 1])}".ljust(18) for i in range(len(K_EDGES) - 1)))
    for sb in range(len(S_EDGES) - 1):
        row = f"  s {label(S_EDGES[sb], S_EDGES[sb + 1])}".ljust(12)
        for kb in range(len(K_EDGES) - 1):
            p, n = acc[sb, kb]
            row += (f"{p / n:6.2f} ({n:6d})" if n else "     -").ljust(18)
        print(row)


def margin(run: str, game_runs: list[dict]) -> None:
    passes = len(game_runs) / 25
    out = []
    for frac in (0.05, 0.10):
        levels = points = 0.0
        for gr in game_runs:
            L, _, ups, total, won = timeline(gr)
            if won:
                continue
            for j, u in enumerate(ups):
                if u > (1 - frac) * total:
                    levels += 1
                    points += weights(L)[j]
        out.append(f"last {frac:.0%}: {levels / passes:.1f} levels/pass, {points / len(game_runs):.2f} score")
    print(f"  {run:48s} " + "; ".join(out))


def main() -> int:
    runs = sys.argv[1:] or RUNS
    data = {r: json.loads((TRACES / r / "benchmark.json").read_text(encoding="utf-8"))["game_runs"] for r in runs}
    pooled = [gr for grs in data.values() for gr in grs]
    print(f"{len(pooled)} game-runs from {len(runs)} runs")
    for H in HORIZONS:
        signal(pooled, H)
    print("\nscore banked in the last share of each unfinished game-run's tokens:")
    for run, grs in data.items():
        margin(run, grs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
