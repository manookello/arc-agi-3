"""Two runs compared at equal generated tokens per game, so a throughput loss cannot pass for a policy effect.

    python kaggle_submission_franzen/equal_tokens.py data/run_traces/<run_a> data/run_traces/<run_b>

For each game, the budget is the smallest token spend among all of its game-runs in both runs (every run is
observed up to it). Each game-run's levels cleared within that budget come from benchmark.json: per-action
generated tokens, cumulated, against `actions_per_level`. Levels are averaged over each run's passes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def curves(run: Path) -> dict[str, list[list[int]]]:
    """game -> per game-run, the cumulative generated tokens at which each completed level was cleared."""
    bench = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    out: dict[str, list[list[int]]] = {}
    for gr in bench["game_runs"]:
        tok = [int(h.get("generated_tokens") or 0) for h in gr["history"]]
        done = int(gr["levels_completed"])
        cleared, i, acc = [], 0, 0
        for n in list(gr["actions_per_level"])[:done]:
            acc += sum(tok[i:i + n])
            i += n
            cleared.append(acc)
        out.setdefault(gr["game_id"][:4], []).append(cleared + [sum(tok)])  # last entry: total spend
    return out


def main() -> int:
    a, b = (Path(p) for p in sys.argv[1:3])
    ca, cb = curves(a), curves(b)
    tot_a = tot_b = 0.0
    full_a = full_b = 0.0
    print(f"{'game':5s} {'budget':>8s} {a.name[:28]:>28s} {b.name[:28]:>28s}")
    for g in sorted(set(ca) & set(cb)):
        budget = min(r[-1] for r in ca[g] + cb[g])
        at = lambda runs: sum(sum(t <= budget for t in r[:-1]) for r in runs) / len(runs)
        la, lb = at(ca[g]), at(cb[g])
        tot_a, tot_b = tot_a + la, tot_b + lb
        full_a += sum(len(r) - 1 for r in ca[g]) / len(ca[g])
        full_b += sum(len(r) - 1 for r in cb[g]) / len(cb[g])
        print(f"{g:5s} {budget // 1000:>7d}k {la:28.1f} {lb:28.1f}")
    print(f"levels per pass at equal tokens: {tot_a:.1f} vs {tot_b:.1f} (difference {tot_a - tot_b:+.1f})")
    print(f"levels per pass, whole run:      {full_a:.1f} vs {full_b:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
