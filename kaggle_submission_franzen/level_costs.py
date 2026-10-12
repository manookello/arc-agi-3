"""Per-level token costs of every game-run in Franzen-stack traces, for scheduler replay.

    python kaggle_submission_franzen/level_costs.py                # summary of every run under data/run_traces
    python kaggle_submission_franzen/level_costs.py --out costs.json
    python kaggle_submission_franzen/level_costs.py --with-new --out costs_all.json   # for scheduler_replay --refit

Each game-run in `benchmark.json` lists its actions, the generated tokens of the model turn that issued each one,
and `actions_per_level`. A level's cost is the generated tokens of the actions spent on it. The level a run
stopped on is censored at what it spent there. Tokens after the last action never reach the history, so the
`solver_note` total is reported alongside as `note_tokens`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACES = HERE.parent / "data" / "run_traces"
# run -> (regime label, game-runs in flight, per-game minutes)
RUNS = {
    "franzen_baseline_eval_v1": ("eval", 25, 120),
    "franzen_solvedmem_eval_v1": ("eval", 25, 120),
    "franzen_solvedmem_eval_v2": ("eval", 25, 120),
    "franzen_solvedmem_compact_eval_v1": ("eval-compact", 25, 120),
    "franzen_solvedmem_truth_rerun_v1": ("rerun2", 50, 242),
    "franzen_own_v3_4pass": ("rerun4", 100, 483),
}
# Runs logged since the shipped index table was generated (2026-10-05). They are candidates for a refit
# (scheduler_replay.py --refit) and stay out of the table until moved into RUNS; the validator ties the table to RUNS.
# Left out: plan_rerun_v1 (brief changed tokens per turn), longhist_rerun_v1 (evicted prefixes; context changed),
# solvedmem_truth_v1 (a 25-minute submit-profile run).
NEW_RUNS = {
    "franzen_solvedmem_truth_sched_rerun_v1": ("rerun2", 50, 242),
    "franzen_solvedmem_truth_sched_rerun_v2": ("rerun2", 50, 242),
    "franzen_solvedmem_truth_sched_assay_rerun_v1": ("rerun2", 50, 242),
    "franzen_solvedmem_truth_notes_rerun4_v1": ("rerun4", 100, 484),
    "franzen_solvedmem_truth_sched_notes_rerun4_v1": ("rerun4", 100, 484),
}


def game_runs(run: str) -> list[dict]:
    bench = json.loads((TRACES / run / "benchmark.json").read_text(encoding="utf-8"))
    out = []
    for gr in bench["game_runs"]:
        hist = gr["history"]
        per_level = list(gr["actions_per_level"])
        done = int(gr["levels_completed"])
        tokens = [int(h.get("generated_tokens") or 0) for h in hist]
        costs, i = [], 0
        for lvl in range(min(done + 1, len(per_level))):
            n = per_level[lvl]
            costs.append(sum(tokens[i:i + n]))
            i += n
        note = re.search(r"tokens=(\d+)", gr.get("solver_note") or "")
        out.append({
            "game": gr["game_id"][:4], "levels": int(gr["number_of_levels"]), "done": done,
            "costs": costs[:done], "censored": costs[done] if done < len(costs) else None,
            "history_tokens": sum(tokens), "note_tokens": int(note.group(1)) if note else None,
            "wall": [float(h.get("wallclock_seconds") or 0.0) for h in hist],
            "score": float(gr["final_score"]),
        })
    return out


def collect(runs: dict | None = None) -> dict:
    """Every run in `runs` (default RUNS) whose benchmark.json is present, as `--out` writes it (with per-action wall
    clocks)."""
    data = {}
    for run, (regime, in_flight, minutes) in (RUNS if runs is None else runs).items():
        if (TRACES / run / "benchmark.json").is_file():
            data[run] = {"regime": regime, "in_flight": in_flight, "minutes": minutes, "game_runs": game_runs(run)}
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--with-new", action="store_true", help="add NEW_RUNS (for scheduler_replay.py --refit)")
    args = parser.parse_args()
    data = collect({**RUNS, **NEW_RUNS} if args.with_new else None)
    for run, entry in data.items():
        regime, grs = entry["regime"], entry["game_runs"]
        hist = sum(g["history_tokens"] for g in grs)
        note = sum(g["note_tokens"] or 0 for g in grs)
        print(f"{run:36s} {regime:12s} game-runs {len(grs):3d}  levels {sum(g['done'] for g in grs):4d}  "
              f"history tokens {hist / 1e6:5.2f}M of note {note / 1e6:5.2f}M ({hist / max(note, 1):.0%})")
    if args.out:
        for run in data.values():
            for g in run["game_runs"]:
                g.pop("wall")
        args.out.write_text(json.dumps(data), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
