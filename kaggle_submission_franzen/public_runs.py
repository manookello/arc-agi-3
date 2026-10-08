"""Score public competitors' Save & Run outputs with our yardsticks, grouped by run profile.

    python kaggle_submission_franzen/public_runs.py

Reads data/run_traces/public_*/ (benchmark.json, summary.txt, serve.log pulled with `kaggle kernels output
--file-pattern`) and our own Franzen-stack traces. A run's profile is (games played, passes, per-game minutes); only
runs with the same profile compare directly. For the full-25 crowded profile the reference is the 6-pass pool
(Franzen's 4 + our control 2: 104.3 levels, 46.71 per pass).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
TRACES = HERE.parent / "data" / "run_traces"
OURS = ["franzen_own_v3_4pass", "franzen_solvedmem_truth_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v1",
        "franzen_solvedmem_truth_sched_assay_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v2",
        "franzen_baseline_eval_v1", "franzen_solvedmem_eval_v1", "franzen_solvedmem_eval_v2",
        "franzen_solvedmem_truth_v1"]


def run_summary(run_dir: Path) -> dict | None:
    path = run_dir / "benchmark.json"
    if not path.is_file():
        return None
    b = json.loads(path.read_text(encoding="utf-8"))
    grs = b["game_runs"]
    by_pass, seen = defaultdict(list), defaultdict(int)
    for r in grs:
        g = r["game_id"][:4]
        by_pass[seen[g]].append(r)
        seen[g] += 1
    games = sorted(seen)
    minutes = None
    s = run_dir / "summary.txt"
    tokens_note = 0
    if s.is_file():
        t = s.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"duration:\s+(\d+)h (\d+)m", t)
        minutes = int(m.group(1)) * 60 + int(m.group(2)) if m else None
        tk = re.search(r"total tokens:\s+(\d+)", t)
        tokens_note = int(tk.group(1)) if tk else 0
    hist_tokens = sum(int(h.get("generated_tokens") or 0) for r in grs for h in r["history"])
    passes = [(sum(r["levels_completed"] for r in v), mean(r["final_score"] for r in v), len(v)) for _, v in
              sorted(by_pass.items())]
    full = [p for p in passes if p[2] == len(games)]
    serve = run_dir / "serve.log"
    return {"run": run_dir.name, "games": len(games), "game_ids": games, "passes": len(full) or len(passes),
            "minutes": minutes, "levels": [p[0] for p in full], "score": [round(p[1], 2) for p in full],
            "tokens_per_game_run": (tokens_note or hist_tokens) / max(1, len(grs)),
            "actions_per_game_run": sum(len(r["history"]) for r in grs) / max(1, len(grs)),
            "has_serve": serve.is_file()}


def main() -> int:
    rows = []
    for d in sorted(TRACES.glob("public_*")) + [TRACES / r for r in OURS]:
        s = run_summary(d)
        if s:
            rows.append(s)
    profiles = defaultdict(list)
    for s in rows:
        profiles[(s["games"], s["passes"] > 1 or s["games"] == 25)].append(s)
    print(f"{'run':46s} {'games':>5s} {'pass':>4s} {'min':>5s} {'tok/game-run':>12s} {'act/run':>7s}  levels / score per pass")
    for s in sorted(rows, key=lambda s: (-s["games"], -s["passes"], s["run"])):
        print(f"{s['run']:46s} {s['games']:5d} {s['passes']:4d} {s['minutes'] or 0:5d} "
              f"{s['tokens_per_game_run'] / 1e3:11.0f}k {s['actions_per_game_run']:7.0f}  "
              f"{s['levels']} / {s['score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
