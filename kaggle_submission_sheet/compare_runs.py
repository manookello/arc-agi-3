"""The four headline metrics for sheetu12b runs, side by side.

    python kaggle_submission_sheet/compare_runs.py <run_dir> [<run_dir> ...]

public-25 score (score.json, the bundled scorer), levels cleared, complete games (every level of the
game cleared) and zero-score games -- plus the per-game rows, so a total can be traced to its games.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(run: Path) -> dict:
    bench = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    score = json.loads((run / "score.json").read_text(encoding="utf-8"))
    games = {}
    for r in bench["game_runs"]:
        gid = r["game_id"]
        levels = int(r.get("levels_completed") or 0)
        total = int(r.get("number_of_levels") or 0)
        games[gid] = {"levels": levels, "total": total, "state": r.get("state"),
                      "complete": r.get("state") == "won" or (total > 0 and levels >= total),
                      "score": float(score["games"].get(gid, {}).get("score", 0.0)),
                      "actions": len(r.get("history") or [])}
    return {"name": run.name, "overall": float(score.get("score", 0.0)), "games": games}


def main() -> int:
    runs = [load(Path(p)) for p in sys.argv[1:]]
    w = max(len(r["name"]) for r in runs)
    print(f"{'run':{w}}  public25  levels  complete  zero-score  actions")
    for r in runs:
        g = r["games"].values()
        print(f"{r['name']:{w}}  {r['overall']:8.2f}  {sum(x['levels'] for x in g):6d}  "
              f"{sum(x['complete'] for x in g):8d}  {sum(x['score'] == 0 for x in g):10d}  "
              f"{sum(x['actions'] for x in g):7d}")
    print()
    ids = sorted(runs[0]["games"])
    print(f"{'game':15s}  " + "  ".join(f"{r['name'][:18]:>18s}" for r in runs))
    for gid in ids:
        cells = []
        for r in runs:
            x = r["games"].get(gid)
            cells.append(f"{x['levels']}/{x['total']} {x['score']:6.2f}" if x else "-")
        print(f"{gid:15s}  " + "  ".join(f"{c:>18s}" for c in cells))
    zero = {r["name"]: sorted(gid for gid, x in r["games"].items() if x["score"] == 0) for r in runs}
    print()
    for name, z in zero.items():
        print(f"zero-score in {name}: {', '.join(z) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
