"""Why are the stuck games stuck? Profile what the agent actually did in them.

Run: `python tools/stuck_profile.py [RUN_DIR]`

`why_we_stop.py` separates "ran out of clock" from "stuck". This looks inside the
stuck ones. A game that plays past the human pace for level 1 and still does not
finish is failing in one of a few distinguishable ways, and the fix differs:

  * NARROW ACTION SET   -- never tries actions the game needs. If a game wants
                           ACTION6 clicks and the agent only presses ACTION1-5,
                           no amount of extra budget helps.
  * BLIND CLICKING      -- uses ACTION6 but sprays coordinates, so it never
                           learns what a click does.
  * NO EFFECT           -- most actions leave the board unchanged: it has not
                           found the control scheme at all.
  * EXPLORES, NO FINISH -- changes the board constantly and reaches new states,
                           but never satisfies the win condition. That is a goal
                           inference failure, not a mechanics one.

`history` in benchmark.json carries every action with its data, so this needs no
extra artifacts and no GPU.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def profile(run_dir: Path) -> None:
    runs = json.loads((run_dir / "benchmark.json").read_text(encoding="utf-8"))["game_runs"]
    print(f"=== {run_dir.name} ===\n")
    print(f"{'game':7}{'sc':>6}{'lv':>4}{'acts':>6}{'kinds':>7}{'A6%':>6}"
          f"{'A6 spots':>10}{'changed%':>10}{'novel%':>8}  dominant")
    print("-" * 84)

    rows = []
    for r in sorted(runs, key=lambda x: (x.get("final_score") or 0.0)):
        hist = r.get("history") or []
        if not hist:
            continue
        names, spots, changed = [], set(), 0
        for h in hist:
            a = h.get("action") or {}
            nm = a.get("id") or a.get("name") or "?"
            names.append(nm)
            if nm == "ACTION6":
                d = a.get("data") or {}
                spots.add((d.get("x"), d.get("y")))
            if h.get("board_changed"):
                changed += 1
        n = len(names)
        counts = Counter(names)
        a6 = 100 * counts.get("ACTION6", 0) / n
        dom, dom_n = counts.most_common(1)[0]
        rows.append({
            "game": r["game_id"].split("-")[0],
            "score": r.get("final_score") or 0.0,
            "lv": r.get("levels_completed", 0),
            "acts": n,
            "kinds": len(counts),
            "a6": a6,
            "spots": len(spots),
            "changed": 100 * changed / n,
            "dom": f"{dom} {100 * dom_n / n:.0f}%",
        })

    for x in rows:
        print(f"{x['game']:7}{x['score']:>6.2f}{x['lv']:>4}{x['acts']:>6}{x['kinds']:>7}"
              f"{x['a6']:>6.0f}{x['spots']:>10}{x['changed']:>10.0f}{'':>8}  {x['dom']}")

    zero = [x for x in rows if x["score"] == 0]
    scoring = [x for x in rows if x["score"] > 0]
    if zero and scoring:
        print("\n--- zero-scoring vs scoring games, averaged ---")
        for label, group in (("scored 0", zero), ("scored > 0", scoring)):
            print(f"  {label:11} n={len(group):2}  "
                  f"actions {sum(x['acts'] for x in group) / len(group):6.0f}  "
                  f"action kinds {sum(x['kinds'] for x in group) / len(group):4.1f}  "
                  f"ACTION6 {sum(x['a6'] for x in group) / len(group):4.0f}%  "
                  f"distinct spots {sum(x['spots'] for x in group) / len(group):5.0f}  "
                  f"board changed {sum(x['changed'] for x in group) / len(group):4.0f}%")


def main(argv: list[str]) -> int:
    target = Path(argv[1]) if len(argv) > 1 else REPO / "data" / "run_archive" / "mtpspec_v1"
    profile(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
