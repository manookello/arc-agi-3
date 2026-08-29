"""Do we lose levels because we run out of clock, or because we get stuck?

Run: `python tools/why_we_stop.py [RUN_DIR]`

Those two failures look identical in the score and need opposite fixes. The
discriminator is the level we were on when the run ended: `base_actions_per_level`
says how many actions a competent first-time human needed for it.

  * Spent FEWER actions than the human baseline and did not finish -> we never
    got the chance. The clock ended the level, not the puzzle.
  * Spent MORE than the baseline and did not finish -> we were stuck. More time
    would not obviously have helped.

Also prints the wall-clock cost of one action, because if that number is large
enough it explains everything downstream on its own.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main(argv):
    run_dir = Path(argv[1]) if len(argv) > 1 else REPO / "data" / "run_archive" / "noveltygate_v1"
    data = json.loads((run_dir / "benchmark.json").read_text(encoding="utf-8"))
    runs = data["game_runs"]

    print(f"=== {run_dir.name} ===\n")
    print(f"{'game':7}{'lvls':>6}{'acts':>7}{'secs/act':>10}{'on level':>10}"
          f"{'spent':>7}{'human':>7}{'ratio':>8}  verdict")
    print("-" * 86)

    cutoff = stuck = finished = 0
    tot_actions = tot_seconds = 0
    need_rows = []

    for r in sorted(runs, key=lambda x: -(x.get("final_score") or 0)):
        acts_per_level = r.get("actions_per_level") or []
        base = r.get("base_actions_per_level") or []
        done = int(r.get("levels_completed") or 0)
        total_acts = sum(acts_per_level)
        secs = float(r.get("final_wallclock_seconds") or 0.0)
        tot_actions += total_acts
        tot_seconds += secs
        n_levels = int(r.get("number_of_levels") or len(base))

        # The level we were on when time ran out is the one after the last completed.
        idx = done
        spent = acts_per_level[idx] if idx < len(acts_per_level) else 0
        human = base[idx] if idx < len(base) else 0
        if done >= n_levels:
            verdict, ratio = "WON", 0.0
            finished += 1
        elif human and spent > human:
            ratio = spent / human
            verdict = "stuck (over human pace)"
            stuck += 1
        else:
            ratio = (spent / human) if human else 0.0
            verdict = "cut off by the clock"
            cutoff += 1

        need = sum(base) if base else 0
        need_rows.append((r["game_id"].split("-")[0], total_acts, need, done, n_levels))
        print(f"{r['game_id'].split('-')[0]:7}{done:>3}/{n_levels:<2}{total_acts:>7}"
              f"{(secs / total_acts if total_acts else 0):>10.1f}"
              f"{idx + 1:>10}{spent:>7}{human:>7}{ratio:>8.2f}  {verdict}")

    print(f"\ncut off by the clock : {cutoff}/{len(runs)}")
    print(f"stuck above human    : {stuck}/{len(runs)}")
    print(f"won                  : {finished}/{len(runs)}")
    print(f"\nseconds per action   : {tot_seconds / max(1, tot_actions):.1f}")

    print(f"\n{'game':7}{'we did':>9}{'human needs':>13}{'shortfall':>11}   (actions for ALL levels)")
    print("-" * 54)
    short = 0
    for name, did, need, done, n in sorted(need_rows, key=lambda x: -(x[2] - x[1]))[:10]:
        short += 1
        print(f"{name:7}{did:>9}{need:>13}{need - did:>11}")
    tot_did = sum(r[1] for r in need_rows)
    tot_need = sum(r[2] for r in need_rows)
    print(f"\ntotal actions we spent      : {tot_did}")
    print(f"total a human needs for 183 : {tot_need}")
    print(f"we get {100 * tot_did / tot_need:.0f}% of the actions a human needs to finish everything")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
