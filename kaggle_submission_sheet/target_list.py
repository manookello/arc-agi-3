"""The ranked target list: which (game, level) wins take public-25 from 11.2 toward 20, and why each is lost.

    python kaggle_submission_sheet/target_list.py <level_atlas.json> [--border 2]

A target is a LOTTERY level (cleared in some runs, lost in others) or a game's first NEVER level (the
frontier). Expected gain = public value x (1 - clear rate). Each target carries its measured cause, from its
stalls: CLOCK (the level got <= 8 steps before time ran out), NOOP (a losing run repeated an action that
changed nothing outside the border band), GOAL (lost after >= 9 steps with no repeated no-op: the actions
changed the board but not toward the goal). Levels behind a lower lost level are still counted: the
quadratic scorer pays for them only once the level in front is won.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import noop_counterfactual as nc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("atlas", type=Path)
    ap.add_argument("--border", type=int, default=2)
    ap.add_argument("--json", type=Path, default=None, help="write the ranked targets (read by run_report.py)")
    args = ap.parse_args()
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    targets = []
    first_never = {}
    for a in atlas:
        if a["class"] == "NEVER" and a["game"] not in first_never:
            first_never[a["game"]] = a
    for a in atlas:
        if not (a["class"] == "LOTTERY" or first_never.get(a["game"]) is a):
            continue
        causes = Counter()
        stalled = dict(zip(a["runs_stalled"], a["steps_stalled"]))
        for run, steps in stalled.items():
            if steps <= 8:
                causes["CLOCK"] += 1
                continue
            log = nc.level_log(run, a["game"], a["level"], args.border)
            seen, rep = Counter(), 0
            for _, name, noop in log:
                if noop:
                    rep += bool(seen[name])
                    seen[name] += 1
            causes["NOOP" if rep >= 3 else "GOAL"] += 1
        rate = a["cleared"] / max(1, a["reached"])
        targets.append({"game": a["game"], "level": a["level"], "rate": rate, "value": a["value"],
                        "gain": a["value"] * (1 - rate), "causes": dict(causes), "kind": a["class"],
                        "base": a["base_actions"], "replay": a["replay_actions"]})
    targets.sort(key=lambda t: -t["gain"])
    print(f"{'rank':>4s}  {'game':5s} {'lvl':>3s}  {'kind':8s} {'won':>5s}  {'+public if always won':>21s}  causes of its stalls")
    total = 0.0
    for i, t in enumerate(targets, 1):
        total += t["gain"]
        print(f"{i:4d}  {t['game']:5s} {t['level']:3d}  {t['kind']:8s} {100 * t['rate']:4.0f}%  {t['gain']:9.2f} (cum {total:5.2f})  "
              f"{t['causes']}")
    by_cause = Counter()
    for t in targets:
        n = sum(t["causes"].values()) or 1
        for c, k in t["causes"].items():
            by_cause[c] += t["gain"] * k / n
    print(f"\ntargets {len(targets)}; expected public if every target were always won: +{total:.2f} over the atlas' "
          f"reliability baseline; gain by cause: " + ", ".join(f"{c} {v:.2f}" for c, v in by_cause.most_common()))
    if args.json:
        best = {}
        for a in atlas:
            if a["cleared"]:
                best[a["game"]] = max(best.get(a["game"], 0), a["level"])
        args.json.write_text(json.dumps({"targets": targets, "best_observed": best}, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
