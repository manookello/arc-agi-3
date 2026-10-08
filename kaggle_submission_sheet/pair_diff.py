"""Winners vs losers on one (game, level): what did the run that cleared it do that the others did not?

    python kaggle_submission_sheet/pair_diff.py <level_atlas.json> <game> <level> [--steps 10]

For every run that reached the level (atlas `runs_cleared` / `runs_stalled`), prints the first N analysis
steps on it: the actions executed in each step, the goal / action model the model carried into that step,
and for winners the actions of the step that cleared the level. Then the action-type mix per run on the
level, so "the winner pressed SPACE / clicked the switch and the losers never did" is visible at a glance.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "data" / "run_traces"
STEP_RX = re.compile(r"analysis_step=(\d+)")
GOAL_RX = re.compile(r"^- (Goal model|Action model|World model): (.*)$", re.M)


def level_trace(run: str, game: str, level: int) -> dict:
    """Steps on `level` (1-based) of one run: [(step, [actions], notes)], plus the clearing actions."""
    ev_path = next((RUNS / run / "artifacts").glob(f"{game}-*_p0_events.jsonl"))
    steps: dict[int, dict] = {}
    order: list[int] = []
    current = None
    cleared_by: list[str] = []
    for line in ev_path.open(encoding="utf-8"):
        e = json.loads(line)
        lvl = int(e.get("level") or 0)
        if e.get("type") == "analysis":
            m = STEP_RX.search(e.get("transcript", "")[:300])
            step = int(m.group(1)) if m else None
            if lvl == level and step is not None:
                text = e.get("transcript", "")
                cut = text.rfind("[USER PROMPT]")
                notes = dict((k, v.strip()[:220]) for k, v in GOAL_RX.findall(text[cut:] if cut >= 0 else text))
                if step not in steps:
                    steps[step] = {"actions": [], "notes": notes}
                    order.append(step)
                current = step if lvl == level else None
            else:
                current = None
        elif e.get("type") == "action":
            name = str(e.get("action_display") or e.get("action_name") or "?")
            if lvl == level and current is not None:
                steps[current]["actions"].append(name)
            if str(e.get("level_completed")) == "True" and lvl == level + 1 and current is not None:
                cleared_by = steps[current]["actions"][-6:]
            elif str(e.get("level_completed")) == "True" and lvl == level and current is not None:
                cleared_by = steps[current]["actions"][-6:]
    return {"order": order, "steps": steps, "cleared_by": cleared_by}


def compress(actions: list[str]) -> str:
    out, prev, n = [], None, 0
    for a in actions + [None]:
        if a == prev:
            n += 1
            continue
        if prev is not None:
            out.append(f"{prev}x{n}" if n > 1 else prev)
        prev, n = a, 1
    return " ".join(out)[:150]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("atlas", type=Path)
    ap.add_argument("game")
    ap.add_argument("level", type=int)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    row = next(a for a in atlas if a["game"] == args.game and a["level"] == args.level)
    print(f"== {args.game} level {args.level}: cleared {row['cleared']}/{row['reached']}  base {row['base_actions']} "
          f"replay {row['replay_actions']}")
    mixes = {}
    for outcome, runs in (("WIN", row["runs_cleared"]), ("LOSS", row["runs_stalled"])):
        for run in runs:
            t = level_trace(run, args.game, args.level)
            all_actions = [a for s in t["order"] for a in t["steps"][s]["actions"]]
            mixes[(outcome, run)] = Counter(re.sub(r"\(.*", "(click)", a) for a in all_actions)
            print(f"\n-- {outcome} {run}: {len(t['order'])} steps, {len(all_actions)} actions"
                  + (f"; cleared by: {compress(t['cleared_by'])}" if outcome == "WIN" else ""))
            for i, s in enumerate(t["order"][: args.steps]):
                st_ = t["steps"][s]
                goal = st_["notes"].get("Goal model", "")
                print(f"   step {i + 1:2d}: {compress(st_['actions']) or '(no action)'}")
                if goal and (i == 0 or goal != t["steps"][t["order"][i - 1]]["notes"].get("Goal model", "")):
                    print(f"            goal: {goal}")
    print("\naction-type mix on the level:")
    for (outcome, run), mix in mixes.items():
        print(f"   {outcome:4s} {run:22s} {dict(mix.most_common(8))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
