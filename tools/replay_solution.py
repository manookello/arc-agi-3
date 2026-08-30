"""How is a game actually solved? Read a ground-truth replay and report the shape.

Run: `python tools/replay_solution.py REPLAY.json`

We have tuned the harness for days without knowing what these games require. A
replay from `jihangli1121/arc-agi-3-replays-v1` is a full successful playthrough:
every frame, every action, every level transition. It answers the questions the
run logs cannot:

  * how many actions does a real solution take, per level?
  * which actions does it use, and in what proportion?
  * for click games, how many distinct spots, and are they on object centres?
  * what does the board look like at the moment a level completes?

This is ANALYSIS ONLY. These are the public 25, which the scored rerun does not
play, so nothing derived from a specific game may be shipped into the solver --
it would be answers to the wrong exam. What transfers is the shape of a
solution, and what that says about the capability the harness is missing.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def records(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = Path(argv[1])
    recs = records(path)
    if not recs:
        print("no records")
        return 1

    print(f"=== {path.name} ===")
    print(f"records: {len(recs)}")
    d0 = recs[0].get("data", {})
    print(f"data keys: {sorted(d0.keys())}")
    print()

    # Track level transitions and the action that caused each.
    actions, levels, per_level = [], [], Counter()
    spots = Counter()
    transitions = []
    prev_level = None
    for i, r in enumerate(recs):
        d = r.get("data", {})
        lvl = d.get("levels_completed")
        if lvl is None:
            lvl = d.get("score", d.get("level"))
        act = d.get("action_input") or {}
        name = act.get("id") if isinstance(act, dict) else None
        if name is None:
            name = d.get("action") or d.get("last_action")
        if isinstance(name, dict):
            name = name.get("id")
        actions.append(str(name))
        levels.append(lvl)
        if lvl is not None:
            per_level[lvl] += 1
        data = act.get("data") if isinstance(act, dict) else None
        if isinstance(data, dict) and ("x" in data or "y" in data):
            spots[(data.get("x"), data.get("y"))] += 1
        if prev_level is not None and lvl != prev_level:
            transitions.append((i, prev_level, lvl, str(name)))
        prev_level = lvl

    counts = Counter(actions)
    print("action mix:")
    for name, n in counts.most_common():
        print(f"   {name:22} {n:5}  {100*n/len(actions):5.1f}%")
    if spots:
        print(f"\ndistinct click spots: {len(spots)}   "
              f"most reused: {spots.most_common(3)}")

    print(f"\nlevel/score values seen: {sorted(set(x for x in levels if x is not None))[:15]}")
    print(f"actions per level value: {dict(sorted(per_level.items())[:12])}")
    if transitions:
        print(f"\nlevel transitions ({len(transitions)}):")
        for i, a, b, name in transitions[:12]:
            print(f"   action {i:4}: {a} -> {b}   via {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
