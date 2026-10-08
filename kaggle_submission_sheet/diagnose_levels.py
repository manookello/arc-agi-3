"""Cleared levels vs the level each game dies on: how the turns and actions are spent.

    python kaggle_submission_sheet/diagnose_levels.py <run_dir> [<run_dir> ...]

From artifacts/*_events.jsonl. An analyze() call is one `analysis` event; it acted if the step it
belongs to executed an action before the next analysis event. Levels are split into CLEARED (a
level-up ended it) and FINAL (the level the game was on when the clock ran out).
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path

STEP_RX = re.compile(r"analysis_step=(\d+) \| action=(\d+) \| (\d\d):(\d\d):(\d\d)")


def segments(path: Path) -> list[dict]:
    """One record per (level) segment of a game: calls, acting calls, actions, dead actions, time."""
    events = [json.loads(line) for line in path.open(encoding="utf-8")]
    segs, cur = [], None
    last_board = None
    seen_boards = set()
    for e in events:
        level = int(e.get("level") or 0)
        if cur is None or level != cur["level"]:
            if cur is not None:
                cur["cleared"] = level > cur["level"]
                segs.append(cur)
            cur = {"level": level, "calls": 0, "acting": 0, "actions": 0, "dead": 0, "t0": None, "t1": None,
                   "yield": 0, "steps": set(), "cleared": False}
            seen_boards = set()
        if e.get("type") == "analysis":
            text = e.get("transcript", "")
            m = STEP_RX.search(text[:300])
            if m:
                t = int(m[3]) * 3600 + int(m[4]) * 60 + int(m[5])
                cur["t0"] = t if cur["t0"] is None else cur["t0"]
                cur["t1"] = t
                cur["steps"].add(int(m[1]))
            cur["calls"] += 1
            cur["acting"] += "Step executed." in text
            cur["yield"] += "Yielded control to solver" in text
        elif e.get("type") == "action":
            cur["actions"] += 1
            board = e.get("board_ascii") or ""
            key = hash(board)
            if key in seen_boards:
                cur["dead"] += 1
            seen_boards.add(key)
        elif e.get("type") == "initial":
            seen_boards.add(hash(e.get("board_ascii") or ""))
    if cur is not None:
        segs.append(cur)
    return segs


def summarize(label: str, segs: list[dict]) -> None:
    if not segs:
        print(f"  {label}: none")
        return
    calls = [s["calls"] for s in segs]
    steps = [len(s["steps"]) for s in segs]
    acts = [s["actions"] for s in segs]
    act_rate = sum(s["acting"] for s in segs) / max(1, sum(s["calls"] for s in segs))
    dead = sum(s["dead"] for s in segs) / max(1, sum(s["actions"] for s in segs))
    per_step = sum(s["actions"] for s in segs) / max(1, sum(len(s["steps"]) for s in segs))
    print(f"  {label:32s} n={len(segs):3d} | steps p50 {st.median(steps):4.0f} | analyze calls p50 {st.median(calls):4.0f} "
          f"| calls that acted {100 * act_rate:3.0f}% | actions p50 {st.median(acts):4.0f} (per step {per_step:4.1f}) "
          f"| revisited-board actions {100 * dead:3.0f}%")


def main() -> int:
    cleared, final, final_l1, final_deep = [], [], [], []
    by_index: dict[int, list[int]] = {}
    for run in sys.argv[1:]:
        for path in sorted((Path(run) / "artifacts").glob("*_events.jsonl")):
            segs = segments(path)
            for s in segs[:-1]:
                if s["cleared"]:
                    cleared.append(s)
                    by_index.setdefault(s["level"], []).append(len(s["steps"]))
            if segs:
                last = segs[-1]
                final.append(last)
                (final_l1 if last["level"] <= 1 else final_deep).append(last)
    print("== how turns and actions are spent")
    summarize("levels that were CLEARED", cleared)
    summarize("FINAL level (clock ran out on it)", final)
    summarize("  ...final = level 1 (never scored)", final_l1)
    summarize("  ...final = level 2+ (after progress)", final_deep)
    print("\n== analysis steps needed to clear a level, by level index (cleared levels only)")
    for level, v in sorted(by_index.items()):
        print(f"  level {level}: n={len(v):3d}  steps p25 {st.quantiles(v, n=4)[0] if len(v) > 1 else v[0]:.0f}  "
              f"median {st.median(v):.0f}  p75 {st.quantiles(v, n=4)[2] if len(v) > 1 else v[0]:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
