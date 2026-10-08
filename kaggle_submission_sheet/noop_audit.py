"""Do losing runs repeat actions that change nothing? Winners vs losers on every lottery level.

    python kaggle_submission_sheet/noop_audit.py <level_atlas.json> [--min-stall 13]

For each (game, level) that some runs cleared and others lost after >= --min-stall steps, and for every run
that reached it: actions on the level, NO-OP actions (the board after the action equals the board before it,
straight from the events' recorded boards), and REPEATED no-ops (the same action string was already a no-op
earlier on this level -- blind repetition). Pooled winners vs losers at the end.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "data" / "run_traces"


def level_actions(run: str, game: str, level: int) -> list[tuple[str, bool]]:
    """[(action, was_noop)] for every action executed while playing `level` (1-based)."""
    path = next((RUNS / run / "artifacts").glob(f"{game}-*_p0_events.jsonl"))
    out, prev_board = [], None
    for line in path.open(encoding="utf-8"):
        e = json.loads(line)
        board = e.get("board_ascii")
        if e.get("type") == "action":
            lvl = int(e.get("level") or 0)
            completed = str(e.get("level_completed")) == "True"
            playing = lvl - 1 if completed else lvl          # the level this action was played on
            if playing == level:
                out.append((str(e.get("action_display") or "?"), board == prev_board and not completed))
        if board is not None and e.get("type") in ("action", "initial"):
            prev_board = board
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("atlas", type=Path)
    ap.add_argument("--min-stall", type=int, default=13)
    args = ap.parse_args()
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    pooled = {"WIN": Counter(), "LOSS": Counter()}
    print(f"{'game':5s} {'lvl':>3s} {'run':22s} {'out':4s} {'acts':>5s} {'noop':>5s} {'rep-noop':>8s}  most repeated no-op")
    for a in atlas:
        if not (a["cleared"] and any(s >= args.min_stall for s in a["steps_stalled"])):
            continue
        for outcome, runs in (("WIN", a["runs_cleared"]), ("LOSS", a["runs_stalled"])):
            for run in runs:
                acts = level_actions(run, a["game"], a["level"])
                seen_noop, rep = Counter(), 0
                for name, noop in acts:
                    if noop:
                        if seen_noop[name]:
                            rep += 1
                        seen_noop[name] += 1
                n, z = len(acts), sum(1 for _, x in acts if x)
                pooled[outcome].update(actions=n, noop=z, rep=rep, runs=1)
                top = seen_noop.most_common(1)
                print(f"{a['game']:5s} {a['level']:3d} {run:22s} {outcome:4s} {n:5d} {z:5d} {rep:8d}  "
                      f"{(top[0][0] + ' x' + str(top[0][1])) if top else ''}")
    print()
    for outcome, c in pooled.items():
        print(f"{outcome:4s} runs {c['runs']:3d}: actions {c['actions']:5d}, no-op {100 * c['noop'] / max(1, c['actions']):4.1f}%, "
              f"repeated no-op {100 * c['rep'] / max(1, c['actions']):4.1f}% of actions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
