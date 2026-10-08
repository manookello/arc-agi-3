"""Offline counterfactual for a no-op feedback lever (F26), on the lottery levels.

    python kaggle_submission_sheet/noop_counterfactual.py <level_atlas.json> [--border 2]

A no-op here is HUD-aware: nothing changed OUTSIDE the outer --border rows/cols (every public game keeps its
action-budget bar on an edge, so an action whose only effect is a bar tick is still a no-op for gameplay).
For every run on every lottery level: no-ops, repeated no-ops, the step where the first REPEATED no-op
happened (the first moment a no-op line would have had something to say), and the share of that level's
steps and actions that came after it. Winners vs losers pooled, to check the line would rarely fire on
runs that were going to win anyway.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "data" / "run_traces"
STEP_RX = re.compile(r"analysis_step=(\d+)")


def inner(board: str | None, border: int) -> str | None:
    if board is None:
        return None
    rows = board.split("\n")
    return "\n".join(r[border:len(r) - border] for r in rows[border:len(rows) - border])


def level_log(run: str, game: str, level: int, border: int):
    """[(step, action, noop)] for actions played on `level`."""
    path = next((RUNS / run / "artifacts").glob(f"{game}-*_p0_events.jsonl"))
    out, prev, step = [], None, None
    for line in path.open(encoding="utf-8"):
        e = json.loads(line)
        if e.get("type") == "analysis":
            m = STEP_RX.search(e.get("transcript", "")[:300])
            step = int(m.group(1)) if m else step
        board = inner(e.get("board_ascii"), border)
        if e.get("type") == "action":
            completed = str(e.get("level_completed")) == "True"
            lvl = int(e.get("level") or 0)
            playing = lvl - 1 if completed else lvl
            if playing == level:
                out.append((step, str(e.get("action_display") or "?"), board == prev and not completed))
        if board is not None and e.get("type") in ("action", "initial"):
            prev = board
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("atlas", type=Path)
    ap.add_argument("--border", type=int, default=2)
    args = ap.parse_args()
    atlas = json.loads(args.atlas.read_text(encoding="utf-8"))
    pooled = {"WIN": Counter(), "LOSS": Counter()}
    for a in atlas:
        if a["class"] != "LOTTERY":
            continue
        for outcome, runs in (("WIN", a["runs_cleared"]), ("LOSS", a["runs_stalled"])):
            for run in runs:
                log = level_log(run, a["game"], a["level"], args.border)
                if not log:
                    continue
                seen, first_rep = Counter(), None
                reps = 0
                for i, (step, name, noop) in enumerate(log):
                    if noop:
                        if seen[name] and first_rep is None:
                            first_rep = i
                        reps += bool(seen[name])
                        seen[name] += 1
                c = pooled[outcome]
                c.update(runs=1, actions=len(log), noop=sum(x for _, _, x in log), rep=reps,
                         fired=first_rep is not None)
                if first_rep is not None:
                    steps = [s for s, _, _ in log]
                    after_steps = len(set(steps[first_rep:]))
                    c.update(after_actions=len(log) - first_rep, after_steps=after_steps,
                             total_steps=len(set(steps)))
    for outcome, c in pooled.items():
        print(f"{outcome:4s} runs {c['runs']:3d}: actions {c['actions']:5d} | HUD-aware no-op {100 * c['noop'] / c['actions']:4.1f}% "
              f"| repeated no-op {100 * c['rep'] / c['actions']:4.1f}% | a no-op line would have fired in {c['fired']:2d}/{c['runs']} runs"
              + (f" | after it fired: {100 * c['after_steps'] / max(1, c['total_steps']):3.0f}% of those levels' steps, "
                 f"{100 * c['after_actions'] / max(1, c['actions']):3.0f}% of actions" if c['fired'] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
