"""Score a run by IDLE-TURN RATE — the share of model turns that emit no action at all.

Why this is a separate metric from `dead_action_rate.py`. A dead action reached the
environment and changed nothing; an idle turn never produced an action in the first place.
They are not the same waste and they are not fixed by the same thing. Measured on
`compaction_v23`, **583 of 1215 analysis turns (48.0%) advanced `action_num` by nothing** —
and `sk48` spent its entire 7,920 s and 133,900 tokens on 62 turns and called `action()`
exactly once, for a guaranteed score of 0.

Nothing in the harness requires a turn to act. `LOCAL_ANALYZER_TOOL_STEPS=0` is unlimited
tool steps, and `LOCAL_ANALYZER_YIELD_SECONDS=60` only ends the turn and starts another with
history intact. So a game can inspect the board forever.

    game    idle%   longest idle streak
    sk48    98.4    61
    tr87    79.6    26
    bp35    77.4    17
    cn04    73.2     9
    dc22    23.3     2   <- even the best-behaved game wastes a quarter of its turns

An `analysis` record in `artifacts/<game>_p0_events.jsonl` carries `action_num`; a turn whose
`action_num` did not advance since the previous record bought nothing.

Read the POOLED rate, for the same reason `dead_action_rate.py` does: per-game idle share is
noisy and, like dead-action rate, does not predict which game will score. It is a run-level
gate, not a game picker.

Caveat worth keeping: high idle share is not per se bad. The archive records that the two
most inspection-heavy games (tu93 66%, lp85 63%) both scored, so inspection can be a winning
trait. What is unambiguous is a long CONSECUTIVE streak — the streak column is the signal an
intervention should target, not the share.

Usage:
    python tools/idle_turn_rate.py RUN_DIR                 # score one run
    python tools/idle_turn_rate.py BASELINE_DIR NEW_DIR    # A/B against a baseline
    python tools/idle_turn_rate.py --per-game RUN_DIR      # add the per-game table

RUN_DIR is a Kaggle run output directory containing `artifacts/*_events.jsonl`.
Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

#: Reference point: the run this metric was first measured on.
BASELINE_IDLE_RATE = 48.0  # compaction_v23, 583/1215 turns
BASELINE_LABEL = "compaction_v23"


def _events(path: Path) -> list[dict]:
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(record.get("type") or "") == "analysis":
            out.append(record)
    return out


def score_game(path: Path) -> dict:
    """Idle turns for one game. A turn is idle when `action_num` did not advance."""
    records = _events(path)
    turns = idle = streak = longest = 0
    previous = None
    for record in records:
        turns += 1
        action_num = record.get("action_num")
        if previous is not None and action_num == previous:
            idle += 1
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
        previous = action_num
    return {
        "game": path.name[:4],
        "turns": turns,
        "idle": idle,
        "rate": 100.0 * idle / turns if turns else 0.0,
        "longest": longest,
    }


def score_run(run_dir: Path) -> dict:
    artifacts = run_dir / "artifacts"
    if not artifacts.is_dir():
        raise SystemExit(
            f"no artifacts/ under {run_dir}.\n"
            "This metric needs the per-game event logs, which a run with\n"
            "CORVID_MINIMAL_DIAGNOSTICS=1 does not write. Use an interactive run."
        )
    files = sorted(artifacts.glob("*_events.jsonl"))
    if not files:
        raise SystemExit(f"no *_events.jsonl under {artifacts}")
    games = [score_game(f) for f in files]
    turns = sum(g["turns"] for g in games)
    idle = sum(g["idle"] for g in games)
    return {
        "label": run_dir.name,
        "games": games,
        "turns": turns,
        "idle": idle,
        "rate": 100.0 * idle / turns if turns else 0.0,
        "longest": max((g["longest"] for g in games), default=0),
        "worst": max(games, key=lambda g: g["longest"]) if games else None,
    }


def report(run: dict, *, per_game: bool) -> None:
    print(f"=== {run['label']} ===")
    print(f"  analysis turns         {run['turns']}")
    print(f"  idle turns             {run['idle']}")
    print(f"  IDLE-TURN RATE         {run['rate']:.1f}%   <- the gate")
    print(f"  longest idle streak    {run['longest']}"
          + (f"  ({run['worst']['game']})" if run["worst"] else ""))
    shares = [g["rate"] for g in run["games"]]
    if shares:
        print(f"  per-game idle share    min {min(shares):.1f}%  "
              f"median {statistics.median(shares):.1f}%  max {max(shares):.1f}%")
    if per_game:
        print()
        print("  %-6s %7s %7s %8s %s" % ("game", "turns", "idle", "idle%", "longest streak"))
        for g in sorted(run["games"], key=lambda g: -g["longest"]):
            print("  %-6s %7d %7d %7.1f%% %d" % (g["game"], g["turns"], g["idle"],
                                                 g["rate"], g["longest"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--per-game", action="store_true", help="print the per-game table")
    args = parser.parse_args()

    if len(args.dirs) > 2:
        raise SystemExit("pass one run directory, or two for an A/B")

    runs = [score_run(d) for d in args.dirs]
    for run in runs:
        report(run, per_game=args.per_game)
        print()

    if len(runs) == 1:
        print(f"reference: {BASELINE_LABEL} measured {BASELINE_IDLE_RATE:.1f}%")
        return 0

    baseline, candidate = runs
    delta = candidate["rate"] - baseline["rate"]
    print("=== A/B ===")
    print(f"  baseline  {baseline['label']:<28} {baseline['rate']:.1f}%")
    print(f"  candidate {candidate['label']:<28} {candidate['rate']:.1f}%")
    print(f"  delta     {delta:+.1f} pp")
    print(f"  longest streak {baseline['longest']} -> {candidate['longest']}")
    print()
    # An arm aimed at idle turns has to move the pooled rate. The streak is reported
    # alongside because a gate that fires on consecutive idleness can cut the longest
    # streak sharply while barely moving the pooled share, and that is still a win.
    if delta < -1.0:
        print("  VERDICT: PASS — idle-turn rate improved.")
    elif delta > 1.0:
        print("  VERDICT: FAIL — idle-turn rate got worse. Do not submit.")
    else:
        print("  VERDICT: NULL — inside +-1pp. Check the longest streak before concluding.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
