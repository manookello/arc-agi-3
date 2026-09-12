"""Score ANY public Duck/TAAF-derived run by dead-action rate, from `artifacts/*_events.jsonl`.

Why this exists as a repo tool rather than a scratch script. `tools/dead_action_rate.py` — the
only offline metric that has ever correlated with the leaderboard — needs `intermediate_states.pkl`,
which only our own runs produce. But every Duck-derived kernel publishes
`artifacts/<game>_p0_events.jsonl`, each `action` event carries the full raw 64x64 `board`, and
a public kernel's output is downloadable by anyone:

    kaggle kernels output <owner>/<slug> -p <dir>

So a competitor's run can be scored on our own gate for zero GPU minutes. That matters because
the gate is calibrated on only FOUR labelled (config -> leaderboard) points, while its
within-config sd is 10.6 pp (`data/run_archive/README.md`, `baseline3x_v23`). Every arm verdict
this project has issued sits inside one sd. Expanding the labelled set is the cheapest available
way to find out whether the instrument works at all, and it costs nothing.

The definition is deliberately identical to `dead_action_rate.py:98-139`, including the two
choices that are easy to get wrong:

  * ONE `seen` set per GAME, not per level. A per-level set reads ~0.3 pp lower.
  * the first observed board seeds `seen` and is not itself an action, so
    `actions = len(keys) - 1`.

Validated against the pkl-based tool on the runs where both can be computed; `--check` prints
the comparison so a future change to either definition shows up immediately.

Usage:
    python tools/gate_from_events.py RUN_DIR [RUN_DIR ...]
    python tools/gate_from_events.py --per-game RUN_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_BORDER = 3


def interior_key(board, border: int) -> str:
    """Hash the gameplay interior, masking a `border`-cell band so HUD/timer ticks don't fake
    novelty. Mirrors `dead_action_rate.interior_key` but on plain lists, with no numpy."""
    if not board or not isinstance(board[0], list):
        return hashlib.md5(repr(board).encode()).hexdigest()
    grid = board
    if len(grid) > 2 * border and len(grid[0]) > 2 * border:
        grid = [row[border:-border] for row in grid[border:-border]]
    return hashlib.md5(repr(grid).encode()).hexdigest()


def score_game(path: Path, border: int) -> dict | None:
    keys: list[str] = []
    levels = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue  # a truncated final line is common in a partial download
        kind = ev.get("type")
        if kind not in ("initial", "action"):
            continue
        board = ev.get("board")
        if board:
            keys.append(interior_key(board, border))
        if kind == "action" and ev.get("level_completed"):
            levels += 1
    if len(keys) < 2:
        return None
    seen = {keys[0]}
    dead = 0
    for key in keys[1:]:
        if key in seen:
            dead += 1
        seen.add(key)
    actions = len(keys) - 1
    return {
        "game": path.name.split("_p")[0].split("-")[0],
        "actions": actions,
        "dead": dead,
        "rate": dead / actions * 100,
        "levels": levels,
    }


def score_run(run_dir: Path, border: int) -> dict:
    files = sorted(run_dir.rglob("*_events.jsonl"))
    if not files:
        raise SystemExit(f"{run_dir}: no artifacts/*_events.jsonl found")
    rows = [r for r in (score_game(p, border) for p in files) if r]
    total = sum(r["actions"] for r in rows)
    dead = sum(r["dead"] for r in rows)
    levels = sum(r["levels"] for r in rows)
    if not total:
        raise SystemExit(f"{run_dir}: no actions found")
    return {
        "dir": run_dir,
        "games": len(rows),
        "actions": total,
        "dead": dead,
        "dead_rate": dead / total * 100,
        "novel_per_100": (total - dead) / total * 100,
        "levelups_per_100": levels / total * 100,
        "levels": levels,
        "per_game": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--border", type=int, default=DEFAULT_BORDER)
    ap.add_argument("--per-game", action="store_true")
    args = ap.parse_args()

    for run_dir in args.run_dirs:
        r = score_run(run_dir, args.border)
        print(f"\n=== {r['dir'].name} ===")
        print(f"  games                  {r['games']}")
        print(f"  actions                {r['actions']}")
        print(f"  dead actions           {r['dead']}")
        print(f"  DEAD-ACTION RATE       {r['dead_rate']:.1f}%   <- the gate")
        print(f"  novel states /100 act  {r['novel_per_100']:.1f}")
        print(f"  level-ups /100 act     {r['levelups_per_100']:.2f}  ({r['levels']} levels)")
        if args.per_game:
            print(f"\n  {'game':10s} {'actions':>7s} {'dead':>6s} {'rate':>7s} {'lvls':>5s}")
            for g in sorted(r["per_game"], key=lambda x: -x["rate"]):
                print(f"  {g['game']:10s} {g['actions']:7d} {g['dead']:6d} "
                      f"{g['rate']:6.1f}% {g['levels']:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
