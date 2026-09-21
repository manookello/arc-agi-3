"""How often does the harness tell the model "the board changed" when only the HUD band changed?

Usage: `python tools/no_impact_rate.py RUN [RUN ...]`   (no GPU, reads archived events only)

`solver.py` computes `board_changed = previous_grid != _grid_from_state(new_state)` -- a FULL-grid
comparison. ARC games draw timers, move counters and progress bars in the outer band, and those tick
on actions that changed nothing else, so a true `board_changed` can mean "your action worked" when
it did not. This repo already treats that band as poisonous: `novelty-gate` hashes through
`_interior_state_key` with `_NOVELTY_BORDER = 3` for exactly this reason. The mask was never applied
to the signal the MODEL reads.

This measures the gap. For each action it compares the board against the previous one twice -- whole
grid, and with a `--border` cell frame masked -- and reports the share of flagged actions whose
interior did not move. That share is the false "your action worked" rate.

Split by outcome as well, because the interesting question is not the average but whether the games
we fail are the ones being misinformed. Measured 2026-09-21: 13.9% on `nvfp4_stock` and 15.8% on
`baseline3x_v23`, stable across two serving stacks -- but NOT concentrated in zero-scoring games at
the larger sample (15.0% vs 15.9%). See data/run_archive/README.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def interior_differs(a: list[list[int]], b: list[list[int]], border: int) -> bool:
    """Do the two boards differ anywhere outside a `border`-cell frame?"""
    for row in range(border, len(a) - border):
        left, right = a[row], b[row]
        if left[border:len(left) - border] != right[border:len(right) - border]:
            return True
    return False


def per_game(path: Path, border: int) -> tuple[int, int, int, int]:
    """(actions, flagged board_changed, interior actually moved, HUD-only) for one game-run."""
    previous = None
    actions = flagged = interior = hud_only = levels = 0
    for line in path.open(encoding="utf-8", errors="replace"):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") not in ("initial", "action"):
            continue
        board = event.get("board")
        if not isinstance(board, list):
            continue
        if event.get("type") == "action":
            actions += 1
            levels += bool(event.get("level_completed"))
            if previous is not None:
                moved = interior_differs(previous, board, border)
                if event.get("board_changed"):
                    flagged += 1
                    if previous != board and not moved:
                        hud_only += 1
                interior += moved
        previous = board
    return actions, flagged, interior, hud_only, levels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    # 3 matches novelty-gate's _NOVELTY_BORDER, which was itself chosen to clear the HUD band.
    parser.add_argument("--border", type=int, default=3)
    parser.add_argument("--per-game", action="store_true", help="one row per game-run")
    args = parser.parse_args()

    for run in args.runs:
        artifacts = run / "artifacts" if (run / "artifacts").is_dir() else run
        rows = []
        for path in sorted(artifacts.glob("*_events.jsonl")):
            game = path.name.split("-")[0]
            actions, flagged, interior, hud_only, levels = per_game(path, args.border)
            if actions:
                rows.append((game, actions, levels, flagged, interior, hud_only))
        if not rows:
            print(f"=== {run.name}: no events")
            continue

        print(f"=== {run.name}  (border {args.border})")
        if args.per_game:
            print("  %-6s %6s %5s | %8s %8s %8s  %s"
                  % ("game", "acts", "lvls", "flagged", "interior", "HUD-only", "false-signal"))
            for game, actions, levels, flagged, interior, hud_only in sorted(rows, key=lambda r: -r[5]):
                rate = 100 * hud_only / flagged if flagged else 0.0
                print("  %-6s %6d %5d | %8d %8d %8d  %11.1f%%%s"
                      % (game, actions, levels, flagged, interior, hud_only, rate,
                         "  <- scores 0" if levels == 0 else ""))

        total_actions = sum(r[1] for r in rows)
        total_flagged = sum(r[3] for r in rows)
        total_hud = sum(r[5] for r in rows)
        not_flagged = total_actions - total_flagged
        print("  game-runs %d | actions %d | flagged %d | HUD-only %d"
              % (len(rows), total_actions, total_flagged, total_hud))
        print("  FALSE-SIGNAL RATE  %.1f%%   (of actions the model was told changed the board)"
              % (100 * total_hud / total_flagged if total_flagged else 0.0))
        # Reconciles the two dead-action instruments: board_changed alone undercounts dead actions
        # by exactly the HUD-only cases.
        print("  dead by board_changed %.1f%%  ->  dead counting HUD-only as dead %.1f%%"
              % (100 * not_flagged / total_actions,
                 100 * (not_flagged + total_hud) / total_actions))

        for label, subset in (("zero-scoring", [r for r in rows if r[2] == 0]),
                              ("scoring", [r for r in rows if r[2] > 0])):
            flagged = sum(r[3] for r in subset)
            hud = sum(r[5] for r in subset)
            if subset:
                print("    %-13s game-runs %3d  false-signal %.1f%%"
                      % (label, len(subset), 100 * hud / flagged if flagged else 0.0))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
