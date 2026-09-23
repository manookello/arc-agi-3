"""Observation rendering: an exact 64x64 text grid, plus an optional board image.

The board itself is rendered by the existing `format_grid_ascii` so this arm and
the older `--solver claude` path agree character-for-character on what a cell
looks like. What is added here is addressing: row labels and a column ruler, so
the model can name a cell without counting sixty-three characters across.

This module used to be text-only, on the AVO configuration ("no images and no
image tokens"). It now also offers `Observation.board_image()`, because prefill
turned out to be 84.1% of the run's token work and an image is cached at 93.1%
against the text prefix cache's 33.7% -- see `vision.py` for the measurement. The
text grid stays: it is the exact view, and the image is the cheap one.
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..grid_utils import ARC_COLOR_CHARS, ARC_COLOR_LEGEND, format_grid_ascii
from .vision import render_png_data_url

# Width of the "y00 " gutter, so the column ruler lines up with the board.
_GUTTER = 4


@dataclass
class Observation:
    """One environment state, as the agent sees it.

    `grid` is the raw board and is what gets recorded as evidence; `state`,
    `levels_completed` and `win_levels` are progress, which the direct-interaction
    setup does expose. Nothing here describes what the actions do or what the
    goal is -- that is the thing the agent has to infer.
    """

    grid: list[list[int]]
    state: str
    levels_completed: int
    win_levels: int
    valid_actions: list[str]
    action_count: int = 0
    full_reset: bool = False
    board_changed: bool = False
    level_completed: bool = False

    def board_text(self) -> str:
        return render_board(self.grid)

    def board_image(self) -> Optional[str]:
        """The same board as a PNG data URL, or None if images are unavailable.

        Both views are sent: the image is the cheap one to prefill (see
        `vision.py`), and the text grid is the one that is exact. Qwen3.8's vision
        encoder merges roughly 4x4 cells into one token, so the image carries
        layout and the text carries the cells.
        """
        return render_png_data_url(self.grid)

    def status_text(self) -> str:
        return (
            f"state={self.state} "
            f"levels_completed={self.levels_completed}/{self.win_levels} "
            f"actions_spent={self.action_count}"
        )


def render_board(grid: Sequence[Sequence[int]]) -> str:
    """A 64x64 char board with row labels and a two-line column ruler.

    The ruler reads vertically -- column 37 is the '3' on the first line above
    the '7' on the second.
    """
    if not grid:
        return "(empty grid)"

    width = len(grid[0])
    tens = "".join(str((c // 10) % 10) for c in range(width))
    units = "".join(str(c % 10) for c in range(width))
    pad = " " * _GUTTER

    lines = [f"{pad}{tens}", f"{pad}{units}"]
    for r, row_text in enumerate(format_grid_ascii(grid).split("\n")):
        lines.append(f"y{r:02d} {row_text}")
    return "\n".join(lines)


def legend_text() -> str:
    return f"Each character is one cell. Color legend: {ARC_COLOR_LEGEND}."


def diff_cells(prev: Optional[Sequence[Sequence[int]]], cur: Sequence[Sequence[int]]) -> list[tuple[int, int, int, int]]:
    """Every changed cell as (row, col, before, after).

    Deliberately exact rather than summarized: the agent decides what counts as
    a meaningful change. Returns [] when there is no previous frame or the
    shapes disagree.
    """
    if prev is None or len(prev) != len(cur):
        return []
    changes: list[tuple[int, int, int, int]] = []
    for r in range(len(cur)):
        if len(prev[r]) != len(cur[r]):
            return []
        for c in range(len(cur[r])):
            if prev[r][c] != cur[r][c]:
                changes.append((r, c, int(prev[r][c]), int(cur[r][c])))
    return changes


def diff_text(
    prev: Optional[Sequence[Sequence[int]]],
    cur: Sequence[Sequence[int]],
    max_cells: int = 40,
) -> str:
    """Compact change report. Lists individual cells while there are few enough
    to be worth reading, then falls back to a bounding box plus a count."""
    if prev is None:
        return "(no previous frame -- this is the first observation)"
    changes = diff_cells(prev, cur)
    if not changes:
        return "no cells changed (board is pixel-identical to the previous frame)"

    if len(changes) <= max_cells:
        parts = [
            f"y{r:02d}x{c:02d} {ARC_COLOR_CHARS[max(0, min(15, b))]}->{ARC_COLOR_CHARS[max(0, min(15, a))]}"
            for r, c, b, a in changes
        ]
        return f"{len(changes)} cells changed: " + ", ".join(parts)

    rows = [ch[0] for ch in changes]
    cols = [ch[1] for ch in changes]
    return (
        f"{len(changes)} cells changed, bounded by "
        f"y{min(rows):02d}x{min(cols):02d}-y{max(rows):02d}x{max(cols):02d} "
        f"(too many to list; read board.txt or use wmlib)"
    )


# 3 everywhere: goals.stable_key, interior_key below, the verifier probe's own
# copy and the upstream solver's _INTERIOR_BORDER. They must agree or the
# metrics stop being comparable.
HUD_BORDER = 3


def mask_hud(grid: Sequence[Sequence[int]], border: int = HUD_BORDER):
    """Zero the border band rather than cropping it.

    HUD timers and progress bars live in that band and tick on every action, so
    comparing full grids forces the model to predict a clock exactly or score
    nothing -- on vc33, 100% of observed cell changes were in this band.
    Zeroing rather than cropping keeps every cell coordinate valid, which
    matters because the model's own indices refer to the uncropped board.

    The verifier's probe runs as a `-c` script and carries its own copy of this
    (verifier.py `_PROBE`); `tools/test_avo_regressions.py` asserts the two
    agree by scoring one model through both paths. Every
    predicted-vs-actual comparison in the harness must go through one of them --
    `planner.diverged` did not, and that alone falsified 18 of 18 Tier-3 plans.
    """
    if not grid or border <= 0:
        return grid
    h, w = len(grid), len(grid[0])
    if h <= 2 * border or w <= 2 * border:
        return grid
    out = []
    for r, row in enumerate(grid):
        if r < border or r >= h - border:
            out.append([0] * w)
        else:
            out.append([0] * border + [int(v) for v in row[border : w - border]] + [0] * border)
    return out


HUD_ONLY_NOTE = ("NOTE: every change is in the outer 3-cell band (HUD/timer) -- "
                 "the playfield did not move.")


def change_report(
    prev: Optional[Sequence[Sequence[int]]],
    cur: Sequence[Sequence[int]],
    hud_note: bool = True,
) -> tuple[str, bool]:
    """`diff_text`, flagged when only the HUD band changed: `(text, hud_only)`.

    Annotates rather than masks. A timer tick reads as "the board changed" on ~15%
    of actions (measured 2026-09-21), which tells the agent a move worked when it
    did nothing -- but masking is unsafe where a playfield touches the border, and
    the two competitors who handled this disagree on it. So the cells are still
    listed; the agent is just told they are only the HUD.
    """
    text = diff_text(prev, cur)
    hud_only = (hud_note and prev is not None and bool(diff_cells(prev, cur))
                and interior_key(prev) == interior_key(cur))
    return (f"{HUD_ONLY_NOTE}\n{text}" if hud_only else text), hud_only


def interior_key(grid: Sequence[Sequence[int]], border: int = HUD_BORDER) -> int:
    """Hash of the board with a `border`-cell band stripped off every edge.

    HUD elements -- timers, progress bars, remaining-step counters -- live in
    that band and tick on every action, which makes a naive whole-board hash
    unique every single turn and useless as a novelty signal. Same trick as
    Corvid's `_interior_board_key` and `tools/dead_action_rate.py`.
    """
    if not grid:
        return 0
    h, w = len(grid), len(grid[0])
    if h <= 2 * border or w <= 2 * border:
        return hash(tuple(tuple(int(v) for v in row) for row in grid))
    interior = tuple(
        tuple(int(v) for v in row[border : w - border]) for row in grid[border : h - border]
    )
    return hash(interior)
