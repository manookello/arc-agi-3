"""Read API over the evidence store, importable from inside the agent workspace.

This is the agent's only route to structured views of what it has seen. It is
deliberately read-only *with respect to the game*: nothing here can step the
environment, so an agent that leans on `wmlib` instead of `play` spends no
scored actions.

It re-exports `physics`, which does write -- to grids, never to the game. Those
are the primitives a `transition()` is built from: `move`, `collides`,
`raycast`, `gravity`, `flood_fill`. See `physics.py` for the contract.
"""

import json
from pathlib import Path
from typing import Any, Optional, Sequence

from ..board_view import build_frame_view, diff_text as object_diff_text
from ..grid_utils import ARC_COLOR_CHARS, ARC_COLOR_LEGEND
from ..segmentation import segment_layer
from .observation import HUD_BORDER, diff_cells, diff_text, interior_key, mask_hud, render_board
from .physics import (
    DIRECTIONS,
    bbox,
    collides,
    direction,
    erase,
    fill,
    flood_fill,
    gravity,
    in_bounds,
    move,
    move_until_blocked,
    neighbors,
    objects,
    paint,
    raycast,
    reflect,
    rotate,
    size,
    translate,
    transpose,
)

__all__ = [
    # -- reading what has been seen
    "ARC_COLOR_CHARS",
    "ARC_COLOR_LEGEND",
    "Evidence",
    "HUD_BORDER",
    "build_frame_view",
    "diff_cells",
    "diff_text",
    "inspect",
    "interior_key",
    "load",
    "mask_hud",
    "object_diff_text",
    "read_pixels",
    "render_board",
    "segment",
    "segment_layer",
    # -- simulating what would happen (physics.py)
    "DIRECTIONS",
    "bbox",
    "collides",
    "direction",
    "erase",
    "fill",
    "flood_fill",
    "gravity",
    "in_bounds",
    "move",
    "move_until_blocked",
    "neighbors",
    "objects",
    "paint",
    "raycast",
    "reflect",
    "rotate",
    "size",
    "translate",
    "transpose",
]


def segment(grid: Sequence[Sequence[int]]) -> dict:
    """Connected-component objects for one board.

    Returns `{'nodes': [...], 'adjacency_list': [[i, j], ...]}`. Each node has
    `id`, `color` (character), `hash` (translation-invariant shape id -- the same
    shape in the same color anywhere on the board hashes the same, which is what
    makes cross-frame object tracking work), `pixels`, `boundary`, `children`.

    Not cheap: the containment pass is a full board flood-fill per component.
    Call it on the frames you care about, not on all of them.
    """
    return segment_layer([list(row) for row in grid], ARC_COLOR_CHARS)


class Evidence:
    """Everything recorded so far, loaded from `evidence/`."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.frames: list[dict] = _read_jsonl(self.root / "frames.jsonl")
        self.transitions: list[dict] = _read_jsonl(self.root / "transitions.jsonl")

    # -- frames --------------------------------------------------------------

    @property
    def grids(self) -> list[list[list[int]]]:
        return [f["grid"] for f in self.frames]

    @property
    def current(self) -> Optional[dict]:
        return self.frames[-1] if self.frames else None

    @property
    def grid(self) -> list[list[int]]:
        """The current board."""
        return self.frames[-1]["grid"] if self.frames else []

    def frame(self, i: int) -> dict:
        return self.frames[i]

    # -- transitions ---------------------------------------------------------

    def by_action(self, action: str) -> list[dict]:
        """Every transition produced by one action name."""
        name = action.strip().upper()
        return [t for t in self.transitions if t["action"] == name]

    def effective(self) -> list[dict]:
        """Transitions that changed the board."""
        return [t for t in self.transitions if t.get("board_changed")]

    def dead(self) -> list[dict]:
        """Transitions that changed nothing -- wasted actions."""
        return [t for t in self.transitions if not t.get("board_changed")]

    def pairs(self) -> list[tuple[list[list[int]], dict, list[list[int]]]]:
        """(before_grid, transition, after_grid) for every recorded transition.

        This is what a world model gets scored against.
        """
        out = []
        for t in self.transitions:
            before = self.frames[t["before"]]["grid"]
            after = self.frames[t["after"]]["grid"]
            out.append((before, t, after))
        return out

    # -- explicit attention over the frame store -----------------------------
    #
    # VISTA calls this "lossless visual memory": every frame is kept, and the
    # agent decides which past moment to bring back into view rather than hoping
    # it survived a context window. `frames.jsonl` already holds every frame, so
    # the store was already lossless -- what was missing was a cheap way to look
    # at part of one.
    #
    # VISTA's `inspect` returns an *image*. Ours returns text, because the agent's
    # only tool is `shell` and a shell returns stdout: an image could only reach
    # the model as an attachment on the *next* turn, and turns are the scarcest
    # thing here (~44 per game). A labelled text crop comes back inside the same
    # tool call. The retrieval is what matters and it is exact either way.

    def inspect(
        self,
        i: int = -1,
        region: Optional[Sequence[int]] = None,
        *,
        legend: bool = False,
    ) -> str:
        """Any recorded frame, or a rectangular part of one, as labelled text.

        `region` is `(row0, col0, row1, col1)`, inclusive, clipped to the board.
        Labels stay in **board** coordinates, so a crop can be read against the
        full frame without re-deriving offsets.
        """
        if not self.frames:
            return "(no frames recorded yet)"
        try:
            frame = self.frames[i]
        except IndexError:
            return f"(no frame {i}; {len(self.frames)} recorded, valid -{len(self.frames)}..{len(self.frames) - 1})"
        grid = frame["grid"]
        head = (f"frame {i if i >= 0 else len(self.frames) + i} "
                f"(action {frame.get('action_count')}, {frame.get('state')}, "
                f"level {frame.get('levels_completed')})")
        if region is None:
            return f"{head}\n{render_board(grid)}" + (f"\n{ARC_COLOR_LEGEND}" if legend else "")

        r0, c0, r1, c1 = (int(v) for v in region)
        r0, r1 = max(0, min(r0, r1)), min(len(grid) - 1, max(r0, r1))
        width = len(grid[0]) if grid else 0
        c0, c1 = max(0, min(c0, c1)), min(width - 1, max(c0, c1))
        if r0 > r1 or c0 > c1:
            return f"{head}\n(region {tuple(region)} is outside the board)"

        chars = ARC_COLOR_CHARS
        tens = "".join(str((c // 10) % 10) for c in range(c0, c1 + 1))
        units = "".join(str(c % 10) for c in range(c0, c1 + 1))
        lines = [f"{head}  rows {r0}-{r1}, cols {c0}-{c1}", f"    {tens}", f"    {units}"]
        for r in range(r0, r1 + 1):
            row = "".join(chars[grid[r][c] % len(chars)] for c in range(c0, c1 + 1))
            lines.append(f"y{r:02d} {row}")
        if legend:
            lines.append(ARC_COLOR_LEGEND)
        return "\n".join(lines)

    def read_pixels(
        self,
        i: int = -1,
        region: Optional[Sequence[int]] = None,
    ) -> list[list[int]]:
        """Exact integer colours for a region of a recorded frame.

        `inspect` is for looking; this is for computing. Returns the raw values so
        a hypothesis can be checked arithmetically rather than by eye.
        """
        if not self.frames:
            return []
        grid = self.frames[i]["grid"]
        if region is None:
            return [list(row) for row in grid]
        r0, c0, r1, c1 = (int(v) for v in region)
        r0, r1 = max(0, min(r0, r1)), min(len(grid) - 1, max(r0, r1))
        width = len(grid[0]) if grid else 0
        c0, c1 = max(0, min(c0, c1)), min(width - 1, max(c0, c1))
        if r0 > r1 or c0 > c1:
            return []
        return [[grid[r][c] for c in range(c0, c1 + 1)] for r in range(r0, r1 + 1)]

    def summary(self) -> str:
        lines = [
            f"{len(self.frames)} frames, {len(self.transitions)} transitions "
            f"({len(self.effective())} changed the board, {len(self.dead())} did not)"
        ]
        counts: dict[str, list[int]] = {}
        for t in self.transitions:
            slot = counts.setdefault(t["action"], [0, 0])
            slot[0] += 1
            if t.get("board_changed"):
                slot[1] += 1
        for name in sorted(counts):
            total, changed = counts[name]
            lines.append(f"  {name}: {total} tried, {changed} changed the board")
        return "\n".join(lines)


def load(root: Any = "evidence") -> Evidence:
    """Load the evidence store. Defaults to `evidence/` in the working dir."""
    return Evidence(Path(root))


def inspect(i: int = -1, region: Optional[Sequence[int]] = None, *,
            root: Any = "evidence", legend: bool = False) -> str:
    """Look at any frame recorded so far, or part of one. Costs no action.

    `wmlib.inspect()` is the current board; `wmlib.inspect(0)` is how the level
    started; `wmlib.inspect(-3, (20, 30, 28, 40))` is a 9x11 window of the frame
    three steps back.
    """
    return load(root).inspect(i, region, legend=legend)


def read_pixels(i: int = -1, region: Optional[Sequence[int]] = None,
                *, root: Any = "evidence") -> list[list[int]]:
    """Exact integer colours from a recorded frame. Costs no action."""
    return load(root).read_pixels(i, region)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
