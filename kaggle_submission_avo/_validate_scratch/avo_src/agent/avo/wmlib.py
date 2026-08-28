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
    "interior_key",
    "load",
    "mask_hud",
    "object_diff_text",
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
