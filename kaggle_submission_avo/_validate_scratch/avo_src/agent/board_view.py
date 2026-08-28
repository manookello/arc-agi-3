"""Turns a raw ARC-AGI-3 frame into the compact, model-friendly view used in
prompts: segmentation objects (not raw pixels), an ascii rendering, and a
before/after diff against the previous frame.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from .grid_utils import ARC_COLOR_CHARS, format_grid_ascii
from .segmentation import segment_layer


def _bbox(boundary: list[list[int]]) -> str:
    if not boundary:
        return "()"
    rows = [p[0] for p in boundary]
    cols = [p[1] for p in boundary]
    return f"({min(rows)},{min(cols)})-({max(rows)},{max(cols)})"


@dataclass
class FrameView:
    grid: list[list[int]]
    ascii: str
    nodes: list[dict]
    adjacency_list: list[list[int]]

    def objects_text(self) -> str:
        if not self.nodes:
            return "(no objects)"
        lines = []
        for n in self.nodes:
            lines.append(
                f"#{n['id']} color={n['color']} pixels={n['pixels']} "
                f"bbox={_bbox(n['boundary'])} hash={n['hash'][:8]} children={n['children']}"
            )
        return "\n".join(lines)

    def adjacency_text(self) -> str:
        if not self.adjacency_list:
            return "(none)"
        return ", ".join(f"{a}-{b}" for a, b in self.adjacency_list)


def build_frame_view(grid: list[list[int]]) -> FrameView:
    seg = segment_layer(grid, ARC_COLOR_CHARS)
    return FrameView(
        grid=grid,
        ascii=format_grid_ascii(grid),
        nodes=seg["nodes"],
        adjacency_list=seg["adjacency_list"],
    )


def _background_hash(nodes: list[dict]) -> Optional[str]:
    """The largest-pixel node is almost always the background. Its shape hash
    changes on literally any single-pixel change elsewhere on the board, which
    would otherwise show up every turn as spurious new/disappeared objects."""
    if not nodes:
        return None
    return max(nodes, key=lambda n: n["pixels"])["hash"]


def diff_text(prev: Optional[FrameView], cur: FrameView) -> str:
    """Compact before/after summary: object hashes added/removed, and raw
    cell-change count, so the model can tell a real gameplay change from a
    HUD/timer-only tick without re-reading the whole board."""
    if prev is None:
        return "(no previous frame -- this is the first observation)"

    prev_bg = _background_hash(prev.nodes)
    cur_bg = _background_hash(cur.nodes)
    prev_set = {n["hash"] for n in prev.nodes if n["hash"] != prev_bg}
    cur_set = {n["hash"] for n in cur.nodes if n["hash"] != cur_bg}
    added = cur_set - prev_set
    removed = prev_set - cur_set

    changed_cells = 0
    if len(prev.grid) == len(cur.grid) and (not prev.grid or len(prev.grid[0]) == len(cur.grid[0])):
        for r in range(len(cur.grid)):
            for c in range(len(cur.grid[0])):
                if prev.grid[r][c] != cur.grid[r][c]:
                    changed_cells += 1

    parts = [f"changed_cells={changed_cells}"]
    parts.append(f"object_count {len(prev.nodes)} -> {len(cur.nodes)}")
    if added:
        parts.append(f"new object shapes (hash): {', '.join(h[:8] for h in list(added)[:8])}")
    if removed:
        parts.append(f"disappeared object shapes (hash): {', '.join(h[:8] for h in list(removed)[:8])}")
    if not added and not removed and changed_cells == 0:
        parts.append("board is pixel-identical to the previous frame")
    return "; ".join(parts)
