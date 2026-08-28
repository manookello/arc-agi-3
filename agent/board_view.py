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


def _anchor(node: dict) -> tuple[int, int]:
    """Top-left corner of the node's bounding box.

    Under a pure translation every cell shifts by the same offset, so this
    anchor shifts by exactly that offset -- which is what makes it a usable
    position key for matching an object to itself in the next frame.
    """
    cells = node.get("cells") or node.get("boundary") or []
    if not cells:
        return (0, 0)
    return (min(c[0] for c in cells), min(c[1] for c in cells))


# Guard against the pathological board. Matching is O(p*c) inside one hash
# bucket; a 64x64 frame of alternating single cells would put thousands of
# same-shape objects in one bucket. Past this many candidate pairs we fall back
# to pairing in segmentation order, which is still a correct 1:1 assignment.
_MAX_MATCH_PAIRS = 4096


def track_objects(prev_nodes: list[dict], cur_nodes: list[dict]) -> dict:
    """Match objects across two frames, so that a move is reported as a move.

    `diff_text` used to compare *sets* of shape hashes. `_object_hash` is
    translation-invariant by construction (`segmentation.py`), so an object that
    merely moved has the same hash in both frames: it appeared in both sets, was
    neither added nor removed, and the object channel reported no change at all.
    That silently hid the single most important event in these games -- the
    player moving -- leaving only the raw `changed_cells` count to betray it.

    Objects are matched within a hash bucket (same shape and colour), nearest
    anchor first, so an object is matched to the instance of itself that moved
    least. Returns `moved` (with per-object offsets), `added`, `removed` and the
    count that stayed put.
    """
    prev_by_hash: dict[str, list[dict]] = {}
    for node in prev_nodes:
        prev_by_hash.setdefault(node["hash"], []).append(node)
    cur_by_hash: dict[str, list[dict]] = {}
    for node in cur_nodes:
        cur_by_hash.setdefault(node["hash"], []).append(node)

    moved: list[tuple[dict, dict, int, int]] = []
    still = 0
    added: list[dict] = []
    removed: list[dict] = []

    for shape, previous in prev_by_hash.items():
        current = cur_by_hash.get(shape, [])
        if not current:
            removed.extend(previous)
            continue

        if len(previous) * len(current) > _MAX_MATCH_PAIRS:
            pairs = [(i, i) for i in range(min(len(previous), len(current)))]
        else:
            # Cheapest pairs first, so the closest correspondence wins the
            # match rather than whichever object segmentation happened to list
            # first. Ties break on index to stay deterministic.
            candidates = sorted(
                (
                    abs(_anchor(p)[0] - _anchor(c)[0]) + abs(_anchor(p)[1] - _anchor(c)[1]),
                    i,
                    j,
                )
                for i, p in enumerate(previous)
                for j, c in enumerate(current)
            )
            used_prev: set[int] = set()
            used_cur: set[int] = set()
            pairs = []
            for _, i, j in candidates:
                if i in used_prev or j in used_cur:
                    continue
                used_prev.add(i)
                used_cur.add(j)
                pairs.append((i, j))

        matched_prev = {i for i, _ in pairs}
        matched_cur = {j for _, j in pairs}
        for i, j in pairs:
            before, after = previous[i], current[j]
            (br, bc), (ar, ac) = _anchor(before), _anchor(after)
            if (br, bc) == (ar, ac):
                still += 1
            else:
                moved.append((before, after, ar - br, ac - bc))
        removed.extend(p for i, p in enumerate(previous) if i not in matched_prev)
        added.extend(c for j, c in enumerate(current) if j not in matched_cur)

    for shape, current in cur_by_hash.items():
        if shape not in prev_by_hash:
            added.extend(current)

    return {"moved": moved, "added": added, "removed": removed, "still": still}


def diff_text(prev: Optional[FrameView], cur: FrameView) -> str:
    """Compact before/after summary: which objects moved, appeared or vanished,
    plus the raw cell-change count, so the model can tell a real gameplay change
    from a HUD/timer-only tick without re-reading the whole board."""
    if prev is None:
        return "(no previous frame -- this is the first observation)"

    prev_bg = _background_hash(prev.nodes)
    cur_bg = _background_hash(cur.nodes)
    tracked = track_objects(
        [n for n in prev.nodes if n["hash"] != prev_bg],
        [n for n in cur.nodes if n["hash"] != cur_bg],
    )

    changed_cells = 0
    if len(prev.grid) == len(cur.grid) and (not prev.grid or len(prev.grid[0]) == len(cur.grid[0])):
        for r in range(len(cur.grid)):
            for c in range(len(cur.grid[0])):
                if prev.grid[r][c] != cur.grid[r][c]:
                    changed_cells += 1

    parts = [f"changed_cells={changed_cells}"]
    parts.append(f"object_count {len(prev.nodes)} -> {len(cur.nodes)}")
    if tracked["moved"]:
        shown = ", ".join(
            f"{before['color']}x{before['pixels']} at {_anchor(before)} moved ({dr:+d},{dc:+d})"
            for before, _after, dr, dc in tracked["moved"][:6]
        )
        parts.append(f"moved: {shown}")
    if tracked["added"]:
        parts.append(
            "appeared: "
            + ", ".join(f"{n['color']}x{n['pixels']} at {_anchor(n)}" for n in tracked["added"][:6])
        )
    if tracked["removed"]:
        parts.append(
            "vanished: "
            + ", ".join(f"{n['color']}x{n['pixels']} at {_anchor(n)}" for n in tracked["removed"][:6])
        )
    if not tracked["moved"] and not tracked["added"] and not tracked["removed"] and changed_cells == 0:
        parts.append("board is pixel-identical to the previous frame")
    return "; ".join(parts)
