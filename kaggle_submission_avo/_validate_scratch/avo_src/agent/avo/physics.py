"""Generative vocabulary for world models: move things, not just look at them.

`wmlib` is a *perceptual* library -- segment, hash, diff, render. It can tell the
agent that object 3 is a 6-pixel red shape at (12,30), and then offers nothing
that puts it anywhere else. Every `transition()` written against the old library
rebuilt gravity, collision and translation from `for r in range(64)` loops, from
scratch, for every game. This module is the missing half.

Three rules hold throughout, because a world model that violates them is a
subtle-bug generator and the harness verifies it in a subprocess where debugging
is expensive:

1. **Nothing mutates.** Every function that changes a board returns a new one.
   Aliasing a row between two states is the single easiest way to write a model
   that scores well on the first transition and nonsense afterwards.
2. **Cells are `(row, col)`, always in that order**, matching `diff_cells` and
   the `yNNxNN` labels on the rendered board.
3. **stdlib only.** The verifier runs `world_model.py` under `python -I`, so
   anything imported here must be in the standard library -- no numpy.

Deliberately domain-general. `gravity` is physics vocabulary; "the blue square
is the player" is a scene prior and belongs nowhere in this repo.
"""

from typing import Iterable, Optional, Sequence

__all__ = [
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
    "transpose",
    "translate",
]

DIRECTIONS = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
    "up_left": (-1, -1),
    "up_right": (-1, 1),
    "down_left": (1, -1),
    "down_right": (1, 1),
}


def direction(d) -> tuple:
    """Accept either a name (`"down"`) or a `(dr, dc)` pair, return `(dr, dc)`.

    Every function here takes a direction through this, so the agent can write
    whichever reads better without remembering which form each one wants.
    """
    if isinstance(d, str):
        try:
            return DIRECTIONS[d]
        except KeyError:
            raise ValueError(
                f"unknown direction {d!r}; use one of {sorted(DIRECTIONS)} or a (dr, dc) pair"
            ) from None
    dr, dc = d
    return int(dr), int(dc)


def size(grid: Sequence[Sequence[int]]) -> tuple:
    """`(height, width)`. Zero-safe, unlike `len(grid[0])`."""
    return (len(grid), len(grid[0]) if grid else 0)


def _copy(grid: Sequence[Sequence[int]]) -> list:
    return [list(row) for row in grid]


def _norm(cells: Iterable) -> list:
    return [(int(r), int(c)) for r, c in cells]


# -- shape ------------------------------------------------------------------

def bbox(cells: Iterable) -> Optional[tuple]:
    """`(top, left, bottom, right)` inclusive, or None for no cells."""
    pts = _norm(cells)
    if not pts:
        return None
    rows = [r for r, _ in pts]
    cols = [c for _, c in pts]
    return (min(rows), min(cols), max(rows), max(cols))


def translate(cells: Iterable, dr: int, dc: int) -> list:
    """Shift a cell set. Pure offset -- no board, no bounds, no collision."""
    return [(r + int(dr), c + int(dc)) for r, c in _norm(cells)]


def in_bounds(grid: Sequence[Sequence[int]], cells: Iterable) -> bool:
    """Whether every cell is on the board."""
    h, w = size(grid)
    return all(0 <= r < h and 0 <= c < w for r, c in _norm(cells))


def neighbors(r: int, c: int, diagonal: bool = False) -> list:
    """The 4 (or 8) cells around one, unbounded -- filter with `in_bounds`."""
    keys = ["up", "down", "left", "right"]
    if diagonal:
        keys += ["up_left", "up_right", "down_left", "down_right"]
    return [(r + dr, c + dc) for dr, dc in (DIRECTIONS[k] for k in keys)]


def reflect(cells: Iterable, axis: str = "vertical", grid=None) -> list:
    """Mirror a cell set within its own bounding box, or within `grid` if given.

    `axis="vertical"` flips left/right; `"horizontal"` flips up/down.
    """
    pts = _norm(cells)
    if not pts:
        return []
    if grid is not None:
        h, w = size(grid)
        top, left, bottom, right = 0, 0, h - 1, w - 1
    else:
        top, left, bottom, right = bbox(pts)
    if axis == "vertical":
        return [(r, left + right - c) for r, c in pts]
    if axis == "horizontal":
        return [(top + bottom - r, c) for r, c in pts]
    raise ValueError(f"axis must be 'vertical' or 'horizontal', not {axis!r}")


def rotate(cells: Iterable, quarter_turns: int = 1) -> list:
    """Rotate clockwise about the bounding box, `quarter_turns` x 90 degrees.

    The result is re-anchored to the original bounding box's top-left, so a
    rotated object stays where it was rather than drifting toward the origin.
    """
    pts = _norm(cells)
    if not pts:
        return []
    turns = int(quarter_turns) % 4
    top, left, _, _ = bbox(pts)
    out = [(r - top, c - left) for r, c in pts]
    for _ in range(turns):
        # Clockwise about the origin: (r, c) -> (c, (h - 1) - r).
        last_row = max(r for r, _ in out)
        out = [(c, last_row - r) for r, c in out]
    return [(r + top, c + left) for r, c in out]


def transpose(grid: Sequence[Sequence[int]]) -> list:
    """Swap rows and columns. Returns a new grid."""
    return [list(row) for row in zip(*grid)] if grid else []


# -- writing ----------------------------------------------------------------

def paint(grid: Sequence[Sequence[int]], cells: Iterable, value: int) -> list:
    """New board with `cells` set to `value`. Off-board cells are ignored.

    `value` is the integer colour, matching the raw grid. Segmentation nodes
    carry it as `node["value"]`; `node["color"]` is the display character.
    """
    out = _copy(grid)
    h, w = size(out)
    for r, c in _norm(cells):
        if 0 <= r < h and 0 <= c < w:
            out[r][c] = int(value)
    return out


def erase(grid: Sequence[Sequence[int]], cells: Iterable, background: int = 0) -> list:
    """New board with `cells` set back to `background`."""
    return paint(grid, cells, background)


def move(grid: Sequence[Sequence[int]], cells: Iterable, d, background: int = 0,
         value: Optional[int] = None) -> tuple:
    """Lift a rigid object, blank where it was, and stamp it at the offset.

    Returns `(new_grid, new_cells)`. Does no collision test -- compose with
    `collides` or use `move_until_blocked`. `value` defaults to the colour the
    object's first cell already has, which is what you want for a solid object.
    """
    pts = _norm(cells)
    dr, dc = direction(d)
    if not pts:
        return _copy(grid), []
    if value is None:
        r0, c0 = pts[0]
        h, w = size(grid)
        value = grid[r0][c0] if (0 <= r0 < h and 0 <= c0 < w) else background
    moved = translate(pts, dr, dc)
    return paint(erase(grid, pts, background), moved, value), moved


def fill(grid: Sequence[Sequence[int]], r: int, c: int, value: int,
         diagonal: bool = False) -> list:
    """Flood-fill the region containing `(r, c)` with `value`."""
    return paint(grid, flood_fill(grid, r, c, diagonal=diagonal), value)


# -- queries ----------------------------------------------------------------

def collides(grid: Sequence[Sequence[int]], cells: Iterable, d,
             background: int = 0, blocking: Optional[Iterable] = None) -> bool:
    """Whether moving `cells` by `d` would hit a wall or another object.

    An object never collides with the cells it is itself vacating, which is the
    detail hand-written collision code usually gets wrong: a 3-long horizontal
    bar moving right would otherwise always report a collision with its own
    middle cell.

    By default anything that is not `background` blocks. Pass `blocking` to
    restrict that to specific colour values -- e.g. `blocking=[5]` for a game
    where only walls stop movement and everything else is walked over.
    """
    pts = _norm(cells)
    dr, dc = direction(d)
    own = set(pts)
    h, w = size(grid)
    block = None if blocking is None else {int(v) for v in blocking}
    for r, c in pts:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < h and 0 <= nc < w):
            return True
        if (nr, nc) in own:
            continue
        v = grid[nr][nc]
        if block is None:
            if v != background:
                return True
        elif v in block:
            return True
    return False


def move_until_blocked(grid: Sequence[Sequence[int]], cells: Iterable, d,
                       background: int = 0, blocking: Optional[Iterable] = None,
                       max_steps: Optional[int] = None) -> tuple:
    """Slide an object until something stops it.

    Returns `(new_grid, new_cells, steps)`. `steps == 0` means it was already
    against a wall or an obstacle. Bounded by the board, so it terminates even
    on an empty row; `max_steps` bounds it further.
    """
    pts = _norm(cells)
    dr, dc = direction(d)
    board = _copy(grid)
    limit = max_steps if max_steps is not None else sum(size(grid))
    steps = 0
    while steps < limit and not collides(board, pts, (dr, dc), background, blocking):
        board, pts = move(board, pts, (dr, dc), background)
        steps += 1
    return board, pts, steps


def gravity(grid: Sequence[Sequence[int]], cells: Iterable, d="down",
            background: int = 0, blocking: Optional[Iterable] = None) -> tuple:
    """`move_until_blocked` named for the thing it usually models."""
    return move_until_blocked(grid, cells, d, background=background, blocking=blocking)


def raycast(grid: Sequence[Sequence[int]], r: int, c: int, d,
            background: int = 0, max_steps: Optional[int] = None) -> Optional[dict]:
    """First non-background cell along a ray from `(r, c)`, exclusive.

    Returns `{"r", "c", "value", "distance"}`, or None if the ray leaves the
    board without hitting anything. The starting cell is never reported, so
    casting from inside an object finds what that object is facing.
    """
    dr, dc = direction(d)
    h, w = size(grid)
    if dr == 0 and dc == 0:
        raise ValueError("raycast needs a direction with a non-zero step")
    limit = max_steps if max_steps is not None else h + w
    rr, cc = int(r), int(c)
    for step in range(1, limit + 1):
        rr, cc = rr + dr, cc + dc
        if not (0 <= rr < h and 0 <= cc < w):
            return None
        if grid[rr][cc] != background:
            return {"r": rr, "c": cc, "value": grid[rr][cc], "distance": step}
    return None


def flood_fill(grid: Sequence[Sequence[int]], r: int, c: int,
               diagonal: bool = False) -> list:
    """Every cell connected to `(r, c)` with the same value.

    The segmenter has had this inlined inside `segment_layer` since it was
    ported; this is the same 4-connected fill, callable.
    """
    h, w = size(grid)
    r, c = int(r), int(c)
    if not (0 <= r < h and 0 <= c < w):
        return []
    target = grid[r][c]
    seen = {(r, c)}
    stack = [(r, c)]
    while stack:
        cr, cc = stack.pop()
        for nr, nc in neighbors(cr, cc, diagonal=diagonal):
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in seen and grid[nr][nc] == target:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return sorted(seen)


def objects(grid: Sequence[Sequence[int]], value: Optional[int] = None,
            ignore_background: bool = True) -> list:
    """Segmentation nodes, each carrying a usable `cells` list.

    Thin wrapper over `wmlib.segment` that filters to what a transition usually
    wants: one colour, and not the background blob. `node["cells"]` feeds
    straight into `move`, `collides` and `paint`.
    """
    from .wmlib import segment  # local: keeps this module importable standalone

    nodes = segment(grid)["nodes"]
    if ignore_background and nodes:
        background = max(nodes, key=lambda n: n["pixels"])
        nodes = [n for n in nodes if n["id"] != background["id"]]
    if value is not None:
        nodes = [n for n in nodes if n.get("value") == int(value)]
    return nodes
