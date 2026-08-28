"""Tests for agent/avo/physics.py -- the simulation vocabulary world models use.

Run: `python tools/test_physics.py`. Stdlib only, no LLM, under a second.

These matter more than most tests here: the agent's `world_model.py` is executed
in a subprocess under `python -I`, where a wrong primitive surfaces as a bare
`"TypeError: msg"` with no traceback and costs a whole repair segment to chase.
Anything exported to the agent has to be right before it ships.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.avo import physics as P

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


def grid(rows):
    """Build a grid from strings: '.' is background, digits are colours."""
    return [[0 if ch == "." else int(ch) for ch in row] for row in rows]


def show(g):
    return "/".join("".join("." if v == 0 else str(v) for v in row) for row in g)


# --------------------------------------------------------------------------
print("=== directions and shape")

chk("named direction resolves", P.direction("down") == (1, 0))
chk("tuple direction passes through", P.direction((-1, 2)) == (-1, 2))
try:
    P.direction("sideways")
    chk("unknown direction raises", False)
except ValueError as exc:
    chk("unknown direction raises a useful error", "sideways" in str(exc))

chk("size is zero-safe", P.size([]) == (0, 0))
chk("bbox is inclusive", P.bbox([(2, 3), (4, 7)]) == (2, 3, 4, 7))
chk("bbox of nothing is None", P.bbox([]) is None)
chk("translate offsets", P.translate([(1, 1)], 2, -1) == [(3, 0)])

g = grid(["....", "....", "...."])
chk("in_bounds accepts on-board", P.in_bounds(g, [(0, 0), (2, 3)]))
chk("in_bounds rejects off-board", not P.in_bounds(g, [(3, 0)]))
chk("neighbors gives 4 by default", len(P.neighbors(5, 5)) == 4)
chk("neighbors gives 8 diagonally", len(P.neighbors(5, 5, diagonal=True)) == 8)

# --------------------------------------------------------------------------
print("\n=== writing is pure -- the source board must never change")

before = grid(["...", "...", "..."])
snapshot = [row[:] for row in before]
after = P.paint(before, [(1, 1)], 4)
chk("paint sets the cell", after[1][1] == 4)
chk("paint does not touch the original", before == snapshot)
chk("paint returns fresh rows, not aliases", after[0] is not before[0])
chk("erase restores background", P.erase(after, [(1, 1)])[1][1] == 0)
chk("paint ignores off-board cells", P.paint(before, [(9, 9)], 4) == snapshot)

# --------------------------------------------------------------------------
print("\n=== collision -- an object must not collide with itself")

#  a 3-wide bar with a wall two cells to its right
board = grid([
    "........",
    ".333..5.",
    "........",
])
bar = [(1, 1), (1, 2), (1, 3)]

chk("a bar can step right into empty space",
    not P.collides(board, bar, "right"),
    "self-collision with its own middle cell is the classic bug here")
chk("a bar can step left into empty space", not P.collides(board, bar, "left"))
# The 5 sits at column 6, so the bar is adjacent to it once shifted two columns.
adjacent = P.translate(bar, 0, 2)  # occupies columns 3-5
chk("stepping into a wall collides",
    P.collides(board, adjacent, "right"),
    "that step would land the bar's right end on the 5 at column 6")
chk("stepping off the board collides", P.collides(board, [(0, 7)], "right"))
chk("blocking= restricts what stops it",
    not P.collides(board, adjacent, "right", blocking=[9]),
    "only colour 9 blocks, so the 5 is walked over")

# --------------------------------------------------------------------------
print("\n=== move and slide")

moved, cells = P.move(board, bar, "right")
chk("move vacates the old cells", moved[1][1] == 0, show(moved))
chk("move stamps the new ones", moved[1][2] == 3 and moved[1][4] == 3, show(moved))
chk("move reports the new cells", cells == [(1, 2), (1, 3), (1, 4)])
chk("move keeps the object's colour", {moved[r][c] for r, c in cells} == {3})

slid, cells, steps = P.move_until_blocked(board, bar, "right")
chk("slide stops next to the obstacle",
    steps == 2 and cells[-1] == (1, 5), f"steps={steps} {show(slid)}")
chk("slide leaves the obstacle intact", slid[1][6] == 5)

falling = grid(["..2.", "....", "....", "...."])
floor, cells, steps = P.gravity(falling, [(0, 2)], "down")
chk("gravity falls to the floor", steps == 3 and cells == [(3, 2)], f"steps={steps}")
chk("gravity leaves nothing behind", floor[0][2] == 0, show(floor))

blocked = grid(["..2.", "....", "..7.", "...."])
_, cells, steps = P.gravity(blocked, [(0, 2)], "down")
chk("gravity stops on an obstacle", steps == 1 and cells == [(1, 2)], f"steps={steps}")

_, _, steps = P.gravity(grid(["..2.", "..7."]), [(0, 2)], "down")
chk("an already-blocked object does not move", steps == 0)

# --------------------------------------------------------------------------
print("\n=== raycast")

ray_board = grid([
    "........",
    ".3....5.",
    "........",
])
hit = P.raycast(ray_board, 1, 1, "right")
chk("raycast finds the first non-background cell",
    hit and (hit["r"], hit["c"], hit["value"]) == (1, 6, 5), str(hit))
chk("raycast reports distance", hit and hit["distance"] == 5, str(hit))
chk("raycast excludes its own starting cell",
    P.raycast(ray_board, 1, 1, "right")["value"] == 5,
    "the 3 at the origin must not be the hit")
chk("raycast off the edge returns None", P.raycast(ray_board, 1, 1, "up") is None)
try:
    P.raycast(ray_board, 1, 1, (0, 0))
    chk("a zero direction raises", False)
except ValueError:
    chk("a zero direction raises rather than looping", True)

# --------------------------------------------------------------------------
print("\n=== flood fill")

region = grid([
    "1100",
    "1000",
    "0011",
])
chk("flood_fill takes the connected region",
    P.flood_fill(region, 0, 0) == [(0, 0), (0, 1), (1, 0)])
chk("flood_fill does not jump a diagonal by default",
    (2, 2) not in P.flood_fill(region, 0, 0))
chk("diagonal=True does jump it",
    set(P.flood_fill(region, 0, 2, diagonal=True)) >= {(0, 2), (1, 2)})
chk("flood_fill off-board is empty, not an exception", P.flood_fill(region, 9, 9) == [])
chk("fill recolours the region", P.fill(region, 0, 0, 8)[0][0] == 8)

# --------------------------------------------------------------------------
print("\n=== symmetry")

el = [(0, 0), (1, 0), (2, 0), (2, 1)]  # an L
chk("rotating four times is the identity",
    sorted(P.rotate(el, 4)) == sorted(el), str(P.rotate(el, 4)))
chk("rotation stays in its own bounding box",
    P.bbox(P.rotate(el, 1))[:2] == P.bbox(el)[:2],
    "a rotated object must not drift toward the origin")
chk("reflecting twice is the identity",
    sorted(P.reflect(P.reflect(el))) == sorted(el))
chk("vertical reflection mirrors columns",
    sorted(P.reflect([(0, 0), (0, 2)])) == [(0, 0), (0, 2)])
chk("horizontal reflection mirrors rows",
    sorted(P.reflect([(0, 0), (2, 0)], axis="horizontal")) == [(0, 0), (2, 0)])
chk("reflection can use the whole board",
    P.reflect([(0, 0)], grid=grid(["....", "...."])) == [(0, 3)])
chk("transpose swaps axes", P.transpose(grid(["12", "34"])) == [[1, 3], [2, 4]])
chk("transpose of nothing is nothing", P.transpose([]) == [])

# --------------------------------------------------------------------------
print("\n=== objects(): segmentation output must feed straight back in")

scene = grid([
    "........",
    "..33....",
    "..33....",
    "......6.",
])
found = P.objects(scene)
chk("background is dropped", all(n["pixels"] < 20 for n in found), str(len(found)))
chk("objects carry a usable cell list",
    all(isinstance(n.get("cells"), list) and n["cells"] for n in found))
chk("objects carry the integer colour, not just the char",
    all(isinstance(n.get("value"), int) for n in found))

square = next(n for n in found if n["pixels"] == 4)
chk("cells round-trip through move",
    P.move(scene, square["cells"], "down")[1] == [(2, 2), (2, 3), (3, 2), (3, 3)])
chk("filtering by colour works", len(P.objects(scene, value=6)) == 1)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
