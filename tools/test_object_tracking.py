"""Does the object channel notice that an object moved?

Run: `python tools/test_object_tracking.py`. Pure stdlib, no model, no GPU.

`_object_hash` is translation-invariant on purpose -- its own docstring says
"so objects can be matched across frames". But `diff_text` compared *sets* of
those hashes, so an object that merely moved was in both sets, was neither
added nor removed, and the object-level channel reported nothing at all. The
player moving is the single most important event in these games, and it was
invisible to everything except the raw `changed_cells` count.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from agent.board_view import build_frame_view, diff_text, track_objects

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


def grid(size, blocks):
    """`blocks` is a list of (value, [(r, c), ...])."""
    g = [[0] * size for _ in range(size)]
    for value, cells in blocks:
        for r, c in cells:
            g[r][c] = value
    return g


def square(top, left, n=2):
    return [(top + dr, left + dc) for dr in range(n) for dc in range(n)]


print("=== a moved object must read as moved, not as no change")

before = build_frame_view(grid(10, [(3, square(1, 1))]))
after = build_frame_view(grid(10, [(3, square(1, 4))]))
text = diff_text(before, after)
chk("diff_text says 'moved'", "moved" in text, text)
chk("...with the right offset", "(+0,+3)" in text, text)
chk("...and does NOT claim pixel-identical", "pixel-identical" not in text, text)

t = track_objects([n for n in before.nodes if n["pixels"] == 4],
                  [n for n in after.nodes if n["pixels"] == 4])
chk("tracked as exactly one move", len(t["moved"]) == 1, str(len(t["moved"])))
chk("nothing spuriously added", not t["added"], str(len(t["added"])))
chk("nothing spuriously removed", not t["removed"], str(len(t["removed"])))
_b, _a, dr, dc = t["moved"][0]
chk("offset is (0, +3)", (dr, dc) == (0, 3), f"({dr}, {dc})")

print("\n=== the old set-difference behaviour is what we are replacing")
# Both frames contain the same shape hash, so a set difference is empty --
# this asserts the bug would have reported nothing.
hashes_before = {n["hash"] for n in before.nodes if n["pixels"] == 4}
hashes_after = {n["hash"] for n in after.nodes if n["pixels"] == 4}
chk("the moved object's hash is unchanged (so a set diff sees nothing)",
    hashes_before == hashes_after and bool(hashes_before),
    f"{hashes_before} vs {hashes_after}")

print("\n=== appear / vanish / stay still")

empty = build_frame_view(grid(10, []))
one = build_frame_view(grid(10, [(3, square(2, 2))]))
chk("an object appearing reads as appeared", "appeared" in diff_text(empty, one), diff_text(empty, one))
chk("an object vanishing reads as vanished", "vanished" in diff_text(one, empty), diff_text(one, empty))
chk("identical frames read as pixel-identical",
    "pixel-identical" in diff_text(one, build_frame_view(grid(10, [(3, square(2, 2))]))))

print("\n=== two identical shapes: only the one that moved is reported")

g_before = grid(12, [(3, square(1, 1)), (3, square(8, 8))])
g_after = grid(12, [(3, square(1, 2)), (3, square(8, 8))])
tb = build_frame_view(g_before)
ta = build_frame_view(g_after)
t = track_objects([n for n in tb.nodes if n["pixels"] == 4],
                  [n for n in ta.nodes if n["pixels"] == 4])
chk("exactly one of the two twins moved", len(t["moved"]) == 1, str(len(t["moved"])))
chk("the other is counted as still", t["still"] == 1, str(t["still"]))
chk("no phantom add/remove among twins", not t["added"] and not t["removed"])
if t["moved"]:
    _b, _a, dr, dc = t["moved"][0]
    chk("the twin matched is the nearer one, offset (0,+1)", (dr, dc) == (0, 1), f"({dr}, {dc})")

print("\n=== a real move is distinguishable from a HUD-only tick")

# One cell changing in the top border band, no object motion.
hud_before = grid(20, [(3, square(9, 9))])
hud_after = grid(20, [(3, square(9, 9))])
hud_after[0][0] = 5
d = diff_text(build_frame_view(hud_before), build_frame_view(hud_after))
chk("a HUD-only tick reports no movement", "moved" not in d, d)
chk("...but is not called pixel-identical either", "pixel-identical" not in d, d)

print("\n=== degenerate inputs do not raise")
try:
    track_objects([], [])
    chk("empty/empty is fine", True)
except Exception as exc:  # noqa: BLE001
    chk("empty/empty is fine", False, repr(exc))

try:
    d = diff_text(None, one)
    chk("no previous frame is handled", "first observation" in d, d)
except Exception as exc:  # noqa: BLE001
    chk("no previous frame is handled", False, repr(exc))

print("\n=== the pathological board must not blow up")
import time

# Alternating single cells: hundreds of same-shape, same-colour objects in one
# hash bucket, which is the case the pair cap exists for.
alt = [[(3 if (r + c) % 2 == 0 else 0) for c in range(40)] for r in range(40)]
alt2 = [row[:] for row in alt]
alt2[20][20] = 0
# Segmenting this board costs ~12 s on its own, which is pre-existing
# `segment_layer` cost and not what this guards. Time the matching alone.
fa, fb = build_frame_view(alt), build_frame_view(alt2)
t0 = time.time()
t = track_objects(fa.nodes, fb.nodes)
elapsed = time.time() - t0
chk("1600 same-shape objects match in well under a second",
    elapsed < 1.0, f"{elapsed:.3f}s for {len(fa.nodes)} vs {len(fb.nodes)} nodes")
chk("...and the pair cap still returns a 1:1 assignment",
    len(t["moved"]) + t["still"] + len(t["removed"]) == len(fa.nodes),
    f"moved={len(t['moved'])} still={t['still']} removed={len(t['removed'])} of {len(fa.nodes)}")

# The realistic shape: a 64x64 board with a few objects, one of which moved.
board = [[0] * 64 for _ in range(64)]
for r in range(10, 14):
    for c in range(10, 14):
        board[r][c] = 3
shifted = [row[:] for row in board]
for r in range(10, 14):
    shifted[r][10] = 0
    shifted[r][14] = 3
# Build the views once: segmenting a 64x64 frame costs ~30 ms and is paid by
# the caller either way. What this guards is the matching added on top of it.
vb, vs = build_frame_view(board), build_frame_view(shifted)
t0 = time.time()
for _ in range(50):
    d = diff_text(vb, vs)
per_frame_ms = 1000 * (time.time() - t0) / 50
chk("a realistic 64x64 diff stays under 5 ms/frame", per_frame_ms < 5.0, f"{per_frame_ms:.2f} ms")
chk("...and reports the move", "moved (+0,+1)" in d, d)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
