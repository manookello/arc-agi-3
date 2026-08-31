"""Does the generated motion channel report real movement, compactly?

Run: `python tools/test_motion_channel.py`. No GPU, no LLM, no network.

This tests the code that SHIPS -- `motion_text` / `track_objects` as generated into
`notebooks/corvid-source/.../utils/segmentation.py` -- not the copy in
`agent/board_view.py` it was ported from. Those can drift, and only the generated
one runs on Kaggle.

Two properties matter and pull against each other:

  * it must see motion. Corvid's `_object_hash` is translation-invariant, so a
    moved object has the SAME hash in both frames; comparing hashes cannot see it.
  * it must stay short. Prefill is already ~84% of the run's token work, and
    `context-window` proved that enlarging prompts costs more than it returns.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SEG = (REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference"
       / "inference" / "utils" / "segmentation.py")

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


if not SEG.is_file():
    print(f"  [skip] generated segmentation not found at {SEG}")
    raise SystemExit(0)

ns: dict = {}
exec(compile(SEG.read_text(encoding="utf-8"), str(SEG), "exec"), ns)  # noqa: S102

if "motion_text" not in ns:
    print("  [skip] motion-channel is not in ACTIVE_ARMS, so the code is not in the tree.")
    raise SystemExit(0)

segment_layer = ns["segment_layer"]
motion_text = ns["motion_text"]
track_objects = ns["track_objects"]
CHARS = "WwgGcBMPRbSYOrNp"


def board(size, blocks):
    g = [[0] * size for _ in range(size)]
    for value, cells in blocks:
        for r, c in cells:
            g[r][c] = value
    return g


def square(top, left, n=2):
    return [(top + dr, left + dc) for dr in range(n) for dc in range(n)]


def seg(g):
    return segment_layer(g, CHARS)


print("=== a moved object must be reported as moved")
a = board(20, [(3, square(4, 4))])
b = board(20, [(3, square(4, 7))])
text = motion_text(seg(a), seg(b))
chk("motion_text is non-empty", bool(text), repr(text))
chk("it names the offset (+0,+3)", "[+0,+3]" in text, text)

# The property that makes this necessary at all.
ha = {n["hash"] for n in seg(a)["nodes"] if n["pixels"] == 4}
hb = {n["hash"] for n in seg(b)["nodes"] if n["pixels"] == 4}
chk("the hash is UNCHANGED by the move, so hashes alone cannot see it",
    ha == hb and bool(ha), f"{ha} vs {hb}")

print("\n=== the sk48 mechanic: different objects, different distances, one action")
# Two distinct shapes moving by different amounts, which is the rule sk48 turns on.
a2 = board(30, [(3, square(5, 5, 2)), (5, square(15, 5, 3))])
b2 = board(30, [(3, square(11, 5, 2)), (5, square(27, 5, 3))])
t2 = motion_text(seg(a2), seg(b2))
chk("both movers are reported", t2.count("[") >= 2, t2)
chk("their offsets differ", "[+6,+0]" in t2 and "[+12,+0]" in t2, t2)

print("\n=== a static board must say nothing")
chk("identical frames produce an empty string", motion_text(seg(a), seg(a)) == "",
    repr(motion_text(seg(a), seg(a))))

print("\n=== appear / vanish")
empty = board(20, [])
chk("an appearing object is reported", "appeared" in motion_text(seg(empty), seg(a)),
    motion_text(seg(empty), seg(a)))
chk("a vanishing object is reported", "vanished" in motion_text(seg(a), seg(empty)),
    motion_text(seg(a), seg(empty)))

print("\n=== it must stay compact on a busy board")
# Twelve movers: the cap must hold the line rather than listing every one.
many_a = board(40, [(3, square(2 + 3 * i, 2, 2)) for i in range(12)])
many_b = board(40, [(3, square(2 + 3 * i, 4, 2)) for i in range(12)])
busy = motion_text(seg(many_a), seg(many_b))
chk("a 12-mover board stays under 220 chars", len(busy) < 220, f"{len(busy)} chars: {busy[:90]}")
chk("...and says how many were elided", "more moved" in busy, busy[-40:])

print("\n=== the background must not be reported as moving")
# One cell changes in a large field; the biggest object is background and its hash
# shifts on any change, which would otherwise fake a move every single turn.
bg_a = board(24, [(3, square(10, 10))])
bg_b = board(24, [(3, square(10, 10))])
bg_b[0][0] = 5
t3 = motion_text(seg(bg_a), seg(bg_b))
chk("a lone HUD-ish cell change reports no movement", "[" not in t3, repr(t3))

print("\n=== degenerate inputs must not raise")
for label, args in (("empty segmentations", ({"nodes": []}, {"nodes": []})),
                    ("None-ish", ({}, {}))):
    try:
        motion_text(*args)
        chk(f"{label} is handled", True)
    except Exception as exc:  # noqa: BLE001
        chk(f"{label} is handled", False, repr(exc))

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
