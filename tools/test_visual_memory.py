"""Can the agent look back at what it has already seen, exactly?

Run: `python tools/test_visual_memory.py`. No GPU, no LLM, no network.

VISTA calls this "lossless visual memory": every frame the environment returned is
kept, and the agent decides which past moment to bring back into view rather than
hoping it survived a context window. `evidence/frames.jsonl` was already lossless
for *settled* frames; what was missing was (a) a cheap way to look at part of one,
and (b) the animation keyframes, which `env._last_grid` dropped on the floor.

The load-bearing property here is **index integrity**. `transitions.jsonl` stores
`before`/`after` as indices into `frames.jsonl`, and every world model is scored
against those pairs. Writing animation frames into that same file would silently
renumber the store and invalidate every recorded transition -- a corruption that
would show up as a world model that suddenly cannot predict anything, with no
error anywhere.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from agent.avo import wmlib                                      # noqa: E402
from agent.avo.observation import Observation                    # noqa: E402

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


def board(fill=0, size=64):
    return [[fill] * size for _ in range(size)]


tmp = Path(tempfile.mkdtemp(prefix="avo_vm_"))
ev = tmp / "evidence"
ev.mkdir(parents=True)


def write(name, rows):
    (ev / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# Three frames: blank, one blue cell, two cells.
g0 = board()
g1 = board(); g1[10][20] = 9
g2 = board(); g2[10][20] = 9; g2[10][21] = 11
write("frames.jsonl", [
    {"i": 0, "action_count": 0, "state": "NOT_FINISHED", "levels_completed": 0,
     "win_levels": 7, "valid_actions": ["ACTION1"], "grid": g0},
    {"i": 1, "action_count": 1, "state": "NOT_FINISHED", "levels_completed": 0,
     "win_levels": 7, "valid_actions": ["ACTION1"], "grid": g1},
    {"i": 2, "action_count": 2, "state": "NOT_FINISHED", "levels_completed": 1,
     "win_levels": 7, "valid_actions": ["ACTION1"], "grid": g2},
])

print("=== inspect: any frame, whole board")
e = wmlib.load(ev)
cur = e.inspect()
chk("the default is the current frame", "frame 2" in cur, cur.splitlines()[0])
chk("it carries the column ruler", "y00" in cur)
chk("an older frame is reachable by index", "frame 0" in e.inspect(0))
chk("negative indices work", "frame 1" in e.inspect(-2))
chk("progress is in the header",
    "level 1" in cur and "action 2" in cur, cur.splitlines()[0])

print("\n=== inspect: a region, labelled in BOARD coordinates")
crop = e.inspect(2, (8, 18, 12, 23))
lines = crop.splitlines()
chk("the header names the window", "rows 8-12, cols 18-23" in lines[0], lines[0])
chk("row labels are absolute, not crop-relative",
    lines[3].startswith("y08") and lines[-1].startswith("y12"),
    f"{lines[3][:4]} .. {lines[-1][:4]}")
chk("the crop is the requested width", len(lines[3]) - 4 == 6, str(len(lines[3]) - 4))
chk("the ruler shows absolute columns", lines[1].strip().startswith("1"), repr(lines[1]))
# The two coloured cells are at (10,20) and (10,21) -> offsets 2 and 3 of the crop.
row10 = next(ln for ln in lines if ln.startswith("y10"))
chk("the cells land at the right offsets in the crop",
    row10[4 + 2] != row10[4 + 0] and row10[4 + 3] != row10[4 + 2],
    repr(row10))

print("\n=== inspect: bad input degrades, never raises")
chk("an out-of-range index says so", "no frame" in e.inspect(99), e.inspect(99)[:60])
chk("a region off the board says so", "outside the board" in e.inspect(2, (200, 200, 210, 210)))
chk("a reversed region is normalised", "rows 8-12" in e.inspect(2, (12, 23, 8, 18)))
chk("an oversized region is clipped", "cols 60-63" in e.inspect(2, (0, 60, 3, 999)))
empty = wmlib.load(tmp / "nothing")
chk("an empty store says so", "no frames" in empty.inspect())
chk("...and read_pixels returns nothing", empty.read_pixels() == [])

print("\n=== read_pixels: exact values, for computing rather than looking")
px = e.read_pixels(2, (10, 20, 10, 21))
chk("a 1x2 window returns the exact colours", px == [[9, 11]], str(px))
chk("the whole board comes back at full size",
    len(e.read_pixels(0)) == 64 and len(e.read_pixels(0)[0]) == 64)
chk("it is a copy, not a view into the store",
    (lambda p: (p[0].__setitem__(0, 99), e.read_pixels(2, (10, 20, 10, 21)) == [[9, 11]])[1])(px))
chk("module-level helpers exist", callable(wmlib.inspect) and callable(wmlib.read_pixels))
chk("both are exported", "inspect" in wmlib.__all__ and "read_pixels" in wmlib.__all__)

print("\n=== animation keyframes must NOT renumber the evidence store")
from agent.avo.workspace import Workspace                        # noqa: E402

ws_root = tmp / "ws"
ws = Workspace(ws_root, game_id="test", world_model=False)


def obs(grid, n):
    return Observation(grid=grid, state="NOT_FINISHED", levels_completed=0, win_levels=7,
                       valid_actions=["ACTION1"], action_count=n)


i0 = ws.record_frame(obs(g0, 0))
i1 = ws.record_frame(obs(g1, 1), [board(3), board(4)])   # two animation keyframes
i2 = ws.record_frame(obs(g2, 2))
ws.record_transition(i0, i1, "ACTION1", None, None, obs(g1, 1))
ws.record_transition(i1, i2, "ACTION1", None, None, obs(g2, 2))

chk("settled frames are numbered consecutively", [i0, i1, i2] == [0, 1, 2], str([i0, i1, i2]))
ev2 = wmlib.load(ws_root / "evidence")
chk("frames.jsonl holds ONLY settled frames", len(ev2.frames) == 3, f"{len(ev2.frames)} frames")
chk("transition indices still resolve", len(ev2.pairs()) == 2)
chk("...to the right boards", ev2.pairs()[0][0] == g0 and ev2.pairs()[0][2] == g1)

anim_file = ws_root / "evidence" / "animation.jsonl"
chk("animation frames are kept, in their own file", anim_file.is_file())
anim = [json.loads(ln) for ln in anim_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
chk("both keyframes were recorded", len(anim) == 2, f"{len(anim)} recorded")
chk("each names the settled frame it preceded", all(a["frame"] == 1 for a in anim))
chk("and its position in the animation", [a["step"] for a in anim] == [0, 1])
chk("the keyframe grids are intact", anim[0]["grid"][0][0] == 3 and anim[1]["grid"][0][0] == 4)
chk("a frame with no animation writes no rows",
    sum(1 for a in anim if a["frame"] in (0, 2)) == 0)

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
