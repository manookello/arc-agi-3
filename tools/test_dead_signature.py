"""Does the shipped dead-signature code do what the port promised?

Run: `python tools/test_dead_signature.py`. No GPU, no model, no network.

Same shape as `test_novelty_gate.py`, for the same reason. The arm lives in
`notebooks/corvid-source/.../solver.py` as a generated patch inside a module that
cannot be imported without `arcengine`, so this lifts the pure pieces
(`_DEADSIG_K`, `_grid_components`, `_click_signature`) out by AST and exercises
them directly.

The last section is the one that matters. Toy grids prove the arithmetic; three
arms have now shipped a mechanism that moved exactly as designed while the score
did not follow, and one (`motionchannel_inert_v18`) shipped a mechanism that did
not move at all and cost 2h12m to discover. So this replays the archived control
run's REAL frames and REAL clicks through the shipped state machine and reports
how many clicks it would actually have refused. An arm that fires zero times on
2,270 real actions is inert, however well it unit-tests.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOLVER = (REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference"
          / "inference" / "framework" / "solver.py")
TOOL_AGENT = (REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference"
              / "inference" / "agent" / "tool_agent.py")
CONTROL = REPO / "data" / "run_archive" / "corvid_rebrand_control"

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


def load_pieces(path: Path) -> dict:
    """Exec only the arm's self-contained names out of the generated solver."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"_grid_components", "_click_signature"}
    keep: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_DEADSIG_K" for t in node.targets
        ):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            keep.append(node)
    namespace: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


sys.path.insert(0, str(REPO / "tools"))
from rebrand_corvid import ACTIVE_ARMS, ALL_PATCHES  # noqa: E402

ARMED = "dead-signature" in ACTIVE_ARMS


def load_from_patches() -> dict:
    """Exec the helpers straight out of the patch definition.

    The arm is measured-and-parked (see rebrand_corvid.py), so the generated tree
    usually does NOT contain it. The logic is still worth testing on every run --
    a parked arm that quietly rots is worse than no arm -- so when it is not
    shipped the source comes from the patch text instead of the built file.
    """
    for arm, name, _relpath, anchor, replacement in ALL_PATCHES:
        if arm == "dead-signature" and name == "dead-signature-helpers":
            # The replacement ends by re-emitting the anchor -- a `def` line whose body
            # lives in the real file -- so it is not parseable on its own. Cut it off.
            body = replacement
            if body.endswith(anchor):
                body = body[: -len(anchor)]
            tree = ast.parse(body)
            keep = [
                node for node in tree.body
                if (isinstance(node, ast.FunctionDef)
                    and node.name in {"_grid_components", "_click_signature"})
                or (isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "_DEADSIG_K"
                            for t in node.targets))
            ]
            namespace: dict = {}
            exec(compile(ast.Module(body=keep, type_ignores=[]), "<patch>", "exec"), namespace)
            return namespace
    raise SystemExit("dead-signature-helpers is gone from ALL_PATCHES")


print(f"=== arm is {'ACTIVE' if ARMED else 'PARKED'} in ACTIVE_ARMS")
if ARMED:
    solver_text = SOLVER.read_text(encoding="utf-8")
    agent_text = TOOL_AGENT.read_text(encoding="utf-8")
    chk("_DEADSIG_K reached solver.py", "_DEADSIG_K = 2" in solver_text)
    chk("the veto runs before _execute_action",
        solver_text.index("deadsig_dead") < solver_text.index("payload = self._execute_action"))
    chk("the recorder runs after the append",
        solver_text.index("executed_payloads.append(payload)")
        < solver_text.index('deadsig_state["effective"].add'))
    chk("per-level store is lazy (no __init__ dependency)", "_deadsig_by_level" in solver_text)
    # motionchannel_inert_v18: the solver computed the field and _compact_action_result,
    # which rebuilds from a fixed whitelist, silently dropped it. 2h12m for a null result.
    chk("dead_click_classes is whitelisted in _compact_action_result",
        'compact["dead_click_classes"]' in agent_text)
    chk("the model is told why a batch stopped", "dead_click_class" in solver_text)
    pieces = load_pieces(SOLVER)
else:
    print("    (tree checks skipped; logic below is lifted from ALL_PATCHES)")
    pieces = load_from_patches()
K = pieces["_DEADSIG_K"]
sig = pieces["_click_signature"]
comps = pieces["_grid_components"]

print("\n=== structural signature")
# 8x8 of background 0, with two identical 2x2 red squares and one lone blue pixel.
grid = [[0] * 8 for _ in range(8)]
for r, c in ((1, 1), (1, 2), (2, 1), (2, 2)):
    grid[r][c] = 2
for r, c in ((5, 5), (5, 6), (6, 5), (6, 6)):
    grid[r][c] = 2
grid[0][7] = 3
grid = tuple(tuple(row) for row in grid)

a = sig(grid, 1, 1)
b = sig(grid, 5, 5)
lone = sig(grid, 0, 7)
chk("identical squares share one signature", a == b, f"{a} == {b}")
chk("signature carries (colour, size, is_rect)", a == (2, 4, 1), str(a))
chk("a different object gets a different signature", lone != a, f"{lone}")
# Reki's fourth field. Dropped deliberately: a twin count moves whenever any sibling
# appears or disappears, so the class is unstable across frames and never accumulates
# to K. On the archived runs that cost 3-6x the refusals -- see rebrand_corvid.py.
chk("signature has no twin count (it is unstable across frames)", len(a) == 3, str(a))
chk("clicking background yields no opinion", sig(grid, 4, 0) is None)
chk("out of bounds yields no opinion", sig(grid, 99, 99) is None)

# An L-tromino is not a rectangle; a 1x3 bar is.
grid2 = [[0] * 6 for _ in range(6)]
for r, c in ((1, 1), (2, 1), (2, 2)):
    grid2[r][c] = 4
for c in (4, 5):
    grid2[4][c] = 5
grid2 = tuple(tuple(row) for row in grid2)
chk("non-rectangular component flagged", sig(grid2, 1, 1)[2] == 0, str(sig(grid2, 1, 1)))
chk("rectangular component flagged", sig(grid2, 4, 4)[2] == 1, str(sig(grid2, 4, 4)))
chk("every non-background cell is owned", len(comps(grid2)) == 5, str(len(comps(grid2))))


def replay(observations):
    """The shipped state machine, as a function of (signature, worked) events.

    Mirrors dead-signature-record / dead-signature-veto exactly: protect on any
    success, count inert observations, refuse at _DEADSIG_K.
    """
    counts, dead, effective = {}, set(), set()
    refused = 0
    for signature, worked in observations:
        if signature is None:
            continue
        if signature in dead:
            refused += 1
            continue  # the veto: this click never happens
        if worked:
            effective.add(signature)
            counts.pop(signature, None)
            dead.discard(signature)
        elif signature not in effective:
            counts[signature] = counts.get(signature, 0) + 1
            if counts[signature] >= K:
                dead.add(signature)
    return refused, dead, effective


print("\n=== the state machine")
S, T = (1, 1, 1), (2, 2, 1)
refused, dead, _ = replay([(S, False)] * 5)
chk(f"inert {K} times then refused", refused == 5 - K and S in dead, f"refused {refused}")
refused, dead, eff = replay([(S, True)] + [(S, False)] * 20)
chk("a class that ever worked is protected forever",
    refused == 0 and S not in dead and S in eff)
refused, dead, _ = replay([(S, False), (S, False), (S, False), (T, False)])
chk("suppression does not leak to another class", T not in dead and S in dead)
refused, dead, eff = replay([(S, False)] * (K - 1) + [(S, True), (S, False)] * 6)
chk("a late success rescues a class about to die", S not in dead and S in eff)

print("\n=== does it fire on the archived control run's real clicks?")
events = sorted(CONTROL.glob("artifacts/*_events.jsonl"))
if not events:
    chk("control run artifacts present", False, f"none under {CONTROL}")
else:
    total_clicks = suppressed = games = 0
    per_game = []
    for path in events:
        rows = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") in ("initial", "action") and "board" in e:
                rows.append(e)
        if len(rows) < 2:
            continue
        games += 1
        observations = []
        clicks = 0
        for i in range(1, len(rows)):
            event = rows[i]
            display = str(event.get("action_display") or "")
            m = re.search(r"row=(\d+),\s*col=(\d+)", display)
            if not m:
                continue
            clicks += 1
            before = tuple(tuple(int(v) for v in row) for row in rows[i - 1]["board"])
            signature = sig(before, int(m.group(1)), int(m.group(2)))
            worked = bool(event.get("board_changed")) or bool(event.get("level_completed"))
            observations.append((signature, worked))
        refused, _, _ = replay(observations)
        total_clicks += clicks
        suppressed += refused
        if refused:
            per_game.append((path.name.split("_")[0], refused, clicks))

    share = 100.0 * suppressed / total_clicks if total_clicks else 0.0
    print(f"    {games} games, {total_clicks} real clicks, {suppressed} would be refused ({share:.1f}%)")
    for game, refused, clicks in sorted(per_game, key=lambda r: -r[1])[:8]:
        print(f"      {game:6} {refused:4}/{clicks:<4} refused")
    chk("the arm fires on real boards (not inert)", suppressed > 0, f"{suppressed} refusals")
    chk("it does not refuse nearly everything", share < 60.0, f"{share:.1f}% of clicks")

print(f"\n{ok} ok, {fail} failed")
sys.exit(1 if fail else 0)
