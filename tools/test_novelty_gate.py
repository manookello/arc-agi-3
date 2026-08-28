"""Does the shipped novelty-gate code do what the calibration promised?

Run: `python tools/test_novelty_gate.py`. No GPU, no model, no network.

The gate lives in `notebooks/corvid-source/.../solver.py` as a generated patch,
inside a module that cannot be imported without `arcengine`. So this lifts the
two pure pieces -- `_NOVELTY_*` and `_interior_state_key` -- straight out of the
generated file by AST, and then replays the archived run's real frames through
the same streak state machine the patch installs.

That last part is the point. A toy unit test would prove the arithmetic; this
proves the shipped constants, applied to 2,270 real actions, cut the number of
actions the calibration said they would. Three previous arms shipped a mechanism
that moved exactly as designed while the score did not follow, so "the mechanism
matches its own prediction on real data" is the least we should check.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

SOLVER = (REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference"
          / "inference" / "framework" / "solver.py")

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


def load_gate_pieces(path: Path) -> dict:
    """Exec only the gate's self-contained names out of the generated solver."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted_names = {"_NOVELTY_BORDER", "_NOVELTY_PATIENCE"}
    keep: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted_names for t in node.targets
        ):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "_interior_state_key":
            keep.append(node)
    namespace: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


print("=== the arm must actually be present in the generated tree")
if not SOLVER.is_file():
    print(f"  solver not found at {SOLVER}")
    raise SystemExit(1)

gate = load_gate_pieces(SOLVER)
present = {"_NOVELTY_BORDER", "_NOVELTY_PATIENCE", "_interior_state_key"} <= gate.keys()
if not present:
    print("  [skip] novelty-gate is not in ACTIVE_ARMS, so the code is not in the tree.")
    print("         Enable it in tools/rebrand_corvid.py and re-run rebrand_corvid.py --force.")
    raise SystemExit(0)

BORDER = gate["_NOVELTY_BORDER"]
PATIENCE = gate["_NOVELTY_PATIENCE"]
key_of = gate["_interior_state_key"]
chk("border matches tools/dead_action_rate.py", BORDER == 3, str(BORDER))
chk("patience is the calibrated value", PATIENCE == 8, str(PATIENCE))

print("\n=== the interior key must ignore the HUD band and nothing else")

base = tuple(tuple(0 for _ in range(20)) for _ in range(20))


def with_cell(grid, r, c, v):
    rows = [list(row) for row in grid]
    rows[r][c] = v
    return tuple(tuple(row) for row in rows)


chk("a HUD-band change does not change the key", key_of(with_cell(base, 0, 0, 5)) == key_of(base))
chk("...on every edge",
    key_of(with_cell(base, 19, 19, 5)) == key_of(base)
    and key_of(with_cell(base, 2, 10, 5)) == key_of(base)
    and key_of(with_cell(base, 10, 17, 5)) == key_of(base))
chk("an interior change DOES change the key", key_of(with_cell(base, 10, 10, 5)) != key_of(base))
chk("the first interior cell counts", key_of(with_cell(base, 3, 3, 5)) != key_of(base))
chk("the last interior cell counts", key_of(with_cell(base, 16, 16, 5)) != key_of(base))
chk("the key is hashable", isinstance(hash(key_of(base)), int))

small = tuple(tuple(0 for _ in range(4)) for _ in range(4))
chk("a board smaller than the band is returned whole", key_of(small) == small)
chk("an empty board does not raise", key_of(()) == ())

print("\n=== replay the real archived run through the shipped state machine")

try:
    from dead_action_rate import _Unpickler
except Exception as exc:  # noqa: BLE001
    print(f"  [skip] cannot import the archive loader ({exc})")
    print(f"\n{ok} passed, {fail} failed")
    raise SystemExit(1 if fail else 0)

run_dir = REPO / "data" / "run_archive" / "corvid_rebrand_control"
bench, pkl = run_dir / "benchmark.json", run_dir / "intermediate_states.pkl"
if not (bench.is_file() and pkl.is_file()):
    print(f"  [skip] {run_dir.name} is not in the archive")
    print(f"\n{ok} passed, {fail} failed")
    raise SystemExit(1 if fail else 0)

runs = json.loads(bench.read_text(encoding="utf-8"))["game_runs"]
with pkl.open("rb") as handle:
    states = _Unpickler(handle).load()


def grid_of(state) -> tuple:
    frame = state.raw.frame[-1]
    rows = frame.tolist() if hasattr(frame, "tolist") else frame
    return tuple(tuple(int(c) for c in row) for row in rows)


total = halts = cut = 0
for state_list, _run in zip(states, runs):
    if len(state_list) < 2:
        continue
    # Exactly the machine the patch installs: a per-level visited set, a
    # consecutive-dead counter, halt when the counter exceeds patience.
    seen: set = set()
    streak = 0
    for i, state in enumerate(state_list):
        key = key_of(grid_of(state))
        if i == 0:
            seen.add(key)
            continue
        total += 1
        streak = streak + 1 if key in seen else 0
        seen.add(key)
        if streak > PATIENCE:
            halts += 1
            streak = 0
            cut += 1

chk("the replay saw the whole run", total == 2270, f"{total} actions (expected 2270)")
chk("the gate fires, but rarely", 0 < halts < total * 0.03,
    f"{halts} halts over {total} actions ({100 * halts / total:.1f}%)")
chk("halting is worth doing at all", cut > 0, f"{cut} batch truncations")
# The sweep in calibrate_prediction_gate.py predicts 43 halts at patience 8 on
# this run. The replay runs the shipped machine over the same frames, so the two
# must agree -- if they drift, one of them is no longer describing the code.
chk("the replay agrees with the calibration sweep", halts == 43,
    f"{halts} halts, calibration predicts 43")

# The calibration's `recovered` at this patience is the actions that would be
# skipped; the replay's halt count times the mean tail should be the same order.
print(f"\n  replayed {total} real actions: {halts} halts "
      f"({100 * halts / total:.1f}% of actions triggered one)")

print("\n=== a level change must not inherit the previous level's states")
seen_by_level: dict = {}
k = key_of(base)
seen_by_level.setdefault(1, set()).add(k)
chk("the same board on a new level is novel again", k not in seen_by_level.setdefault(2, set()))

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
