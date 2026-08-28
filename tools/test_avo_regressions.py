"""Regression guards for the two bugs that kept AVO's Tier 3 from ever working.

Run: `python tools/test_avo_regressions.py`. No pytest, no network, no LLM --
these are deterministic and take about a second, which is the point: both bugs
survived a full 25-game Kaggle run precisely because nothing cheap tested them.

Bug A -- `planner.diverged` compared raw grids while `verifier` masked the HUD
band, so a model the verifier scored at 100% diverged on the first timer tick.
On vc33, the one game that ever reached Tier 3, 18 of 18 plans were falsified.

Bug B -- Tier 3 re-verifies after executing a plan. That went through
`Lineage.consider`, which judged the *unedited* incumbent as a candidate,
rejected it against its own stale high-water mark, rolled the file back over
itself and told the agent "your last edit was rejected" when it made no edit.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.avo.lineage import Lineage
from agent.avo.loop import _divergence_note
from agent.avo.observation import HUD_BORDER, mask_hud
from agent.avo.planner import diverged
from agent.avo.supervisor import Supervisor
from agent.avo.verifier import Report, fingerprint, verify, verify_and_write
from agent.avo.workspace import Workspace

SIZE = 64
INTERIOR = (32, 32)
ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


def blank():
    return [[0] * SIZE for _ in range(SIZE)]


def board(interior=None, hud=None):
    """A board with an optional interior mark and an optional HUD-band mark."""
    g = blank()
    if interior is not None:
        g[INTERIOR[0]][INTERIOR[1]] = interior
    if hud is not None:
        g[0][0] = hud
    return g


# The model is exactly right about the interior and knows nothing about the
# clock -- which is the situation every real world model is in.
WORLD_MODEL = """
def init_state(grid):
    return [list(r) for r in grid]

def transition(state, action, x=None, y=None):
    g = [list(r) for r in state]
    g[32][32] = 5
    return g

def render(state):
    return state

def outcome(state):
    return "win" if state[32][32] == 5 else "progress"
"""


def make_workspace(root, transitions_hud_ticks=True):
    ev = root / "evidence"
    ev.mkdir(parents=True, exist_ok=True)
    before = board()
    after = board(interior=5, hud=7 if transitions_hud_ticks else None)
    frames = [{"grid": before}, {"grid": after}]
    ev.joinpath("frames.jsonl").write_text(
        "\n".join(json.dumps(f) for f in frames) + "\n", encoding="utf-8")
    trans = [{"i": 0, "before": 0, "after": 1, "action": "ACTION1",
              "x": None, "y": None, "board_changed": True}]
    ev.joinpath("transitions.jsonl").write_text(
        "\n".join(json.dumps(t) for t in trans) + "\n", encoding="utf-8")
    (root / "world_model.py").write_text(WORLD_MODEL, encoding="utf-8")
    return root


# --------------------------------------------------------------------------
print("=== Bug A: the divergence check must mask the HUD like the verifier does")

predicted = board(interior=5)               # what the model expects
actual_hud_tick = board(interior=5, hud=7)  # reality, plus one clock tick

chk("the two boards really do differ before masking",
    predicted != actual_hud_tick,
    "otherwise this test proves nothing")
chk("the difference is entirely inside the HUD band",
    mask_hud(predicted) == mask_hud(actual_hud_tick),
    f"border={HUD_BORDER}")
chk("diverged() returns False on a pure HUD tick",
    not diverged(predicted, actual_hud_tick),
    "this returned True before the fix, killing 18 of 18 plans")

# The check must still fire on a real disagreement, or the fix is worthless.
actual_real = board(interior=9, hud=7)
chk("diverged() still returns True on a real interior disagreement",
    diverged(predicted, actual_real))
chk("diverged() still returns False when the model declined to predict",
    not diverged(None, actual_real))
chk("diverged() still returns True on a shape mismatch",
    diverged([[0, 0]], actual_real))

tmp = Path(tempfile.mkdtemp(prefix="avo_reg_"))
try:
    ws = make_workspace(tmp / "ws")
    report = verify(ws)
    chk("verifier scores that same model 100% accurate",
        report.accuracy == 1.0 and report.coverage == 1.0,
        f"accuracy {report.accuracy:.2f} coverage {report.coverage:.2f} "
        f"fatal={report.fatal}")
    chk("verifier and planner now agree about the same model",
        (report.accuracy == 1.0) and not diverged(predicted, actual_hud_tick),
        "the whole bug was these two disagreeing")
    chk("the model is not flagged degenerate",
        not report.degenerate, str(report.degenerate))

    # ------------------------------------------------------------------
    print("\n=== Bug B: re-verifying without an edit is a measurement, not a verdict")

    lin = Lineage(ws)
    source = (ws / "world_model.py").read_text(encoding="utf-8")
    fp = fingerprint(source) or ""

    v1 = lin.consider(source, report, fp)
    chk("first working version commits", v1.committed, v1.reason)

    # Tier 3 executes a plan, records harder transitions, and re-verifies. The
    # source on disk is untouched.
    # accuracy/coverage are derived, so state the counts: 6 of 9 exact, all covered.
    harder = Report(transitions=9, covered=9, exact=6)
    v2 = lin.consider(source, harder, fp)

    chk("no new version is appended for an unedited re-verify",
        len(lin.versions) == 1, f"{len(lin.versions)} versions")
    chk("the incumbent is returned, not a rejection",
        v2.committed and v2.index == v1.index)
    chk("it is marked as a rescore", v2.rescored)
    chk("the incumbent's score is refreshed, not left stale",
        abs(v2.score - 6 / 9) < 1e-9, f"score {v2.score:.3f}")

    text = "\n".join(lin.report_lines(latest=v2))
    chk("the agent is NOT told its edit was rejected",
        "rejected and rolled back" not in text,
        "this is the message it was reacting to after making no edit")
    chk("the agent IS told the model was re-measured", "Re-measured" in text)

    # A genuinely worse edit must still be rejected -- the gate still works.
    worse_src = WORLD_MODEL.replace("g[32][32] = 5", "g[32][32] = 1")
    worse = Report(transitions=9, covered=9, exact=0)
    v3 = lin.consider(worse_src, worse, fingerprint(worse_src) or "")
    chk("a real worse edit is still rejected", not v3.committed, v3.reason)
    chk("...and rolls back to the incumbent",
        lin.rollback(ws / "world_model.py")
        and (ws / "world_model.py").read_text(encoding="utf-8") == source)

    # ------------------------------------------------------------------
    print("\n=== Repeat detection: resubmitting the same rejected source")

    before_n = len(lin.versions)
    for _ in range(2):
        vr = lin.consider(worse_src, worse, fingerprint(worse_src) or "")
    chk("repeats are counted in place, not appended as duplicates",
        len(lin.versions) == before_n, f"{len(lin.versions)} vs {before_n}")
    chk("the repeat counter advances", vr.repeats == 2, f"repeats={vr.repeats}")
    text = "\n".join(lin.report_lines(latest=vr))
    chk("the agent is told it is looping", "submitted this same code 3 times" in text)
    chk("...and told what to do instead of 'change something different'",
        "print what your `transition` returns" in text)

    # ------------------------------------------------------------------
    print("\n=== verify_and_write end to end (the path loop.py actually calls)")

    ws2 = make_workspace(tmp / "ws2")
    lin2 = Lineage(ws2)
    src2 = (ws2 / "world_model.py").read_text(encoding="utf-8")
    lin2.consider(src2, verify(ws2), fingerprint(src2) or "")
    verify_and_write(ws2, lineage=lin2)          # the Tier-3 re-score
    body = (ws2 / "report.md").read_text(encoding="utf-8")
    chk("report.md carries no phantom rejection",
        "rejected and rolled back" not in body)
    chk("world_model.py is untouched by the re-score",
        (ws2 / "world_model.py").read_text(encoding="utf-8") == src2)

    # ------------------------------------------------------------------
    print("\n=== Divergence must reach the agent, not just the run artifacts")

    step = {"action": "ACTION6", "x": 12, "y": 30}
    note = _divergence_note(2, 9, step, board(interior=5), board(interior=9))
    text = "\n".join(note)
    chk("the note names the step and the action",
        "step 3" in text and "ACTION6(12,30)" in text, text[:120])
    chk("the note says what differed", "Predicted board vs" in text)
    chk("the note masks the HUD, so a clock tick is not reported as the cause",
        "HUD masked" in text)

    blind = "\n".join(_divergence_note(0, 4, step, None, board()))
    chk("a declined prediction is described as such", "declined to predict" in blind)
    refused = "\n".join(_divergence_note(0, 4, step, None, None, rejected="bad coords"))
    chk("a refused action is described as such",
        "environment refused" in refused and "bad coords" in refused)

    ws3 = make_workspace(tmp / "ws3")
    verify_and_write(ws3, notes=note)
    body3 = (ws3 / "report.md").read_text(encoding="utf-8")
    chk("report.md carries the divergence", "## Your plan diverged" in body3)

    # ------------------------------------------------------------------
    print("\n=== The seeded workspace must run under the isolated probe")

    seeded = Workspace(tmp / "seed", "test-game")
    (seeded.root / "evidence").mkdir(parents=True, exist_ok=True)
    shutil.copy(tmp / "ws" / "evidence" / "frames.jsonl", seeded.root / "evidence")
    shutil.copy(tmp / "ws" / "evidence" / "transitions.jsonl", seeded.root / "evidence")
    seed_report = verify(seeded.root)
    chk("the seed world model is not fatal",
        not seed_report.fatal,
        f"{seed_report.fatal} -- the seed imports wmlib, and the probe runs "
        f"python -I; if that import fails every game starts broken")
    chk("the seed declines rather than guessing",
        seed_report.coverage == 0.0 and not seed_report.degenerate)

    # The physics primitives must be reachable the way the seed advertises them.
    (seeded.root / "world_model.py").write_text(
        "import wmlib\n"
        "def init_state(grid):\n    return [list(r) for r in grid]\n"
        "def transition(state, action, x=None, y=None):\n"
        "    return wmlib.paint(state, [(32, 32)], 5)\n"
        "def render(state):\n    return state\n"
        "def outcome(state):\n"
        "    return 'win' if state[32][32] == 5 else 'progress'\n",
        encoding="utf-8")
    phys = verify(seeded.root)
    chk("a model built from wmlib physics verifies",
        not phys.fatal and phys.accuracy == 1.0,
        f"fatal={phys.fatal} accuracy={phys.accuracy:.2f} errors={phys.errors}")
    chk("...and is recognised as goal-directed",
        phys.goal_directed,
        "outcome() discriminating is the whole Tier-3 gate")

    # ------------------------------------------------------------------
    print("\n=== Failures must say where, not just what")

    (seeded.root / "world_model.py").write_text(
        "def init_state(grid):\n    return [list(r) for r in grid]\n"
        "def transition(state, action, x=None, y=None):\n"
        "    return state[999][0]\n"
        "def render(state):\n    return state\n",
        encoding="utf-8")
    boom = verify(seeded.root)
    chk("the raising transition is identified",
        boom.first_error and boom.first_error["transition"] == 0, str(boom.first_error)[:80])
    chk("a real traceback is captured",
        boom.first_error and "line" in boom.first_error["traceback"])
    body = boom.to_markdown()
    chk("report.md shows the traceback", "IndexError" in body and "```" in body)

    (seeded.root / "world_model.py").write_text(
        "import numpy\ndef transition(state, action, x=None, y=None):\n    return None\n",
        encoding="utf-8")
    np_report = verify(seeded.root)
    chk("an unavailable import is diagnosed, not left a mystery",
        np_report.fatal and "standard library" in np_report.fatal,
        str(np_report.fatal)[:100])
    chk("...and the fatal renders as readable markdown",
        "did not run" in np_report.to_markdown())

    sup = Supervisor()
    chk("no divergence, no line", sup.directive() is None)
    sup.note_divergence(2, 9, "ACTION6")
    d1 = sup.directive() or ""
    chk("the next prompt is told the plan diverged",
        "stopped matching it at step 3" in d1, d1[:120])
    chk("...and pointed at the evidence", "report.md" in d1)
    chk("it is delivered once, not every turn afterwards", sup.directive() is None)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
