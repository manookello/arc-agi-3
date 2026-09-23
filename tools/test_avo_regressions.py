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

Since 2026-09-23, also integration guards (real offline game, real play.py RPC, the
stub server; ~20 s): Tier 2 halting, the two avo_tier2_v1 fixes (reply cap, a
timeout must not end the game), HUD-only diff flags, and playbook distillation.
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

# ==========================================================================
# Integration guards, 2026-09-23: a real offline game, the real play.py RPC and the
# scripted stub server. Slower (~20 s) but still no network and no LLM.
# ==========================================================================
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "kaggle_submission_avo"))

import arc_agi  # noqa: E402

from _stub_server import StubServer, message, tool_call  # noqa: E402
from agent.avo import loop, model_vllm, verifier  # noqa: E402
from agent.avo.context import build_seed_prompt  # noqa: E402
from agent.avo.env import ArcEnvAdapter  # noqa: E402
from agent.avo.model_claude import SessionResult  # noqa: E402
from agent.avo.observation import HUD_ONLY_NOTE, change_report  # noqa: E402
from agent.avo.workspace import _WORKING_SEED  # noqa: E402

ARCADE = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                        environments_dir=str(REPO / "data" / "environment_files"))
GAME = "ls20"
IDENTITY = ("def init_state(grid):\n    return [list(r) for r in grid]\n"
            "def transition(state, action, x=None, y=None):\n    return state\n"
            "def render(state):\n    return state\n")
tmp2 = Path(tempfile.mkdtemp(prefix="avo_int_"))


class ScriptedSession:
    """Drives play.py from a fixed script; "EDIT" re-saves world_model.py."""

    def __init__(self, root, script):
        self.root, self.script, self.log, self.total_tokens = root, script, [], 0

    def run(self, prompt, timeout_s=0, should_stop=None, **_):
        for step in self.script:
            if step == "EDIT":
                time.sleep(0.05)
                wm = self.root / "world_model.py"
                wm.write_text(wm.read_text() + "\n# revised\n")
                os.utime(wm, None)
                continue
            proc = subprocess.run([sys.executable, "play.py", *step.split()], cwd=self.root,
                                  capture_output=True, text=True)
            self.log.append((step, proc.returncode, proc.stdout))
        return SessionResult(ok=True, num_turns=1)


def sortie_segment(name, script, **cfg):
    env = ArcEnvAdapter(ARCADE, GAME, seed=0)
    ws = Workspace(tmp2 / name, GAME, world_model=True)
    ws.world_model.write_text(IDENTITY)
    obs = env.observe()
    ws.record_frame(obs)
    ws.publish(obs)
    result = loop.AvoResult(game_id=GAME)
    session = ScriptedSession(ws.root, script)
    seg, _ = loop._run_play_segment(
        env=env, workspace=ws, session=session, supervisor=None,
        config=loop.AvoConfig(backend="claude", shadow_planner=False, **cfg), prompt="",
        segment_index=0, budget=50, directive=None, result=result, verbose=False,
        started=time.time(), report_in=Report(transitions=20, covered=20, exact=20))
    return env, result, seg, session.log


def stub_game(script, patch_chat=None, **cfg):
    with StubServer(script) as stub:
        config = loop.AvoConfig(backend="vllm", base_url=stub.base_url, model="stub",
                                vision=False, shadow_planner=False, planner=False,
                                max_actions=6, fallback_actions=1, **cfg)
        original = model_vllm.VLLMSession._chat
        if patch_chat:
            model_vllm.VLLMSession._chat = patch_chat(original)
        try:
            r = loop.play_game_avo(ARCADE, GAME, tmp2 / f"g{time.time_ns()}", config, verbose=False)
        finally:
            model_vllm.VLLMSession._chat = original
        return r, stub


def model_actions(r):
    return sum(n for tier, n in r.actions_by_tier.items() if tier >= 1)


try:
    # ------------------------------------------------------------------
    print("\n=== Tier 2: a live action the world model got wrong halts play")

    # An identity model is flagged degenerate once evidence holds a change it missed,
    # so it never earns trust honestly; force 2 until a re-score says degenerate.
    real_trust = verifier.Report.trust
    verifier.Report.trust = lambda self: 1 if (self.degenerate or self.fatal) else 2
    try:
        env, r, seg, log = sortie_segment("t2_edit", ["ACTION1", "ACTION2", "ACTION2", "EDIT", "ACTION3"])
        chk("the first falsifying action halts, with the diff", "HALT" in log[0][2])
        chk("further actions are refused, unscored",
            [c for _, c, _ in log[1:3]] == [1, 1] and env.action_count == 2,
            f"{env.action_count} actions")
        chk("an edit lifts the halt", r.sortie_lifted_by_edit == 1 and log[3][1] == 0)
        chk("the segment records tier 2 and where it diverged",
            seg.tier == 2 and seg.diverged_at == 1, f"tier={seg.tier} at={seg.diverged_at}")

        env, r, seg, log = sortie_segment("t2_grace", ["ACTION1", "ACTION2", "ACTION2", "ACTION2", "ACTION3"])
        chk("grace lifts the halt after 2 refusals", r.sortie_lifted_by_grace == 1 and r.sortie_refusals == 2)
        chk("the halt re-scores trust: a degenerate model is not held to again",
            r.sortie_halts == 1 and r.sortie_checks == 1,
            f"halts={r.sortie_halts} checks={r.sortie_checks} (was 2/2 before the re-score)")

        env, r, seg, log = sortie_segment("t2_off", ["ACTION1", "ACTION2", "ACTION3"], sortie=False)
        chk("sortie=False is Tier 1 exactly",
            env.action_count == 3 and r.sortie_checks == 0 and r.actions_by_tier == {1: 3})
    finally:
        verifier.Report.trust = real_trust

    # ------------------------------------------------------------------
    print("\n=== avo_tier2_v1: a long reply must not end the segment, a timeout not the game")

    def truncating(n, messages):
        if n == 0:
            return {**message(""), "_finish_reason": "length"}
        return message("", [tool_call("python play.py ACTION1")]) if n == 1 else message("done")

    r, stub = stub_game(truncating, max_segments=1)
    chk("max_tokens is sent", stub.requests[0].get("max_tokens") == model_vllm.MAX_REPLY_TOKENS,
        str(stub.requests[0].get("max_tokens")))
    chk("a truncated reply is answered with a nudge",
        any("length limit" in str(m.get("content")) for m in stub.requests[1]["messages"]))
    chk("...and the model then acts", model_actions(r) == 1 and r.reply_truncations == 1)

    def acts(n, messages):
        return message("", [tool_call("python play.py ACTION2")]) if n % 2 == 0 else message("done")

    def first_call_times_out(original):
        calls = {"n": 0}

        def chat(self, timeout_s, thinking=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("no time left to reach the model after 1 attempts")
            return original(self, timeout_s, thinking)
        return chat

    r, stub = stub_game(acts, patch_chat=first_call_times_out, max_segments=4)
    chk("a segment timeout does not end the game",
        not (r.error or "").startswith("TimeoutError") and r.segment_timeouts == 1, str(r.error))
    chk("...and the model plays afterwards", model_actions(r) >= 1, str(r.actions_by_tier))

    # ------------------------------------------------------------------
    print("\n=== G1: HUD-only changes are flagged in what the agent reads, never masked")

    text, hud = change_report(board(interior=5), board(interior=5, hud=7))
    chk("a HUD-only change is flagged", hud and text.startswith(HUD_ONLY_NOTE))
    chk("...and its cells are still listed", "cells changed" in text)
    chk("an interior change is not flagged", not change_report(board(), board(interior=5))[1])
    chk("no change is not flagged", not change_report(board(), board())[1])
    chk("hud_note=False turns it off", not change_report(board(), board(hud=7), hud_note=False)[1])

    # ------------------------------------------------------------------
    print("\n=== G2: distil the playbook before compacting, reseed with both halves")

    obs = ArcEnvAdapter(ARCADE, GAME, seed=0).observe()
    seeded = build_seed_prompt(obs, first=False, working="# WORKING\nplan: try ACTION3")
    chk("the reseed prompt carries WORKING.md", "## WORKING.md" in seeded and "try ACTION3" in seeded)
    chk("...but not the empty seed",
        "## WORKING.md" not in build_seed_prompt(obs, first=False, working=_WORKING_SEED))

    write_working = (r'''python -c "open('WORKING.md','w').write('# WORKING\nplan: try ACTION3\n'''
                     r'''ruled out: ACTION1 does nothing\n')"''')

    def inflating(n, messages):
        if messages and messages[-1].get("content") == model_vllm.DISTILL_PROMPT:
            return message("", [tool_call(write_working)])
        return message("", [tool_call("python -c \"print('x' * 5000)\"")])

    root = tmp2 / "g2"
    root.mkdir(parents=True)
    with StubServer(inflating) as stub:
        session = model_vllm.VLLMSession(root, model="stub", base_url=stub.base_url,
                                         system_prompt="sys", context_window=8000, distill=True)
        result = session.run("start", timeout_s=120, max_turns=4,
                             reseed=lambda: "RESEED\n" + (root / "WORKING.md").read_text())
    asked = [i for i, req in enumerate(stub.requests)
             if req["messages"][-1].get("content") == model_vllm.DISTILL_PROMPT]
    chk("the distil request is sent once, before any compaction",
        len(asked) == 1 and session.distillations == 1, f"asked at {asked}")
    after = stub.requests[asked[0] + 1]["messages"] if asked else []
    chk("the next request is a reseed", len(after) == 2 and session.compactions == 1,
        f"{len(after)} messages, {session.compactions} compactions")
    chk("the reseed carries what the agent just wrote",
        any("ruled out" in str(m.get("content")) for m in after))
    chk("the distil turn cost no inspection",
        result.num_turns == 5, f"{result.num_turns} turns for a 4-inspection budget")
finally:
    shutil.rmtree(tmp2, ignore_errors=True)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
