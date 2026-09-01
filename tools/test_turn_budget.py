"""Does a segment now spend its budget on inspection only, and play for free?

Run: `python tools/test_turn_budget.py`. Uses the stub server, no GPU, no LLM.

The 2026-08-27 Kaggle run handed the model a 25-action segment budget and got
**1.24 actions** out of it, because `MAX_TURNS_PER_SEGMENT` charged a `play.py`
call exactly like a `cat`. The zero-token classical fallback then took 75% of
every action in the run. This asserts the meter counts the right thing.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "kaggle_submission_avo"))

from _stub_server import StubServer, message, tool_call
from agent.avo.model_vllm import _is_play, VLLMSession

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


print("=== _is_play must catch invocations and only invocations")
for cmd in ("python play.py ACTION3",
            "python3 play.py ACTION6 12 30",
            "py play.py RESET",
            "cd /w && python ./play.py ACTION1"):
    chk(f"acts: {cmd}", _is_play(cmd))
for cmd in ("cat play.py",
            "grep ACTION play.py",
            "cat board.txt",
            "python -c \"import wmlib\"",
            "ls",
            "python replay.py ACTION1"):
    chk(f"inspects: {cmd}", not _is_play(cmd))


print("\n=== the budget must meter inspection, not action")


def run_session(script, budget=3, workspace=None):
    """Drive a session through a fixed list of shell commands."""
    calls = []

    def responder(n, messages):
        if n < len(script):
            calls.append(script[n])
            return message("working", [tool_call(script[n], f"c{n}")])
        return message("done")

    with StubServer(responder) as stub:
        ws = workspace or REPO
        s = VLLMSession(workspace_root=ws, model="stub", base_url=stub.base_url,
                        max_turns=budget)
        result = s.run("go", timeout_s=60)
    return result, calls


# Nine inspections against a budget of 3: the loop must stop after 3.
result, calls = run_session(["cat board.txt"] * 9, budget=3)
chk("pure inspection stops at the budget",
    len(calls) == 3, f"{len(calls)} calls, turns={result.num_turns}")

# Nine plays against the same budget: none are charged, so the model runs on
# until the script stops asking. This is the behaviour that was missing.
result, calls = run_session(["python play.py ACTION1"] * 9, budget=3)
chk("playing does not consume the inspection budget",
    len(calls) == 9, f"{len(calls)} calls -- was 3 before the fix")

# Mixed: 3 inspections are allowed, plays in between are free.
script = ["cat board.txt", "python play.py ACTION1", "python play.py ACTION2",
          "cat actions.txt", "python play.py ACTION3", "cat report.md",
          "python play.py ACTION4", "cat board.txt", "python play.py ACTION5"]
result, calls = run_session(script, budget=3)
inspected = sum(1 for c in calls if not _is_play(c))
played = sum(1 for c in calls if _is_play(c))
chk("a mixed segment spends exactly its inspection budget",
    inspected == 3, f"inspected={inspected}")
# The segment ends on the 3rd inspection, as it should -- but it got the plays
# in between for nothing, so it did 6 calls where the old meter allowed 3.
chk("...and gets its plays for free alongside",
    played == 3 and len(calls) == 6,
    f"played={played} total={len(calls)} (the old meter stopped this segment at 3 calls)")

# The hard cap must still bound a model that only ever plays.
result, calls = run_session(["python play.py ACTION1"] * 500, budget=3)
chk("the hard cap bounds a segment that never inspects",
    len(calls) <= 12, f"{len(calls)} calls, cap is budget*4=12")
chk("the session still reports ok", result.ok, str(result.error))

print("\n=== a refused connection must be retried, not fatal")

import urllib.error
from agent.avo import model_vllm as MV

real_urlopen = MV.urllib.request.urlopen
state = {"fails": 2}


def flaky(request, timeout=None):
    """Refuse the first `fails` attempts the way a loaded server does."""
    if state["fails"] > 0:
        state["fails"] -= 1
        raise urllib.error.URLError("[WinError 10061] connection refused")
    return real_urlopen(request, timeout=timeout)


def responder(n, messages):
    return message("done")


with StubServer(responder) as stub:
    MV.urllib.request.urlopen = flaky
    try:
        s = MV.VLLMSession(workspace_root=REPO, model="stub",
                           base_url=stub.base_url, max_turns=2)
        res = s.run("go", timeout_s=30)
        chk("a transient refusal is survived", res.ok, str(res.error))
        chk("the retries are counted", s.retries == 2, f"retries={s.retries}")
    finally:
        MV.urllib.request.urlopen = real_urlopen

# Permanent refusal must still surface as an error rather than hanging.
state["fails"] = 99
with StubServer(responder) as stub:
    MV.urllib.request.urlopen = flaky
    try:
        s = MV.VLLMSession(workspace_root=REPO, model="stub",
                           base_url=stub.base_url, max_turns=2)
        res = s.run("go", timeout_s=15)
        chk("a permanent refusal ends the segment with an error",
            not res.ok and res.error, str(res.error)[:70])
    finally:
        MV.urllib.request.urlopen = real_urlopen

chk("an HTTP error is not retried",
    "HTTPError" in Path(MV.__file__).read_text(encoding="utf-8").split(
        "for attempt in range")[1].split("except (")[0],
    "a server that answers 400 must fail immediately, not spend the budget twice")

print("\n=== the model must be told the rule -- and the rule now has two modes")
from agent.avo.model_vllm import (SHELL_CLAUSE_METERED, SHELL_CLAUSE_UNMETERED,
                                  system_prompt)

chk("the unmetered prompt says play.py is free",
    "free" in SHELL_CLAUSE_UNMETERED and "play.py" in SHELL_CLAUSE_UNMETERED)
chk("the unmetered prompt says only inspection is rationed",
    "inspection" in SHELL_CLAUSE_UNMETERED.lower())

# A harness that meters actions while the prompt promises they are unmetered is
# telling the agent something the loop then silently overrules.
chk("the metered prompt states one action per turn",
    "One action per turn" in SHELL_CLAUSE_METERED)
chk("...and that queued commands are refused", "refused" in SHELL_CLAUSE_METERED)
chk("the metered prompt does NOT say play never ends the turn",
    "never ends the segment" not in SHELL_CLAUSE_METERED)
chk("the unmetered prompt does NOT claim one action per turn",
    "One action per turn" not in SHELL_CLAUSE_UNMETERED)

# The tool-driving paragraph is shared; an earlier split dropped it from one side.
for metered in (True, False):
    p = system_prompt(world_model=False, meter_actions=metered)
    chk(f"meter_actions={metered}: the shell tail survives", "`shell` tool" in p)
    chk(f"meter_actions={metered}: no unfilled placeholder", "{" not in p)

print("\n=== which command in a turn is the action")
from agent.avo.model_vllm import _first_play_index

def cmds(*strings):
    return [({"id": f"c{i}"}, s) for i, s in enumerate(strings)]

chk("no play -> None", _first_play_index(cmds("cat board.txt", "ls")) is None)
chk("finds the only play", _first_play_index(cmds("python play.py ACTION1")) == 0)
chk("finds the FIRST of several",
    _first_play_index(cmds("cat board.txt", "python play.py ACTION1",
                           "python play.py ACTION2")) == 1)
# The regex must not treat a mention of play.py as an invocation, or an
# inspection turn would be misread as an action and truncated.
chk("`cat play.py` is not an action", _first_play_index(cmds("cat play.py")) is None)
chk("`grep ACTION play.py` is not an action",
    _first_play_index(cmds("grep ACTION play.py")) is None)
chk("`python3 play.py` counts", _first_play_index(cmds("python3 play.py ACTION6 1 2")) == 0)
chk("`./play.py` form counts", _first_play_index(cmds("python ./play.py RESET")) == 0)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
