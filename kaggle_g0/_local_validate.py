"""Run the G0 notebook's own play cell locally, against the stub server and the harness's real sandbox.

    python kaggle_g0/_local_validate.py [--states data/g0/states.jsonl] [--n 3]

What it proves before any GPU time: the cell's code (taken verbatim from the built notebook) turns each
state into a harness request, answers python tool calls with `run_sandboxed_python` against the state's
runtime, stops at the first committed `action(...)` without executing it, and writes episodes that
`tools/g0_score.py` can score. The stub's model inspects once, then commits RIGHT -- so every episode must
take exactly 2 turns and commit, the inspect turn's tool output must reach the model, and a teacher's
context must reach it too.

Untested here, and only testable on the GPU: vLLM, the weights, and what Qwen actually answers.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "kaggle_submission_avo"), str(REPO / "tools"), str(REPO)]

from _stub_server import StubServer, message, python_call as tool_call  # noqa: E402

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    ok, fail = ok + bool(cond), fail + (not cond)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", type=Path, default=REPO / "data" / "g0" / "states.jsonl")
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    nb = json.loads((HERE / "arc3-g0-gap.ipynb").read_text(encoding="utf-8"))
    cell = "".join(nb["cells"][-1]["source"])
    chk("the play cell is the G0 cell", "run_sandboxed_python" in cell and "record_and_stop" in cell)

    work = Path(tempfile.mkdtemp(prefix="g0_validate_"))
    states = [json.loads(line) for line in args.states.open(encoding="utf-8")][: args.n]
    inputs = work / "input"
    inputs.mkdir()
    (inputs / "states.jsonl").write_text("".join(json.dumps(s) + "\n" for s in states), encoding="utf-8")

    def script(n, messages):
        # Turn 1 inspects; once a tool result is in the conversation, commit RIGHT.
        if messages and messages[-1].get("role") == "tool":
            return message("", [tool_call("action(['RIGHT'])", call_id=f"c{n}")])
        return message("", [tool_call("print(current_frame.step, len(history), valid_actions)", call_id=f"c{n}")])

    with StubServer(script) as stub:
        os.environ["LOCAL_ANALYZER_BASE_URL"] = stub.base_url
        code = (cell.replace('Path("/kaggle/input")', f"Path({str(inputs)!r})")
                    .replace('Path("/kaggle/working/g0_episodes.jsonl")', f"Path({str(work / 'episodes.jsonl')!r})"))
        chk("the cell's paths were redirected",
            repr(str(inputs)) in code and repr(str(work / "episodes.jsonl")) in code
            and "/kaggle/input" not in code)
        namespace = {"BUNDLE_DIR": REPO / "notebooks" / "corvid-source", "__name__": "__main__"}
        exec(compile(code, "g0 cell", "exec"), namespace)                     # noqa: S102
        requests = stub.requests

    episodes = [json.loads(line) for line in (work / "episodes.jsonl").open(encoding="utf-8")]
    expected = sum(2 + sum(1 for c in ("c1", "c2", "c3") if s["contexts"].get(c)) for s in states)
    chk("every job produced an episode", len(episodes) == expected, f"{len(episodes)} of {expected}")
    chk("no episode errored", not any("error" in e for e in episodes),
        str([e.get("error") for e in episodes if "error" in e][:2]))
    chk("every episode committed RIGHT", all(e["actions"] == [{"action": "RIGHT"}] for e in episodes),
        str({json.dumps(e["actions"]) for e in episodes}))
    chk("...on its second turn, after one inspect", all(e["turns"] == 2 for e in episodes))
    tool_msgs = [m for r in requests for m in r["messages"] if m.get("role") == "tool"]
    chk("the sandbox's inspect output reached the model",
        tool_msgs and all("stdout" in json.loads(m["content"]) for m in tool_msgs),
        tool_msgs[0]["content"][:120] if tool_msgs else "none")
    chk("a teacher's context reached the model",
        any("Privileged hindsight" in json.dumps(r["messages"][-1]) or
            any("Privileged hindsight" in json.dumps(m) for m in r["messages"]) for r in requests))
    chk("images were restored as PNG data URLs",
        any("data:image/png;base64," in json.dumps(r["messages"]) for r in requests))
    chk("the harness's tool schema was sent", all(r.get("tools") for r in requests))

    import g0_score
    result = g0_score.report(states, episodes)
    chk("the scorer scored every episode", result is not None)
    shutil.rmtree(work, ignore_errors=True)
    print(f"\n{ok} passed, {fail} failed")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
