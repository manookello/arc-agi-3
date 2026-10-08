"""Run G0-F's play cell locally, against a stub server and the arm's REAL patched sandbox, then score it.

    python kaggle_g0f/_local_validate.py [--states data/g0f/states.jsonl] [--n 2]

Proves before any GPU time:
  - the cell (taken from the built notebook) sends each state's logged harness request -- images, retained
    reasoning, tools, chat kwargs -- and appends a teacher's context to the last user turn only;
  - python tool calls run in the patched Franzen sandbox against the state's runtime (current_frame, history),
    tool output goes back as the harness formats it, and the first `action(...)` is recorded, not executed;
  - tools/g0_score.py scores the episodes against the states (engine replay of the prefix + the move);
  - every state's runtime current frame equals its engine replay.
Untested here: SGLang, the weights, and what Flash-Next answers.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SANDBOX_SRC = (REPO / "kaggle_submission_franzen" / "_validate_scratch" / "franzen-solvedmem-truth-sched-rerun"
               / "kaggle" / "share" / "src" / "ARC3-Inference")
sys.path[:0] = [str(SANDBOX_SRC), str(REPO / "kaggle_submission_avo"), str(REPO / "tools"),
                str(REPO / "kaggle_submission_franzen"), str(HERE), str(REPO)]

from _stub_server import StubServer, message, python_call  # noqa: E402

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    ok, fail = ok + bool(cond), fail + (not cond)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", type=Path, default=REPO / "data" / "g0f" / "states.jsonl")
    parser.add_argument("--n", type=int, default=2)
    args = parser.parse_args()
    chk("the patched Franzen sandbox tree exists (run kaggle_submission_franzen/_local_validate.py once)",
        (SANDBOX_SRC / "inference" / "agent" / "python_tool_sandbox.py").is_file(), str(SANDBOX_SRC))

    import importlib.util
    spec = importlib.util.spec_from_file_location("g0f_build_notebook", HERE / "build_notebook.py")
    g0nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g0nb)      # its own `import build_notebook` is kaggle_submission_franzen's
    nb, meta = g0nb.build()
    cell = "".join(nb["cells"][-1]["source"])
    chk("the last cell is the G0-F cell", "run_sandboxed_python" in cell and "record_and_stop" in cell)
    chk("cells end at the SGLang launcher, nothing runs the benchmark",
        "CFG = dict(" in "".join(nb["cells"][-2]["source"]) and "bm.run(" not in json.dumps(nb))
    chk("the states kernel is attached", meta.get("kernel_sources") == [g0nb.STATES_KERNEL], str(meta.get("kernel_sources")))
    chk("pushes to nancyadhiambo/arc3-g0f-gap with the GPU and no internet",
        meta["id"] == "nancyadhiambo/arc3-g0f-gap" and meta["enable_gpu"] and not meta["enable_internet"])

    lines = args.states.open(encoding="utf-8").readlines()
    states = [json.loads(line) for line in lines[: args.n]]
    work = Path(tempfile.mkdtemp(prefix="g0f_validate_"))
    inputs = work / "input"
    inputs.mkdir()
    (inputs / g0nb.STATES_NAME).write_text("".join(json.dumps(s) + "\n" for s in states), encoding="utf-8")

    def script(n, messages):
        if messages and messages[-1].get("role") == "tool":
            return message("", [python_call("action(['RIGHT'])", call_id=f"stub{n}")])
        return message("", [python_call("print(current_frame.step, current_frame.level, len(history), valid_actions)",
                                        call_id=f"stub{n}")])

    import _local_validate as franzen_validate   # kaggle_submission_franzen: the Windows bootstrap shim
    with franzen_validate.windows_bootstrap(work), StubServer(script) as stub:
        code = cell.replace('Path("/kaggle/input")', f"Path({str(inputs)!r})")
        namespace = {"SERVER_BASE_URL": stub.base_url, "SERVED_MODEL_NAME": "stub", "WORKING_DIR": work,
                     "__name__": "__main__"}
        exec(compile(code, "g0f cell", "exec"), namespace)          # noqa: S102
        requests = stub.requests

    episodes = [json.loads(line) for line in (work / "g0_episodes.jsonl").open(encoding="utf-8")]
    expected = sum(2 + sum(1 for c in ("c1", "c2", "c3") if s["contexts"].get(c)) for s in states)
    chk("every job produced an episode", len(episodes) == expected, f"{len(episodes)} of {expected}")
    chk("no episode errored", not any("error" in e for e in episodes),
        str([e.get("error") for e in episodes if "error" in e][:2]))
    chk("every episode committed RIGHT on its second turn",
        all(e["actions"] == [{"action": "RIGHT"}] and e["turns"] == 2 for e in episodes),
        str({(json.dumps(e["actions"]), e["turns"]) for e in episodes}))
    # only the tool results of THIS run's calls (the stub's ids are "stub<n>"), not the logged harness history
    tool_msgs = [m for r in requests for m in r["messages"]
                 if m.get("role") == "tool" and str(m.get("tool_call_id", "")).startswith("stub")]
    outs = [json.loads(m["content"]) for m in tool_msgs]
    chk("the sandbox ran the inspect against the state's runtime and its output reached the model",
        outs and all("stdout" in o for o in outs), str(outs[0])[:160] if outs else "none")
    first = states[0]
    want = f"{first['runtime']['step'] - 1} {first['runtime']['level']}"
    chk("the sandbox's current_frame is this state's board (step, level)", any(want in o.get("stdout", "") for o in outs),
        f"want {want!r}")
    n_logged = [len(s["request"]["messages"]) for s in states]
    chk("each request starts with the logged harness messages, unchanged",
        all(r["messages"][:len(s["request"]["messages"]) - 1] == s["request"]["messages"][:-1]
            for r in requests for s in states if len(r["messages"]) >= len(s["request"]["messages"])
            and r["messages"][0] == s["request"]["messages"][0]))
    teacher = [r for r in requests if "Privileged hindsight" in json.dumps(r["messages"][-1])
               or any("Privileged hindsight" in json.dumps(m) for m in r["messages"])]
    chk("a teacher's context reached the model, in the last user turn only",
        teacher and all(sum("Privileged hindsight" in json.dumps(m) for m in r["messages"]) == 1 for r in teacher))
    chk("logged images and retained reasoning were sent",
        any("data:image/png;base64," in json.dumps(r["messages"]) for r in requests)
        and any(m.get("reasoning_content") for r in requests for m in r["messages"] if m["role"] == "assistant"))
    chk("tools and the harness's chat kwargs were sent",
        all(r.get("tools") and r.get("chat_template_kwargs") == states[0]["request"]["chat_template_kwargs"]
            for r in requests))

    import arc_agi
    import g0_build
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                            environments_dir=str(REPO / "data" / "environment_files"))
    faithful = True
    for s in states:
        _, frames = g0_build.replay_state(arcade, s["game"].split("-")[0], [tuple(p) for p in s["scoring"]["prefix"]])
        faithful &= g0_build.hex_rows(frames[-1][1]) == s["runtime"]["history"][-1]["grid"]
    chk("each state's runtime board equals its engine replay", faithful)
    import g0_score
    chk("tools/g0_score.py scores every episode", g0_score.report(states, episodes) is not None)
    shutil.rmtree(work, ignore_errors=True)
    print(f"\n{ok} passed, {fail} failed")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
