"""Build G0-F: the student-teacher gap on the production stack (Franzen's harness, Qwen3.8-Flash-Next).

    python tools/g0f_build.py                  # data/g0f/states.jsonl (local, CPU)
    python kaggle_g0f/build_notebook.py        # this notebook
    python kaggle_g0f/_local_validate.py       # the G0 cell against a stub server and the real sandbox
    python tools/g0_score.py RESULTS.jsonl --states data/g0f/states.jsonl

The deep-research report (reports/Reaching 70 on ARC3 public games.md) ranks post-training as the only
lever with room for +10 or more, and gates it on this measurement: if Flash-Next cannot turn privileged
hindsight into a better move, self-distillation has nothing to teach it. G0 (TTT_DESIGN.md §4) ran on the
27B and was a KILL (oracle +4.3 pp progress); this repeats it on the model we would actually train.

Each state's real harness request is answered by the student (twice: the noise floor) and by a self-teacher
with one privileged context appended (c1 consequence, c2 level hindsight, c3 oracle). Python tool calls run
in the harness's own sandbox (the arm's patched bundle) until the model commits a move with `action(...)`,
which is recorded and never executed; `tools/g0_score.py` executes it in the offline engine.

Base: the `solvedmem-truth-sched` arm's notebook (the run that produced the requests), cut after the SGLang
launcher cell; everything after it is replaced by the G0 cell.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "kaggle_submission_franzen"))
import build_notebook as fbn  # noqa: E402

ARM = "solvedmem-truth-sched"
# states.jsonl is the output of the CPU kernel kaggle_g0f/build_states_notebook.py builds (no GPU quota)
STATES_KERNEL = "nancyadhiambo/arc3-g0f-states"
STATES_NAME = "states.jsonl"
SLUG = "arc3-g0f-gap"
CONCURRENCY = 10                 # the server's stream count; states' episodes are dispatched together
MAX_TURNS = 4
MAX_TOKENS = 12288               # the harness's own reply cap (LOCAL_ANALYZER_MAX_OUTPUT)
TEMPERATURE = 0.7                # the harness's LOCAL_ANALYZER_TEMPERATURE in this arm
PLAY_BUDGET_S = 3.0 * 3600       # stop dispatching, keep what finished
# v2: resume v1, whose first 415 episodes hit "Connection refused" before the server was up. The clean v1
# episodes are skipped; the merged set is scored as one run (data/run_archive/README.md, G0-F).
RESUME_FROM = REPO / "data" / "run_traces" / "g0f_gap_v1" / "g0_episodes_ok.jsonl"

G0 = r'''import copy, json, os, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inference.agent.python_tool_sandbox import run_sandboxed_python
from inference.utils.grid_utils import format_grid_ascii

BASE_URL = SERVER_BASE_URL.rstrip("/")
states = [json.loads(line) for line in next(Path("/kaggle/input").rglob(STATES_NAME)).open(encoding="utf-8")]
print(f"g0f: {len(states)} states across {len({s['game'] for s in states})} games; model {SERVED_MODEL_NAME!r}", flush=True)

# v1 lost 415 episodes to "Connection refused": they were dispatched before the server accepted connections.
# Wait until it answers, and retry a refused call, before any episode counts.
ready_by = time.time() + 30 * 60
while True:
    try:
        urllib.request.urlopen(f"{BASE_URL}/models", timeout=10).read()
        break
    except Exception as exc:
        if time.time() > ready_by:
            raise RuntimeError(f"g0f: server not ready after 30 min: {exc}")
        time.sleep(10)
print(f"g0f: server ready", flush=True)


def frame_payload(hex_rows, step, level):
    grid = [[int(ch, 16) for ch in row] for row in hex_rows]
    return {"ascii": format_grid_ascii(grid), "step": step, "level": level,
            "shape": [len(grid), len(grid[0])], "grid": grid}


def runtime_state(state):
    """The sandbox payload the harness builds (_serialized_runtime_state): current frame, history, actions."""
    rt = state["runtime"]
    last = rt["step"] - 1                       # actions executed before this decision
    first = last - len(rt["history"]) + 1
    history = [{"action": h["action"], "frame": frame_payload(h["grid"], first + i, rt["level"]), "result": {}}
               for i, h in enumerate(rt["history"])]
    return {"current_frame": history[-1]["frame"], "history": history, "valid_actions": rt["valid_actions"],
            "death_ledger": {"attempts": []}, "last_action_call_result": {}}


def request_messages(state, context):
    """The harness's request as logged; a teacher gets its context as a final text part of the last user turn."""
    messages = copy.deepcopy(state["request"]["messages"])
    if context:
        last = messages[-1]
        parts = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
        parts.append({"type": "text", "text": "\n\n## Privileged hindsight for this decision\n" + context})
        last["content"] = parts
    return messages


def chat(messages, state, seed):
    payload = {"model": SERVED_MODEL_NAME, "messages": messages, "tools": state["request"]["tools"],
               "tool_choice": "auto", "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "seed": seed,
               "chat_template_kwargs": state["request"].get("chat_template_kwargs") or {}}
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(20):
        request = urllib.request.Request(f"{BASE_URL}/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=1800) as response:
                return json.loads(response.read())
        except urllib.error.URLError as exc:
            # a refused or reset connection is the server, not the model: wait and retry, never score it
            if isinstance(exc, urllib.error.HTTPError) and exc.code < 500:
                raise
            time.sleep(15)
    raise RuntimeError("g0f: server unreachable after 20 retries")


def episode(state, cond, rep):
    started = time.time()
    context = None if cond == "student" else state["contexts"][cond]
    messages = request_messages(state, context)
    runtime = runtime_state(state)
    out = {"id": state["id"], "game": state["game"], "cond": cond, "rep": rep,
           "actions": None, "turns": 0, "tokens": 0, "finish": None}
    try:
        while out["turns"] < MAX_TURNS and out["actions"] is None:
            body = chat(messages, state, seed=7 + 1000 * rep + out["turns"])
            out["turns"] += 1
            out["tokens"] += (body.get("usage") or {}).get("completion_tokens") or 0
            choice = body["choices"][0]
            message = choice.get("message") or {}
            out["finish"] = choice.get("finish_reason")
            calls = message.get("tool_calls") or []
            entry = {"role": "assistant", "content": message.get("content") or ""}
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning:
                entry["reasoning_content"] = reasoning
            if calls:
                entry["tool_calls"] = calls
            messages.append(entry)
            if not calls:
                break
            for call in calls:
                try:
                    code = json.loads(call["function"]["arguments"]).get("code", "")
                except Exception:
                    code = ""
                committed = []

                def record_and_stop(actions, stale_after=None, committed=committed):
                    committed.append(actions)
                    raise RuntimeError("g0f: first committed move recorded")

                result = run_sandboxed_python(code=code, timeout_seconds=20, initial_state=runtime,
                                              action_handler=record_and_stop)
                if committed:
                    out["actions"] = committed[0]
                    break
                payload = {"tool": "python"}
                if result.get("error"):
                    payload["error"] = result["error"]
                else:
                    payload["returncode"] = 0
                if result.get("stdout"):
                    payload["stdout"] = result["stdout"][-6000:]
                elif result.get("result") is not None:
                    payload["result"] = result["result"]
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": json.dumps(payload, indent=2)})
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    out["seconds"] = round(time.time() - started, 1)
    return out


# every episode of a state is dispatched together, so they share its (long) prompt in the prefix cache
jobs = []
for state in states:
    jobs += [(state, "student", 0), (state, "student", 1)]
    jobs += [(state, c, 0) for c in ("c1", "c2", "c3") if state["contexts"].get(c)]
done_keys = {tuple(k) for k in DONE_KEYS}         # episodes an earlier version already completed cleanly
skipped = sum((s["id"], c, r) in done_keys for s, c, r in jobs)
jobs = [(s, c, r) for s, c, r in jobs if (s["id"], c, r) not in done_keys]
print(f"g0f: {len(jobs)} episodes to run ({skipped} already done), up to {MAX_TURNS} model turns each, "
      f"concurrency {CONCURRENCY}", flush=True)

deadline = time.time() + PLAY_BUDGET_S
out_path = WORKING_DIR / "g0_episodes.jsonl"
lock = threading.Lock()
done = [0]


def run(job):
    if time.time() > deadline:
        return None
    result = episode(*job)
    with lock:
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"g0f: {done[0]}/{len(jobs)} episodes, {time.strftime('%H:%M:%S')}", flush=True)
    return result


with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
    results = [r for r in pool.map(run, jobs) if r is not None]

summary = {}
for r in results:
    s = summary.setdefault(r["cond"], {"episodes": 0, "committed": 0, "errors": 0, "tokens": 0})
    s["episodes"] += 1
    s["committed"] += r["actions"] is not None
    s["errors"] += "error" in r
    s["tokens"] += r["tokens"]
print(json.dumps({"episodes": len(results), "of": len(jobs), "by_condition": summary}, indent=1), flush=True)'''


def build() -> tuple[dict, dict]:
    nb, meta = fbn.build(ARM, "submit", verbose=False)
    cells = nb["cells"]
    launcher = [i for i, c in enumerate(cells) if c.get("cell_type") == "code" and "CFG = dict(" in fbn.cell_text(c)]
    if len(launcher) != 1:
        raise SystemExit(f"launcher cell not found: {launcher}")
    cells = cells[: launcher[0] + 1]
    done = []
    if RESUME_FROM.is_file():
        done = [[e["id"], e["cond"], e["rep"]] for e in map(json.loads, RESUME_FROM.open(encoding="utf-8"))
                if "error" not in e]
    constants = (f"STATES_NAME = {STATES_NAME!r}\nCONCURRENCY = {CONCURRENCY}\nMAX_TURNS = {MAX_TURNS}\n"
                 f"MAX_TOKENS = {MAX_TOKENS}\nTEMPERATURE = {TEMPERATURE}\nPLAY_BUDGET_S = {PLAY_BUDGET_S}\n"
                 f"DONE_KEYS = {json.dumps(done)}\n")
    code = constants + G0
    compile(code, "g0f cell", "exec")
    intro = ("# ARC-AGI-3 gate G0-F -- the student-teacher gap on Qwen3.8-Flash-Next\n\n"
             "Franzen's harness and serving (the `solvedmem-truth-sched` arm) up to the SGLang launch; then each "
             "state's real harness request is answered by the student (twice, for the noise floor) and by a "
             "self-teacher given one privileged context (c1 consequence, c2 level hindsight, c3 oracle). Moves are "
             "recorded, not executed, and scored offline by `tools/g0_score.py`. Inference only, no submission.\n\n"
             "Built by `kaggle_g0f/build_notebook.py` -- do not edit by hand.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)}] + cells
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": code.splitlines(keepends=True)})
    nb["cells"] = cells
    meta = {**meta, "id": f"{fbn.OWNER}/{SLUG}", "title": SLUG, "kernel_sources": [STATES_KERNEL]}
    return nb, meta


def main() -> int:
    nb, meta = build()
    (HERE / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    (HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote kaggle_g0f/notebook.ipynb ({len(nb['cells'])} cells) + kernel-metadata.json id={meta['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
