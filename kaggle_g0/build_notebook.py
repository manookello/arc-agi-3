"""Build G0: the student-teacher gap, measured before any training (TTT_DESIGN.md §4).

    python tools/g0_build.py                      # data/g0/states.jsonl (local, CPU)
    python kaggle_g0/build_notebook.py            # this notebook
    python tools/g0_score.py RESULTS.jsonl        # local, after the run

The base model answers each G0 state's real harness request as the student, and again as a self-teacher
with one privileged context appended (c1 consequence, c2 level hindsight, c3 oracle). Each answer is
played out exactly as the harness plays it: python tool calls run in the harness's OWN sandbox
(`inference.agent.python_tool_sandbox.run_sandboxed_python`) against the state's runtime, and tool
output goes back to the model -- until it commits a move with `action(...)`, or MAX_TURNS pass. The
committed move is recorded, never executed; `tools/g0_score.py` executes it in the offline engine.

The student is sampled twice (different seeds) so the run measures its own noise -- the lesson of the SFT
v3 gate, whose greedy decoding still changed 15-21% of answers between runs.

Base notebook: the Corvid notebook at bcc0474, the control harness the live corvid-source bundle serves.
Setup runs unmodified (base model, no LoRA); everything after the setup cell is replaced by the G0 cell.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


evalb = _load("sft_eval_build_notebook", REPO / "kaggle_sft_eval" / "build_notebook.py")
sft_data = _load("sft_data", REPO / "kaggle_sft_pilot" / "sft_data.py")

BASE_REV = "bcc0474"
STATES_DATASET = "nancyadhiambo/arc3-g0-states"
STATES_NAME = "states.jsonl"
CONCURRENCY = 24
MAX_TURNS = 4
MAX_TOKENS = 8192            # the AVO reply cap; 12,000 let single turns run 14 min
PLAY_BUDGET_S = 3.0 * 3600   # stop dispatching, keep what finished

G0 = r'''import base64, io, json, os, random, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(BUNDLE_DIR / "src" / "ARC3-Inference"))
from inference.agent.python_tool_sandbox import run_sandboxed_python
from inference.agent.runtime_state import Frame

BASE_URL = os.environ["LOCAL_ANALYZER_BASE_URL"].rstrip("/")
MODEL = [m["id"] for m in json.loads(urllib.request.urlopen(f"{BASE_URL}/models", timeout=30).read())["data"]][0]
states = [json.loads(line) for line in next(Path("/kaggle/input").rglob(STATES_NAME)).open(encoding="utf-8")]
print(f"g0: {len(states)} states across {len({s['game'] for s in states})} games; model {MODEL!r}", flush=True)


def png_url(hex_rows):
    image = Image.new("RGB", (len(hex_rows[0]), len(hex_rows)), ARC_COLOR_MAP[0])
    px = image.load()
    for r, row in enumerate(hex_rows):
        for c, ch in enumerate(row):
            px[c, r] = ARC_COLOR_MAP.get(int(ch, 16), ARC_COLOR_MAP[0])
    image = image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def request_messages(request, context):
    """The harness's request, with images restored; a teacher gets its context as a final text part."""
    out = []
    last_user = max(i for i, m in enumerate(request["messages"]) if m["role"] == "user")
    for i, m in enumerate(request["messages"]):
        if m["role"] == "user" and isinstance(m["content"], list):
            parts = [{"type": "text", "text": p["text"]} if p["type"] == "text"
                     else {"type": "image_url", "image_url": {"url": png_url(p["image_board"])}}
                     for p in m["content"]]
            if i == last_user and context:
                parts.append({"type": "text", "text": "\n\n## Privileged hindsight for this decision\n" + context})
            out.append({"role": "user", "content": parts})
        elif m["role"] == "assistant":
            entry = {"role": "assistant", "content": m.get("content")}
            if m.get("reasoning_content"):
                entry["reasoning"] = m["reasoning_content"]
            if m.get("tool_calls"):
                entry["tool_calls"] = m["tool_calls"]
            out.append(entry)
        else:
            out.append(m)
    return out


def frame_payload(hex_rows, step, level):
    grid = tuple(tuple(int(ch, 16) for ch in row) for row in hex_rows)
    frame = Frame(grid=grid, step=step, level=level)
    return {"ascii": frame.ascii, "step": step, "level": level,
            "shape": [len(grid), len(grid[0])], "grid": [list(r) for r in grid]}


def runtime_state(state):
    rt = state["runtime"]
    first = rt["step"] - len(rt["history"]) + 1
    history = [{"action": h["action"], "frame": frame_payload(h["grid"], first + i, rt["level"])}
               for i, h in enumerate(rt["history"])]
    return {"current_frame": history[-1]["frame"], "history": history,
            "valid_actions": rt["valid_actions"], "last_action_result": {}}


def chat(messages, tools, seed):
    payload = {"model": MODEL, "messages": messages, "tools": tools, "tool_choice": "auto",
               "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed, "max_tokens": MAX_TOKENS,
               "chat_template_kwargs": {"enable_thinking": True}}
    request = urllib.request.Request(f"{BASE_URL}/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.loads(response.read())


def episode(state, cond, rep):
    started = time.time()
    context = None if cond == "student" else state["contexts"][cond]
    messages = request_messages(state["request"], context)
    runtime = runtime_state(state)
    out = {"id": state["id"], "game": state["game"], "cond": cond, "rep": rep,
           "actions": None, "turns": 0, "tokens": 0, "finish": None}
    try:
        while out["turns"] < MAX_TURNS and out["actions"] is None:
            body = chat(messages, state["request"]["tools"], seed=7 + 1000 * rep + out["turns"])
            out["turns"] += 1
            out["tokens"] += (body.get("usage") or {}).get("completion_tokens") or 0
            choice = body["choices"][0]
            message = choice.get("message") or {}
            out["finish"] = choice.get("finish_reason")
            calls = message.get("tool_calls") or []
            entry = {"role": "assistant", "content": message.get("content") or ""}
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning:
                entry["reasoning"] = reasoning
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

                def record_and_stop(actions, committed=committed):
                    committed.append(actions)
                    raise RuntimeError("g0: first committed move recorded")

                result = run_sandboxed_python(code=code, timeout_seconds=10, initial_state=runtime,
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
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": json.dumps(payload)})
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    out["seconds"] = round(time.time() - started, 1)
    return out


jobs = []
for state in states:
    jobs += [(state, "student", 0), (state, "student", 1)]
    jobs += [(state, c, 0) for c in ("c1", "c2", "c3") if state["contexts"].get(c)]
random.Random(7).shuffle(jobs)        # spread games and conditions evenly over the clock
print(f"g0: {len(jobs)} episodes, up to {MAX_TURNS} model turns each, concurrency {CONCURRENCY}", flush=True)

deadline = time.time() + PLAY_BUDGET_S
out_path = Path("/kaggle/working/g0_episodes.jsonl")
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
        if done[0] % 50 == 0:
            print(f"g0: {done[0]}/{len(jobs)} episodes", flush=True)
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


def main() -> int:
    notebook = json.loads(evalb.read_base(evalb.BASE_NB, BASE_REV))
    cells = copy.deepcopy(notebook["cells"])
    if any("PHASE0_GAMES" in "".join(c.get("source", [])) for c in cells):
        raise SystemExit(f"{BASE_REV} carries phase0's filter; wrong base")
    setup = [i for i, c in enumerate(cells) if evalb.SETUP_LOOP in "".join(c.get("source", []))]
    if len(setup) != 1:
        raise SystemExit(f"setup cell not found in the base notebook: {setup}")
    cells = cells[: setup[0] + 1]
    for cell in cells:
        cell["outputs"], cell["execution_count"] = [], None
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]).replace("await ", ""), f"cell {index}", "exec")

    constants = (f"STATES_NAME = {STATES_NAME!r}\nCONCURRENCY = {CONCURRENCY}\nMAX_TURNS = {MAX_TURNS}\n"
                 f"MAX_TOKENS = {MAX_TOKENS}\nPLAY_BUDGET_S = {PLAY_BUDGET_S}\n"
                 f"ARC_COLOR_MAP = {sft_data.ARC_COLOR_MAP!r}\n")
    code = constants + G0
    compile(code, "g0 cell", "exec")
    intro = ("# ARC-AGI-3 TTT gate G0 -- the student-teacher gap\n\n"
             "The base model answers each state's real harness request as the student (twice, for the noise "
             "floor) and as a self-teacher given one privileged context (c1 consequence, c2 level hindsight, "
             "c3 oracle). Tool calls run in the harness's own sandbox until the model commits a move, which "
             "is recorded and scored offline by `tools/g0_score.py`. See TTT_DESIGN.md §4.\n\n"
             "Built by `kaggle_g0/build_notebook.py` -- do not edit by hand.")
    cells[0] = {"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)}
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": code.splitlines(keepends=True)})
    notebook["cells"] = cells

    out = HERE / "arc3-g0-gap.ipynb"
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    base_meta = json.loads(evalb.read_base(evalb.BASE_METADATA, BASE_REV))
    meta = {**json.loads((REPO / "kaggle_sft_eval" / "kernel-metadata.json").read_text(encoding="utf-8")),
            "id": "nancyadhiambo/arc3-g0-gap", "title": "arc3-g0-gap", "code_file": out.name,
            "kernel_sources": []}
    meta["dataset_sources"] = [*base_meta["dataset_sources"], STATES_DATASET]
    (HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(REPO)} ({len(cells)} cells); states from {STATES_DATASET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
