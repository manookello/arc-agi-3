"""Build the behavioural gate: does an adapter still inspect before it acts? Base and adapters, side by side.

    python kaggle_sft_proxy/build_notebook.py --label v1v2 \
        --train-kernels nancyadhiambo/arc3-sft-train-v1 nancyadhiambo/arc3-sft-train-v2 --gate v2

Why this gate exists. The v1 adapter's held-out imitation loss fell 14.8% and its levels fell 40%: it had
learned to act sooner (tool calls executing actions 43.6% -> 51.8% in live play). Loss could not see that.
A 6.6-hour evaluation could, but only after it was paid for.

Why this version. The first calibration run (`arc3-sft-proxy-v1calib`, 150 prompts, the harness's
temperature 0.6) measured v1 at +3.3 pp with a 90% CI of [-2.7, +9.3] -- it "failed" a +3 pp threshold by a
hair, on an interval that contains zero. Sampling noise, not policy, dominated. Two changes fix that:

  * **greedy decoding** (temperature 0): each prompt gets one deterministic answer per model, so a
    difference between models is a difference in policy rather than in sampling luck.
  * **every adapter in one run**: vLLM serves the base model and each adapter together, so the same
    prompts hit all of them under identical load, and the known-bad v1 calibrates the instrument in the
    same run that measures v2. If v1 does not show a clear positive shift here, the gate is not trusted
    and the 12-game evaluation decides alone.

Gate, pre-registered: for the adapter named by --gate,
  PASS if  act share - base act share <= +3 pp  and the paired 90% CI excludes a shift larger than that,
     and  tool-call share >= base - 2 pp.
Reported for every adapter: act share, paired flips (base inspected -> adapter acted, and the reverse),
bootstrap CI, tool-call share, median completion tokens.

Serving comes from the SFT evaluation notebook's patches, with the adapter list generalised. Everything
after setup is replaced by the proxy cell; the benchmark never runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
import importlib.util  # noqa: E402


def _load(name: str, path: Path):
    """Load by path: this file is also called build_notebook.py, so a plain import picks up the wrong one."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


evalb = _load("sft_eval_build_notebook", REPO / "kaggle_sft_eval" / "build_notebook.py")
sft_data = _load("sft_data", REPO / "kaggle_sft_pilot" / "sft_data.py")

DATA_KERNEL = "nancyadhiambo/arc3-sft-data-v2"
HELDOUT_NAME = "sft_public25_v2_heldout.jsonl"
PROMPTS = 150
CONCURRENCY = 24
MAX_TOKENS = 12000
PASS_ACT_DELTA = 0.03
PASS_TOOLCALL_DROP = 0.02


def helpers(specs: list[tuple[str, str]]) -> str:
    """Serving helpers: find one adapter per attached training kernel and serve them all."""
    return f"""SFT_LORA_SPECS = {specs!r}
SFT_LORA_NAME = {'sft-' + specs[0][0]!r}  # the analyzer-routing patch needs a name; the benchmark never runs here


def find_sft_adapters() -> list:
    found = []
    for name, slug in SFT_LORA_SPECS:
        matches = []
        for root in (Path('/kaggle/input/notebooks'), Path('/kaggle/usr/lib/notebooks'),
                     Path('/kaggle/input/kernels'), Path('/kaggle/input')):
            if root.is_dir():
                matches = [c.parent for c in root.rglob('adapter_config.json')
                           if (c.parent / 'adapter_model.safetensors').exists()
                           and f'/{{slug}}/' in str(c.parent).replace(chr(92), '/')]
            if matches:
                break
        chosen = sorted(m for m in matches if m.name == 'sft_adapter') or sorted(matches)
        if not chosen:
            raise FileNotFoundError(f'sft-lora: no adapter for {{slug}} under /kaggle/input')
        print(f'sft-lora: {{slug}} -> {{chosen[0]}}', flush=True)
        found.append((f'sft-{{name}}', chosen[0]))
    return found


def sft_lora_args() -> list:
    adapters = find_sft_adapters()
    modules = [f'{{name}}={{path}}' for name, path in adapters]
    print(f'sft-lora: serving {{len(modules)}} adapter(s): {{modules}}', flush=True)
    return ['--enable-lora', '--max-lora-rank', '16', '--max-loras', str(len(adapters)),
            '--lora-modules', *modules]


def run_sft_lora_smoke_test() -> None:
    models = request_json(f'{{VLLM_BASE_URL}}/models', timeout=30)
    ids = [m.get('id') for m in models.get('data', [])]
    print('sft-lora: served models', ids, flush=True)
    for name, _ in find_sft_adapters():
        if name not in ids:
            raise RuntimeError(f'sft-lora: {{name}} is not served; models = {{ids}}')
        payload = {{'model': name,
                   'messages': [{{'role': 'user', 'content': 'Answer in one short sentence: what is 2 + 2?'}}],
                   'temperature': 0.0, 'max_tokens': 96, 'chat_template_kwargs': {{'enable_thinking': False}}}}
        response = request_json(f'{{VLLM_BASE_URL}}/chat/completions', payload=payload, timeout=180)
        reply = response['choices'][0]['message'].get('content', '').strip()
        print(f'sft-lora: {{name}} reply:', reply, flush=True)
        if not reply:
            raise RuntimeError(f'sft-lora: {{name}} returned an empty reply')


"""


PROXY = r'''import base64, io, json, os, random, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

BASE_URL = os.environ["LOCAL_ANALYZER_BASE_URL"].rstrip("/")
served = [m["id"] for m in json.loads(urllib.request.urlopen(f"{BASE_URL}/models", timeout=30).read())["data"]]
ADAPTERS = [f"sft-{name}" for name, _ in SFT_LORA_SPECS]
BASE = next(m for m in served if m not in ADAPTERS)
missing = [a for a in ADAPTERS if a not in served]
assert not missing, f"adapters not served: {missing} (served {served})"
heldout = next(Path("/kaggle/input").rglob(HELDOUT_NAME))
samples = [json.loads(line) for line in heldout.open(encoding="utf-8")]
random.Random(7).shuffle(samples)
samples = samples[:PROMPTS]
print(f"proxy: {len(samples)} held-out prompts from {heldout.name} across {len({s['game'] for s in samples})} games; "
      f"base {BASE!r} vs {ADAPTERS}; greedy decoding", flush=True)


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


def request_messages(sample):
    messages = sample["messages"]
    current = max(i for i, m in enumerate(messages) if m["role"] == "user" and isinstance(m["content"], list))
    out = []
    for m in messages[:current + 1]:
        if m["role"] == "user" and isinstance(m["content"], list):
            parts = [{"type": "text", "text": p["text"]} if p["type"] == "text"
                     else {"type": "image_url", "image_url": {"url": png_url(p["image_board"])}}
                     for p in m["content"]]
            out.append({"role": "user", "content": parts})
        elif m["role"] == "assistant":
            entry = {"role": "assistant", "content": m.get("content")}
            if m.get("reasoning_content"):
                entry["reasoning"] = m["reasoning_content"]  # the harness's field name
            if m.get("tool_calls"):
                entry["tool_calls"] = m["tool_calls"]
            out.append(entry)
        else:
            out.append(m)
    return out


def ask(model, sample):
    # Greedy: one deterministic answer per prompt per model, so a difference is policy, not sampling luck.
    payload = {"model": model, "messages": request_messages(sample), "tools": sample["tools"],
               "tool_choice": "auto", "temperature": 0.0, "seed": 7, "max_tokens": MAX_TOKENS,
               "chat_template_kwargs": {"enable_thinking": True}}
    started = time.time()
    request = urllib.request.Request(f"{BASE_URL}/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=1500) as response:
            body = json.loads(response.read())
    except Exception as exc:
        return {"model": model, "id": sample["id"], "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    choice = body["choices"][0]
    calls = choice.get("message", {}).get("tool_calls") or []
    codes = []
    for call in calls:
        try:
            codes.append(json.loads(call["function"]["arguments"]).get("code", ""))
        except Exception:
            codes.append("")
    return {"model": model, "id": sample["id"], "game": sample["game"], "finish": choice.get("finish_reason"),
            "tool_call": bool(calls), "acts": any("action(" in c for c in codes),
            "completion_tokens": (body.get("usage") or {}).get("completion_tokens"),
            "seconds": round(time.time() - started, 1)}


started = time.time()
jobs = [(model, s) for s in samples for model in [BASE, *ADAPTERS]]
with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
    results = list(pool.map(lambda job: ask(*job), jobs))
print(f"proxy: {len(results)} responses in {(time.time() - started) / 60:.1f} min", flush=True)

by = {(r["model"], r["id"]): r for r in results}


def share(rows, key):
    return sum(1 for r in rows if r[key]) / len(rows) if rows else float("nan")


def compare(model):
    paired = [(by[(BASE, s["id"])], by[(model, s["id"])]) for s in samples
              if "error" not in by.get((BASE, s["id"]), {"error": 1}) and "error" not in by.get((model, s["id"]), {"error": 1})]
    base_rows, rows = [b for b, _ in paired], [a for _, a in paired]
    diffs = [int(a["acts"]) - int(b["acts"]) for b, a in paired]
    rng = random.Random(7)
    boots = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000)) if diffs else [float("nan")]
    return {
        "model": model, "paired": len(paired),
        "act_share": round(share(rows, "acts"), 4), "base_act_share": round(share(base_rows, "acts"), 4),
        "act_delta": round(share(rows, "acts") - share(base_rows, "acts"), 4),
        "act_delta_90ci": [round(boots[int(.05 * len(boots))], 4), round(boots[int(.95 * len(boots)) - 1], 4)],
        "flips_to_acting": sum(1 for d in diffs if d > 0), "flips_to_inspecting": sum(1 for d in diffs if d < 0),
        "tool_call_share": round(share(rows, "tool_call"), 4),
        "tool_call_delta": round(share(rows, "tool_call") - share(base_rows, "tool_call"), 4),
        "median_completion_tokens": statistics.median([r["completion_tokens"] or 0 for r in rows]) if rows else None,
    }


comparisons = [compare(a) for a in ADAPTERS]
gate_row = next((c for c in comparisons if c["model"] == f"sft-{GATE}"), None)
verdict = "no gate adapter"
if gate_row is not None:
    verdict = ("PASS" if gate_row["act_delta"] <= PASS_ACT_DELTA and gate_row["act_delta_90ci"][1] <= PASS_ACT_DELTA
               and gate_row["tool_call_delta"] >= -PASS_TOOLCALL_DROP else "FAIL")
summary = {"label": LABEL, "gate_adapter": f"sft-{GATE}", "prompts": len(samples), "decoding": "greedy",
           "errors": sum(1 for r in results if "error" in r),
           "base": {"act_share": round(share([by[(BASE, s['id'])] for s in samples if (BASE, s['id']) in by], "acts"), 4)},
           "adapters": comparisons,
           "gate": {"act_delta_max": PASS_ACT_DELTA, "tool_call_drop_max": PASS_TOOLCALL_DROP}, "verdict": verdict}
Path("/kaggle/working/proxy_report.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
print(json.dumps(summary, indent=2), flush=True)'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="e.g. v1v2")
    parser.add_argument("--train-kernels", nargs="+", required=True, help="kernels whose outputs hold sft_adapter/")
    parser.add_argument("--gate", required=True, help="which adapter's short name the verdict applies to (e.g. v2)")
    args = parser.parse_args()
    specs = [(kernel.rsplit("-", 1)[-1], kernel.split("/", 1)[1]) for kernel in args.train_kernels]
    if len({name for name, _ in specs}) != len(specs):
        raise SystemExit(f"adapter short names collide: {specs}")
    if args.gate not in {name for name, _ in specs}:
        raise SystemExit(f"--gate {args.gate!r} is not among {[n for n, _ in specs]}")

    patches = [p for p in evalb.PATCHES if p[0] not in {"helpers", "lora flags"}]
    patches = [("helpers", "def start_vllm_server() -> None:\n", helpers(specs) + "def start_vllm_server() -> None:\n"),
               ("lora flags", "        '--kv-cache-dtype',\n        'fp8',\n    ]\n",
                "        '--kv-cache-dtype',\n        'fp8',\n        *sft_lora_args(),\n    ]\n"),
               *patches]

    command = json.loads(evalb.BUNDLE_SETUP.read_text(encoding="utf-8"))[0]
    for label, anchor, replacement in patches:
        if command.count(anchor) != 1:
            raise SystemExit(f"anchor {label!r} matched {command.count(anchor)} times in the bundle")
        command = command.replace(anchor, replacement)
    heredoc = re.search(r"<<'PYSETUP'\n(.*?)\nPYSETUP", command, re.S)
    compile(heredoc.group(1), "setup_commands[0] (proxy)", "exec")

    notebook = json.loads(evalb.BASE_NB.read_text(encoding="utf-8"))
    cells = copy.deepcopy(notebook["cells"])
    patched_loop = evalb.PATCHED_LOOP.replace(repr(evalb.PATCHES), repr(patches))
    if repr(patches) not in patched_loop:
        raise SystemExit("could not substitute the proxy patch table into the setup loop")
    edits = [(evalb.SETUP_LOOP, patched_loop),
             ("KERNEL_SOURCES = []\n", f"KERNEL_SOURCES = {[*args.train_kernels, DATA_KERNEL]!r}\n")]
    for old, new in edits:
        hits = [i for i, c in enumerate(cells) if old in "".join(c.get("source", []))]
        if len(hits) != 1:
            raise SystemExit(f"base notebook changed: {old.strip()[:50]!r} in cells {hits}")
        source = "".join(cells[hits[0]]["source"])
        cells[hits[0]]["source"] = source.replace(old, new).splitlines(keepends=True)
        cells[hits[0]]["outputs"], cells[hits[0]]["execution_count"] = [], None
    setup = [i for i, c in enumerate(cells) if "SFT_LORA_PATCHES" in "".join(c.get("source", []))]
    if len(setup) != 1:
        raise SystemExit(f"setup cell not found after patching: {setup}")
    cells = cells[: setup[0] + 1]
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]).replace("await ", ""), f"cell {index}", "exec")

    constants = (f"LABEL = {args.label!r}\nGATE = {args.gate!r}\nHELDOUT_NAME = {HELDOUT_NAME!r}\n"
                 f"PROMPTS = {PROMPTS}\nCONCURRENCY = {CONCURRENCY}\nMAX_TOKENS = {MAX_TOKENS}\n"
                 f"PASS_ACT_DELTA = {PASS_ACT_DELTA}\nPASS_TOOLCALL_DROP = {PASS_TOOLCALL_DROP}\n"
                 f"SFT_LORA_SPECS = {specs!r}\nARC_COLOR_MAP = {sft_data.ARC_COLOR_MAP!r}\n")
    proxy = constants + PROXY
    compile(proxy, "proxy cell", "exec")
    intro = (f"# ARC-AGI-3 SFT behavioural gate -- {args.label}\n\n"
             f"Base model and {len(specs)} adapter(s) served together, {PROMPTS} held-out public-game prompts each, "
             f"**greedy decoding** so a difference is policy and not sampling luck. Verdict applies to "
             f"`sft-{args.gate}`: PASS if its act share is at most {PASS_ACT_DELTA:.0%} above base (CI included) and "
             f"its tool-call share at most {PASS_TOOLCALL_DROP:.0%} below.\n\n"
             f"The known-bad v1 adapter calibrates the instrument in the same run: if it shows no clear positive "
             f"shift here, this gate is not trusted and the 12-game evaluation decides alone.\n\n"
             "Built by `kaggle_sft_proxy/build_notebook.py` -- do not edit by hand.")
    cells[0] = {"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)}
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": proxy.splitlines(keepends=True)})
    notebook["cells"] = cells

    out_dir = HERE / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"sft-proxy-{args.label}.ipynb"
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    meta = json.loads((REPO / "kaggle_sft_eval" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update({"id": f"nancyadhiambo/arc3-sft-proxy-{args.label}", "title": f"arc3-sft-proxy-{args.label}",
                 "code_file": out.name, "kernel_sources": [*args.train_kernels, DATA_KERNEL]})
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(REPO)} ({len(cells)} cells): adapters {[n for n, _ in specs]}, gate sft-{args.gate}, "
          f"{PROMPTS} prompts, greedy; prompts from {DATA_KERNEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
