"""Build a behavioural-gate notebook for an SFT adapter: does it still inspect before it acts?

    python kaggle_sft_proxy/build_notebook.py --label v1calib --train-kernel nancyadhiambo/arc3-sft-train-v1
    python kaggle_sft_proxy/build_notebook.py --label v2      --train-kernel nancyadhiambo/arc3-sft-train-v2

Why this gate exists. The v1 adapter's held-out imitation loss fell 14.8% and its levels fell 40%: it
learned to act sooner (tool calls executing actions 43.6% -> 51.8%). Loss could not see that. A 6.6-hour
evaluation could, but only after it was paid for. This notebook asks the same question for ~45 minutes of
GPU: on the same held-out public-game prompts, how often does each model's first response call
`action()`, compared with the base model?

How. The serving setup is the SFT evaluation notebook's, cell for cell (Corvid's vLLM stack, FP8
Qwen3.8-27B, the adapter loaded as `corvid-sft`, the in-setup LoRA smoke test). Everything after setup is
replaced by one cell. It sends PROMPTS held-out requests -- each exactly the harness's first request of an
analyzer call, rebuilt by tools/build_sft_dataset.py: system prompt, carried history, user prompt and board
image -- to BOTH served names with the harness's sampling settings and a fixed seed. It records whether
each response's tool call contains `action(`.

Gate, pre-registered here:
  PASS if  adapter act share - base act share <= +3 pp   (paired, same prompts, same seed)
     and   adapter tool-call share >= base tool-call share - 2 pp
Calibration first: the v1 adapter is known bad, so run `--label v1calib` and require the gate to FAIL on it
(its live shift was +8.2 pp). A gate that passes v1 cannot be trusted with v2.

Do not hand-edit the generated .ipynb or kernel-metadata.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EVAL_NB = REPO / "kaggle_sft_eval" / "corvid-sft-eval.ipynb"
EVAL_META = REPO / "kaggle_sft_eval" / "kernel-metadata.json"
DATA_KERNEL = "nancyadhiambo/arc3-sft-data-v2"
HELDOUT_NAME = "sft_public25_v2_heldout.jsonl"
PROMPTS = 150
CONCURRENCY = 24
MAX_TOKENS = 12000
PASS_ACT_DELTA = 0.03
PASS_TOOLCALL_DROP = 0.02

sys.path.insert(0, str(REPO / "kaggle_sft_pilot"))
import sft_data  # noqa: E402

PROXY = r'''import base64, io, json, os, random, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

BASE_URL = os.environ["LOCAL_ANALYZER_BASE_URL"].rstrip("/")
ADAPTER = "corvid-sft"
served = [m["id"] for m in json.loads(urllib.request.urlopen(f"{BASE_URL}/models", timeout=30).read())["data"]]
BASE = next(m for m in served if m != ADAPTER)
assert ADAPTER in served, f"adapter not served: {served}"
heldout = next(Path("/kaggle/input").rglob(HELDOUT_NAME))
samples = [json.loads(line) for line in heldout.open(encoding="utf-8")]
random.Random(7).shuffle(samples)
samples = samples[:PROMPTS]
print(f"proxy: {len(samples)} held-out prompts from {heldout} across {len({s['game'] for s in samples})} games; "
      f"base {BASE!r} vs adapter {ADAPTER!r}", flush=True)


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
    payload = {"model": model, "messages": request_messages(sample), "tools": sample["tools"],
               "tool_choice": "auto", "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 7,
               "max_tokens": MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": True}}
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
jobs = [(model, s) for s in samples for model in (BASE, ADAPTER)]
with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
    results = list(pool.map(lambda job: ask(*job), jobs))
print(f"proxy: {len(results)} responses in {(time.time() - started) / 60:.1f} min", flush=True)

by = {(r["model"], r["id"]): r for r in results}
paired = [(by[(BASE, s["id"])], by[(ADAPTER, s["id"])]) for s in samples
          if "error" not in by[(BASE, s["id"])] and "error" not in by[(ADAPTER, s["id"])]]


def share(rows, key):
    return sum(1 for r in rows if r[key]) / len(rows) if rows else float("nan")


base_rows, adapter_rows = [b for b, _ in paired], [a for _, a in paired]
act_delta = share(adapter_rows, "acts") - share(base_rows, "acts")
tool_delta = share(adapter_rows, "tool_call") - share(base_rows, "tool_call")
rng = random.Random(7)
diffs = [int(a["acts"]) - int(b["acts"]) for b, a in paired]
boots = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000)) if diffs else [float("nan")]
verdict = "PASS" if act_delta <= PASS_ACT_DELTA and tool_delta >= -PASS_TOOLCALL_DROP else "FAIL"
summary = {
    "label": LABEL, "train_kernel": TRAIN_KERNEL, "prompts": len(samples), "paired": len(paired),
    "errors": sum(1 for r in results if "error" in r),
    "base": {"act_share": round(share(base_rows, "acts"), 4), "tool_call_share": round(share(base_rows, "tool_call"), 4),
             "median_completion_tokens": statistics.median([r["completion_tokens"] or 0 for r in base_rows]) if base_rows else None},
    "adapter": {"act_share": round(share(adapter_rows, "acts"), 4), "tool_call_share": round(share(adapter_rows, "tool_call"), 4),
                "median_completion_tokens": statistics.median([r["completion_tokens"] or 0 for r in adapter_rows]) if adapter_rows else None},
    "act_delta": round(act_delta, 4), "act_delta_90ci": [round(boots[int(.05 * len(boots))], 4), round(boots[int(.95 * len(boots)) - 1], 4)],
    "tool_call_delta": round(tool_delta, 4),
    "gate": {"act_delta_max": PASS_ACT_DELTA, "tool_call_drop_max": PASS_TOOLCALL_DROP}, "verdict": verdict,
}
Path("/kaggle/working/proxy_report.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
print(json.dumps(summary, indent=2), flush=True)'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="e.g. v1calib or v2")
    parser.add_argument("--train-kernel", required=True, help="kernel whose output holds sft_adapter/")
    args = parser.parse_args()

    base = json.loads(EVAL_NB.read_text(encoding="utf-8"))
    cells = copy.deepcopy(base["cells"])
    setup = [i for i, c in enumerate(cells) if "SFT_LORA_PATCHES" in "".join(c.get("source", []))]
    kernel_cells = [i for i, c in enumerate(cells) if "KERNEL_SOURCES = [" in "".join(c.get("source", []))]
    if len(setup) != 1 or len(kernel_cells) != 1:
        raise SystemExit(f"eval notebook changed: setup {setup}, KERNEL_SOURCES {kernel_cells}")
    cells = cells[: setup[0] + 1]
    source = "".join(cells[kernel_cells[0]]["source"])
    old = "KERNEL_SOURCES = ['nancyadhiambo/arc3-sft-train-v1']\n"
    if source.count(old) != 1:
        raise SystemExit("eval notebook's KERNEL_SOURCES line changed")
    cells[kernel_cells[0]]["source"] = source.replace(
        old, f"KERNEL_SOURCES = [{args.train_kernel!r}, {DATA_KERNEL!r}]\n").splitlines(keepends=True)

    constants = (f"LABEL = {args.label!r}\nTRAIN_KERNEL = {args.train_kernel!r}\nHELDOUT_NAME = {HELDOUT_NAME!r}\n"
                 f"PROMPTS = {PROMPTS}\nCONCURRENCY = {CONCURRENCY}\nMAX_TOKENS = {MAX_TOKENS}\n"
                 f"PASS_ACT_DELTA = {PASS_ACT_DELTA}\nPASS_TOOLCALL_DROP = {PASS_TOOLCALL_DROP}\n"
                 f"ARC_COLOR_MAP = {sft_data.ARC_COLOR_MAP!r}\n")
    proxy = constants + PROXY
    compile(proxy, "proxy cell", "exec")
    intro = (f"# ARC-AGI-3 SFT behavioural gate -- {args.label}\n\nDoes the adapter from `{args.train_kernel}` still "
             f"inspect before it acts? {PROMPTS} held-out public-game prompts to the base model and the adapter, "
             f"same seed. PASS if the adapter's act share is at most {PASS_ACT_DELTA:.0%} above the base model's "
             f"and its tool-call share at most {PASS_TOOLCALL_DROP:.0%} below.\n\n"
             "Built by `kaggle_sft_proxy/build_notebook.py` -- do not edit by hand.")
    cells[0] = {"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)}
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": proxy.splitlines(keepends=True)})
    base["cells"] = cells

    out_dir = HERE / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    notebook_path = out_dir / f"sft-proxy-{args.label}.ipynb"
    notebook_path.write_text(json.dumps(base, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")

    meta = json.loads(EVAL_META.read_text(encoding="utf-8"))
    meta.update({"id": f"nancyadhiambo/arc3-sft-proxy-{args.label}", "title": f"arc3-sft-proxy-{args.label}",
                 "code_file": notebook_path.name, "kernel_sources": [args.train_kernel, DATA_KERNEL]})
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {notebook_path.relative_to(REPO)} ({len(cells)} cells) and kernel-metadata.json: "
          f"adapter from {args.train_kernel}, prompts from {DATA_KERNEL}; gate act<=+{PASS_ACT_DELTA}, "
          f"tool-call>=-{PASS_TOOLCALL_DROP}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
