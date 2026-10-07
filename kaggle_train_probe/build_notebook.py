"""Build the Flash-Next training probe: can the production model be LoRA-trained on Kaggle's own RTX PRO 6000?

    python kaggle_train_probe/build_notebook.py
    python kaggle_train_probe/_local_validate.py

Why: STAGE1_PLAN.md assumed Flash-Next needs a rented 8-GPU node. HARNESS_AND_MODEL.md found that the Intel
W4A16 checkpoint we serve keeps everything except the routed experts in BF16, that transformers >= 5.19 ships
`qwen4_exp` with gradient checkpointing and an off-GPU n-gram table, and that auto-round's triton kernel has a
backward. If that holds on the card, Stage 1 runs here, and a LoRA on the BF16 modules merges with no
re-quantization.

Base: the `solvedmem-truth-sched` arm's notebook, cut after the SGLang launcher (as kaggle_g0f does), so the
probe sees exactly the serving stack and model files the scored notebook uses. Then:
  1. ref_capture.py  -- SGLang's prompt length and greedy tokens (+ log-probs) on 3 real harness requests
  2. stop SGLang     -- the whole card is needed for training
  3. unpack wheels   -- transformers 5.19 etc. onto PYTHONPATH, ahead of Franzen's venv (left untouched)
  4. train_probe.py  -- load, reference match, forward/train sweeps, multimodal step, merge check
  5. verdict
Inference + 6 optimizer steps on a throwaway adapter. No submission, no game is played.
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
SLUG = "arc3-train-probe"
STATES_KERNEL = "nancyadhiambo/arc3-g0f-states"
WHEELS_DATASET = "nancyadhiambo/arc3-train-wheels"
WHEELS_DIR = HERE / "wheels"
REQUIRED_WHEELS = ("transformers-5.19.0", "tokenizers-0.23", "peft-", "accelerate-", "auto_round-0.16",
                   "py_cpuinfo-", "fla_core-", "flash_linear_attention-")
# Three real requests from the G0-F states, ~5K / ~15K / ~25K rendered tokens (picked by _local_validate.py's
# rendering of data/g0f/kaggle_states/states.jsonl; it fails if any id is missing or its length moved).
REF_IDS = {
    "notebooks__nancyadhiambo__franzen-solvedmem-truth-sched-rerun/wa30-ee6fef47_p0_requests.jsonl/1": 5480,
    "notebooks__nancyadhiambo__franzen-solvedmem-truth-sched-rerun/sc25-635fd71a_p0_requests.jsonl/6": 16177,
    "notebooks__nancyadhiambo__franzen-solvedmem-truth-sched-rerun/ka59-38d34dbb_p0_requests.jsonl/4": 25419,
}
LENGTHS = "4096,8192,16384,32768"
FORWARD_LENGTHS = "16384,32768,65536"
TRAIN_TIMEOUT_S = 3 * 3600

SOURCES = {name: (HERE / name).read_text(encoding="utf-8") for name in ("render.py", "ref_capture.py", "train_probe.py")}

SETUP = r'''# --- probe files: written verbatim from the repo by build_notebook.py ---
import json, os, signal, subprocess, sys, time, zipfile
from pathlib import Path

PROBE_DIR = WORKING_DIR / "probe"
PROBE_DIR.mkdir(parents=True, exist_ok=True)
for name, text in PROBE_SOURCES.items():
    (PROBE_DIR / name).write_text(text, encoding="utf-8")
PROBE_REFS = PROBE_DIR / "refs.json"
PROBE_OUT = PROBE_DIR / "probe_result.json"
TRAIN_SITE = Path("/tmp/train-site")
print("probe files:", sorted(PROBE_SOURCES), "->", PROBE_DIR)
'''

REF = r'''# --- 1. SGLang reference on real harness requests (the server launched above) ---
env = dict(os.environ, PROBE_DIR=str(PROBE_DIR), PROBE_REFS=str(PROBE_REFS), MODEL_DIR=str(MODEL_DIR),
           PROBE_REF_IDS=json.dumps(PROBE_REF_IDS), SERVER_ROOT=f"http://127.0.0.1:{SERVED_MODEL_PORT}",
           SERVED_MODEL_NAME=SERVED_MODEL_NAME)
env.pop("PYTHONPATH", None)
t0 = time.time()
ref_run = subprocess.run([PYTHON, str(PROBE_DIR / "ref_capture.py")], env=env, text=True, capture_output=True)
print(ref_run.stdout[-6000:])
if ref_run.returncode:
    print(ref_run.stderr[-6000:])
print(f"ref_capture rc={ref_run.returncode} in {time.time() - t0:.0f}s")
'''

STOP = r'''# --- 2. stop SGLang: training needs the whole card ---
try:
    os.killpg(proc.pid, signal.SIGTERM)
except Exception as exc:
    print("killpg:", exc)
for _ in range(60):
    if proc.poll() is not None:
        break
    time.sleep(2)
else:
    os.killpg(proc.pid, signal.SIGKILL)
subprocess.run(["pkill", "-9", "-f", "sglang"], check=False)
for _ in range(60):
    used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip()
    if used and float(used.splitlines()[0]) < 2000:
        break
    time.sleep(5)
print(f"SGLang stopped; GPU memory used now {used} MiB")
print(subprocess.run(["free", "-g"], capture_output=True, text=True).stdout)
'''

INSTALL = r'''# --- 3. training wheels onto PYTHONPATH (Franzen's venv is not modified) ---
wheels = next((p.parent for p in Path("/kaggle/input").rglob("auto_round-*.whl")), None)
assert wheels is not None, "arc3-train-wheels not mounted"
TRAIN_SITE.mkdir(parents=True, exist_ok=True)
for whl in sorted(wheels.glob("*.whl")):
    with zipfile.ZipFile(whl) as zf:
        zf.extractall(TRAIN_SITE)
    print("unpacked", whl.name)
train_env = dict(os.environ, PYTHONPATH=str(TRAIN_SITE), MODEL_DIR=str(MODEL_DIR), PROBE_OUT=str(PROBE_OUT),
                 PROBE_REFS=str(PROBE_REFS), PROBE_LENGTHS=PROBE_LENGTHS, PROBE_FORWARD_LENGTHS=PROBE_FORWARD_LENGTHS,
                 HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="NO",
                 PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")

# flash-linear-attention is ~10x faster than the reference torch path, but a kernel that fails to compile would
# kill the probe mid-run. Try it on a toy problem first; if it fails, remove it and fall back to torch.
FLA_TEST = """
import torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
B, T, H, K, V = 1, 256, 4, 128, 128
q, k = (torch.randn(B, T, H, K, device='cuda', dtype=torch.bfloat16) for _ in range(2))
v = torch.randn(B, T, H, V, device='cuda', dtype=torch.bfloat16)
g = -torch.rand(B, T, H, device='cuda', dtype=torch.float32)
beta = torch.rand(B, T, H, device='cuda', dtype=torch.bfloat16)
q.requires_grad_(); v.requires_grad_()
o, _ = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
o.float().sum().backward()
print('fla ok', tuple(o.shape), bool(torch.isfinite(q.grad).all()))
"""
fla_run = subprocess.run([PYTHON, "-c", FLA_TEST], env=train_env, text=True, capture_output=True, timeout=900)
print(fla_run.stdout[-800:], fla_run.stderr[-1500:] if fla_run.returncode else "")
FLA_OK = fla_run.returncode == 0
if not FLA_OK:
    import shutil
    for name in ("fla", "fla_core", "flash_linear_attention"):
        for p in TRAIN_SITE.glob(f"{name}*"):
            shutil.rmtree(p, ignore_errors=True)
    print("fla self-test FAILED: removed; transformers will use the torch reference path")
print("FLA_OK =", FLA_OK)
'''

TRAIN = r'''# --- 4. the probe proper ---
t0 = time.time()
with open(PROBE_DIR / "train_probe.log", "w") as log:
    child = subprocess.Popen([PYTHON, str(PROBE_DIR / "train_probe.py")], env=train_env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in child.stdout:
        log.write(line)
        if line.startswith("===") or "Error" in line or "error" in line[:80] or "Traceback" in line:
            print(line.rstrip()[-300:], flush=True)
        if time.time() - t0 > PROBE_TIMEOUT_S:
            child.kill()
            print("probe timed out", flush=True)
            break
    child.wait()
print(f"train_probe rc={child.returncode} in {(time.time() - t0) / 60:.1f} min")
'''

VERDICT = r'''# --- 5. verdict ---
R = json.loads(PROBE_OUT.read_text()) if PROBE_OUT.exists() else {"fatal": "no result file"}
print(json.dumps(R, indent=1, default=str)[:20000])
print("\n" + "=" * 78)
load = R.get("load") or {}
print("versions        :", R.get("versions"))
print("load            :", "OK" if load else "FAILED", "| gpu", (load.get("gpu") or {}).get("used_gb"), "GB | host",
      load.get("host"), "| backend", load.get("used_backends"))
print("ngram table     :", load.get("ngram_table"))
for r in R.get("reference") or []:
    print("reference       :", r.get("id", "")[-40:], "| prompt hf/served", r.get("hf_prompt_tokens"), "/",
          r.get("served_prompt_tokens"), "| argmax agree", r.get("argmax_agree"), "| lp mae", r.get("logprob_mae"),
          "| err" if r.get("error") else "")
for r in R.get("forward") or []:
    print("forward (nograd):", r)
for r in R.get("train") or []:
    print("train step      :", {k: r.get(k) for k in ("tokens", "seconds", "peak_gb", "tokens_per_s",
                                                       "lora_tensors_with_grad", "lora_tensors", "oom", "error")})
print("multimodal step :", {k: (R.get("multimodal") or {}).get(k) for k in ("tokens", "images", "seconds", "peak_gb", "oom", "error")})
print("merge           :", R.get("merge"))
print("lora            :", {k: (R.get("lora") or {}).get(k) for k in ("targets", "kinds", "trainable_params")})
print("fatal           :", (R.get("fatal") or "")[-1500:])
'''


def build() -> tuple[dict, dict]:
    nb, meta = fbn.build(ARM, "submit", verbose=False)
    cells = nb["cells"]
    launcher = [i for i, c in enumerate(cells) if c.get("cell_type") == "code" and "CFG = dict(" in fbn.cell_text(c)]
    if len(launcher) != 1:
        raise SystemExit(f"launcher cell not found: {launcher}")
    cells = cells[: launcher[0] + 1]
    constants = (f"PROBE_SOURCES = {json.dumps(SOURCES)}\n"
                 f"PROBE_REF_IDS = {json.dumps(list(REF_IDS))}\n"
                 f"PROBE_LENGTHS = {LENGTHS!r}\nPROBE_FORWARD_LENGTHS = {FORWARD_LENGTHS!r}\n"
                 f"PROBE_TIMEOUT_S = {TRAIN_TIMEOUT_S}\n")
    probe_cells = [constants + SETUP, REF, STOP, INSTALL, TRAIN, VERDICT]
    for i, code in enumerate(probe_cells):
        compile(code, f"probe cell {i}", "exec")
    intro = ("# ARC-AGI-3 -- can Qwen3.8-Flash-Next be fine-tuned on this card?\n\n"
             "Franzen's serving stack (the `solvedmem-truth-sched` arm) up to the SGLang launch. SGLang answers three "
             "real harness requests as the reference, is stopped, and transformers 5.19 then loads the same Intel "
             "W4A16 checkpoint for a LoRA training probe: reference match, memory and speed per context length, "
             "one multimodal step, and an exact merge check. No game is played and nothing is submitted.\n\n"
             "Built by `kaggle_train_probe/build_notebook.py` -- do not edit by hand.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)}] + cells
    for code in probe_cells:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": code.splitlines(keepends=True)})
    nb["cells"] = cells
    meta = {**meta, "id": f"{fbn.OWNER}/{SLUG}", "title": SLUG,
            "dataset_sources": sorted(set(meta.get("dataset_sources", [])) | {WHEELS_DATASET}),
            "kernel_sources": [STATES_KERNEL]}
    return nb, meta


def main() -> int:
    nb, meta = build()
    (HERE / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    (HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote kaggle_train_probe/notebook.ipynb ({len(nb['cells'])} cells) + kernel-metadata.json id={meta['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
