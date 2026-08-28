"""Generate the Track C feasibility probe notebook.

WHY THIS EXISTS. Before building test-time training we need three facts, and getting them wrong
costs weeks rather than an hour.

WHAT RUN 1 TAUGHT US (both failures were configuration, not physics):
  * `competition_sources` was empty, so Kaggle gave us a P100 (16 GB, cc 6.0) instead of the
    RTX Pro 6000 -- the RTX is reserved for ARC-AGI-3 notebooks. vLLM then refused to start at
    all ("compressed-tensors ... Minimum capability: 70"). Every measurement was meaningless.
  * transformers was 4.57.6 / 5.0.0, and the checkpoint's model_type is `qwen3_5`, which needs
    >=5.2 (>=5.8.1 for Qwen3.6 checkpoints).

AND THE CONSTRAINT THAT FOLLOWED: adding `competition_sources` makes Kaggle reject
`enable_internet: true`. The competition source is what unlocks the RTX Pro 6000, so
**the RTX Pro 6000 is always offline** -- which is also true of the scored rerun. Hence the
`arc3-ttt-training-wheels` dataset and `pip install --no-index` below.

TWO DESIGNS ARE TESTED, CHEAPEST FIRST:
  PATH A  stop vLLM -> train -> restart with the adapter. Frees the whole 96 GB, so no 4-bit and
          no FP8->4-bit conversion. Costs ~2 min of restart against a 9 h run. This is the design
          to prefer if it fits.
  PATH B  a 4-bit trainable copy CO-RESIDENT with a serving vLLM. Adapters swap in seconds, but
          vLLM must give up KV cache -- i.e. concurrency -- to make room.

Usage:  python kaggle_ttt_probe/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "ttt_probe.ipynb"

CELL_SETUP = r'''
import subprocess, sys, os, time, json, gc, glob, urllib.request
from pathlib import Path

# --- offline install: the RTX Pro 6000 has no internet (see module docstring) ---------
#
# Locate by a file UNIQUE to our wheelhouse. Globbing for transformers-*.whl matched the vLLM
# wheelhouse instead (it ships transformers 4.57.6), so the install silently pulled the old
# version and the run died on the version assert. peft only exists in ours.
WHEELS = None
for base in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
    if base.exists():
        for p in base.rglob("peft-*.whl"):
            WHEELS = p.parent
            break
        if WHEELS:
            break
print("training wheelhouse:", WHEELS)
assert WHEELS is not None, "arc3-ttt-training-wheels not mounted"
have = sorted(f.name.split("-")[0] for f in WHEELS.glob("*.whl"))
print("wheels present:", have)
for need in ("transformers", "peft", "compressed_tensors", "bitsandbytes"):
    assert any(h == need for h in have), f"{need} missing from {WHEELS}"

# --no-deps deliberately. With --no-index, pip fails the WHOLE transaction if any transitive
# dependency is absent -- that killed two runs (missing loguru, then a resolver conflict). The
# wheelhouse was built from the wheels' own Requires-Dist, verified closed against the Kaggle
# base image, so we install exactly what we shipped and let pip resolve nothing.
t0 = time.time()
wheel_files = sorted(str(p) for p in WHEELS.glob("*.whl"))
proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index",
                       "--no-deps", "--upgrade", *wheel_files],
                      capture_output=True, text=True)
print(f"install: {time.time() - t0:.0f}s  rc={proc.returncode}")
if proc.returncode != 0:
    print(proc.stdout[-1500:], proc.stderr[-1500:])

import transformers
print("transformers", transformers.__version__)
major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
assert (major, minor) >= (5, 8), f"transformers {transformers.__version__} cannot load qwen3_5"

import torch
props = torch.cuda.get_device_properties(0)
TOTAL_GB = props.total_memory / 1e9
print(f"GPU: {props.name}  {TOTAL_GB:.1f} GB  cc {props.major}.{props.minor}")
assert props.major >= 7, f"wrong GPU ({props.name} cc {props.major}.{props.minor}); need RtxPro6000"
assert TOTAL_GB > 40, f"wrong GPU ({TOTAL_GB:.0f} GB); expected ~96 GB"


def vram(tag):
    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 1e9
    print(f"  [VRAM] {tag:<38} used {used:6.1f}  free {free/1e9:6.1f} GB")
    return used


FP8 = None
for base in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
    if base.exists():
        for p in base.rglob("config.json"):
            if "fp8" in str(p).lower() or "vrfai" in str(p).lower():
                FP8 = p.parent
                break
print("served checkpoint:", FP8)
assert FP8 is not None
print("model_type:", json.loads((FP8 / "config.json").read_text()).get("model_type"))

RESULT = {"gpu": props.name, "gpu_gb": TOTAL_GB, "transformers": transformers.__version__}
vram("baseline")
'''

CELL_PATH_A = r'''
# ---- PATH A: train with vLLM NOT running (stop -> train -> restart) -------------------
# Preferred design. The whole 96 GB is available, so no 4-bit and no FP8->4-bit conversion.
from transformers import AutoModelForCausalLM, CompressedTensorsConfig
from peft import LoraConfig, get_peft_model

# Run 7 attached LoRA fine (10.5M params) but died in the forward pass on
#   "expected mat1 and mat2 to have the same dtype: BFloat16 != Float8_e4m3fn".
# Cause: `dtype=torch.bfloat16` sets the COMPUTE dtype but leaves the checkpoint's weights
# compressed, so bf16 adapters meet FP8 base weights in the matmul. transformers' own docs for
# CompressedTensorsConfig name the fix: dequantize=True "dequantizes back to the model dtype
# (e.g. BF16) at load time, which is what fine-tuning ... needs". (`run_compressed=False` is
# the deprecated spelling of the same switch.)
# Cost: the resident model roughly doubles, 35.7 GB FP8 -> ~72 GB bf16, which is why this path
# requires vLLM to be stopped.
pathA = {}
try:
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(FP8), dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=CompressedTensorsConfig(dequantize=True))
    pathA["load_seconds"] = round(time.time() - t0)
    pathA["vram_loaded"] = vram("PATH A: model loaded (bf16, dequantized)")
    wd = next(p.dtype for n, p in model.named_parameters() if n.endswith("q_proj.weight"))
    pathA["base_weight_dtype"] = str(wd)
    print(f"  base q_proj weight dtype: {wd}   (must NOT be float8_e4m3fn)")

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pathA["trainable_params"] = trainable
    print(f"  trainable params: {trainable/1e6:.1f}M")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    model.train()
    for seq in (2048, 4096):
        ids = torch.randint(0, 1000, (1, seq), device="cuda")
        torch.cuda.synchronize(); t0 = time.time()
        out = model(input_ids=ids, labels=ids)
        out.loss.backward(); opt.step(); opt.zero_grad()
        torch.cuda.synchronize()
        dt = time.time() - t0
        pathA[f"step_seconds_seq{seq}"] = round(dt, 2)
        print(f"  seq {seq}: {dt:.2f}s   loss {out.loss.item():.3f}")
        vram(f"PATH A: after step seq{seq}")
    pathA["ok"] = True

    adapter = "/kaggle/working/probe_adapter"
    model.save_pretrained(adapter)
    pathA["adapter_files"] = os.listdir(adapter)
except Exception as exc:
    pathA["ok"] = False
    pathA["error"] = repr(exc)[:500]
    print("PATH A FAILED:", pathA["error"])

RESULT["path_A_train_without_vllm"] = pathA

# free everything before Path B
for name in ("model", "opt", "out", "ids"):
    if name in dir():
        del globals()[name]
gc.collect(); torch.cuda.empty_cache()
vram("after freeing Path A")
'''

CELL_SYNTH = r'''
# ---- a no-op adapter, so Q3 is answerable even if Path A fell over --------------------
# Q3 ("will vLLM 0.19 take an adapter at runtime?") is the question that actually decides the
# Track C design, and seven probe runs have never reached it -- it sits behind Path A producing
# an adapter AND vLLM booting. Decouple it: a LoRA adapter is just two tensors per target
# module, and their names/shapes can be read from the checkpoint's safetensors headers without
# loading a single weight. B is zeros (that is PEFT's own init), so the adapter is a
# mathematical no-op: if generation output is unchanged, it loaded and applied cleanly.
import struct
from safetensors.torch import save_file

R = 16
SYNTH = Path("/kaggle/working/synth_adapter")
SYNTH.mkdir(exist_ok=True)

# safetensors header = u64 little-endian length, then that many bytes of JSON carrying every
# tensor's shape. Cheap to read, and exact -- no guessing at VLM vs text-only layer naming.
shapes = {}
for st in sorted(FP8.glob("*.safetensors")):
    with open(st, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        head = json.loads(fh.read(n))
    for key, meta in head.items():
        if key != "__metadata__" and "shape" in meta:
            shapes[key] = meta["shape"]

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
tensors, mods = {}, set()
for key, shape in shapes.items():
    if not key.endswith(".weight") or len(shape) != 2:
        continue
    mod = key[: -len(".weight")]
    leaf = mod.rsplit(".", 1)[-1]
    if leaf not in TARGETS or "self_attn" not in mod:
        continue
    if any(v in mod for v in ("visual", "vision")):   # text tower only
        continue
    out_f, in_f = shape
    stem = f"base_model.model.{mod}"
    tensors[f"{stem}.lora_A.weight"] = torch.randn(R, in_f, dtype=torch.bfloat16) * 0.01
    tensors[f"{stem}.lora_B.weight"] = torch.zeros(out_f, R, dtype=torch.bfloat16)
    mods.add(leaf)

save_file(tensors, str(SYNTH / "adapter_model.safetensors"))
(SYNTH / "adapter_config.json").write_text(json.dumps({
    "peft_type": "LORA", "task_type": "CAUSAL_LM",
    "base_model_name_or_path": str(FP8),
    "r": R, "lora_alpha": 32, "lora_dropout": 0.0,
    "target_modules": sorted(mods), "bias": "none", "fan_in_fan_out": False,
    "inference_mode": True, "modules_to_save": None, "init_lora_weights": True,
    "use_rslora": False, "use_dora": False, "revision": None,
    "layers_to_transform": None, "layers_pattern": None,
    "rank_pattern": {}, "alpha_pattern": {}, "megatron_config": None,
    "megatron_core": "megatron.core", "loftq_config": {},
}, indent=1))

RESULT["synth_adapter"] = {"modules": sorted(mods), "tensors": len(tensors),
                           "layers": len(tensors) // (2 * max(len(mods), 1))}
print(f"synthetic adapter: {len(tensors)} tensors over {sorted(mods)}")
'''

CELL_BOOT_MATRIX = r'''
# ---- which vLLM configuration actually boots? ----------------------------------------
# Run 8 segfaulted inside flashinfer's autotuner (cudnn_frontend), immediately after
# "Capping cudagraph capture sizes ... to fit Mamba cache blocks". That is NOT memory: KV cache
# had already been sized at 16.52 GiB. Qwen3.6-27B is a HYBRID Mamba+attention model, and the
# probe's launch differed from the production one in four ways -- the load-bearing difference
# being --enable-lora, which production has never used. So stop varying four things at once and
# boot a matrix, cheapest-to-interpret first, stopping at the first success.
vllm_site = "/kaggle/working/vllm-site-packages"
vw = None
for base in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
    if base.exists():
        for p in base.rglob("requirements.lock"):
            vw = p.parent
            break
if vw:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index",
                    "--find-links", str(vw), "-r", str(vw / "requirements.lock"),
                    "--target", vllm_site, "--upgrade", "--no-warn-conflicts",
                    "--only-binary", ":all:", "--no-compile"], check=False)

PORT = 1234
CUDA_LIB = "/usr/local/nvidia/lib64"   # flashinfer JITs against libcuda; not on the default path
env = os.environ.copy()
env["PYTHONPATH"] = vllm_site + os.pathsep + env.get("PYTHONPATH", "")
for var in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
    env[var] = os.pathsep.join(
        [CUDA_LIB, *[e for e in env.get(var, "").split(os.pathsep) if e and e != CUDA_LIB]])
# Exactly what production sets (framework/kaggle.py: vllm_env).
env.update({"USE_TF": "0", "TRANSFORMERS_NO_TF": "1",
            "TRANSFORMERS_NO_TORCHVISION": "1", "VLLM_NO_USAGE_STATS": "1"})
# Run 9 booted WITH --enable-lora (445s, KV 43.36 GiB) and then got 404 on
# POST /v1/load_lora_adapter. A 404 is the ROUTE not existing, not the adapter being rejected:
# vLLM only mounts the runtime LoRA endpoints when this is set. Without it, hot-swapping is
# impossible and Track C would have to merge + restart vLLM once per wave.
env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"

# Production's proven-good argument set, verbatim from framework/kaggle.py:start_vllm_server.
# Note it passes NO --gpu-memory-utilization (so vLLM's 0.9 default) and max-model-len 65536.
PROD = ["--tensor-parallel-size", "1", "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder", "--generation-config", "vllm",
        "--enable-prefix-caching", "--default-chat-template-kwargs",
        '{"preserve_thinking": true}', "--reasoning-parser", "qwen3",
        "--max-model-len", "65536"]


def boot(tag, extra, timeout=1500):
    """Start vLLM with production args + `extra`; return (ready, detail). Always cleans up."""
    logp = f"/kaggle/working/vllm-{tag}.log"
    log = open(logp, "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
         "--model", str(FP8), "--served-model-name", "probe",
         "--host", "127.0.0.1", "--port", str(PORT), *PROD, *extra],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    t0, ready, detail = time.time(), False, ""
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            body = open(logp, errors="replace").read()
            detail = "segfault" if "Segfault encountered" in body else f"exit {proc.returncode}"
            for line in reversed(body.splitlines()):
                if "Error" in line or "error:" in line:
                    detail += " | " + line.strip()[-160:]
                    break
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                if r.status == 200:
                    ready, detail = True, f"booted in {time.time()-t0:.0f}s"
                    break
        except Exception:
            time.sleep(5)
    else:
        detail = "timeout"
    print(f"  [{tag}] {'READY' if ready else 'FAILED'}: {detail}")
    return ready, detail, proc


# Order: the config we WANT first; then progressively subtract, so whatever passes tells us
# exactly which flag is fatal. The no-LoRA control is last -- if even that fails, the problem is
# our environment rather than LoRA, and Path A's wheels are the suspect.
MATRIX = [
    ("lora",        ["--enable-lora", "--max-lora-rank", "16"]),
    ("lora_eager",  ["--enable-lora", "--max-lora-rank", "16", "--enforce-eager"]),
    ("nolora",      []),
]
boots, live, live_tag = {}, None, None
for tag, extra in MATRIX:
    ready, detail, proc = boot(tag, extra)
    boots[tag] = {"ready": ready, "detail": detail, "args": extra}
    if ready:
        live, live_tag = proc, tag
        break
    try:
        proc.kill(); proc.wait(timeout=60)
    except Exception:
        pass
    gc.collect(); torch.cuda.empty_cache(); time.sleep(20)
    vram(f"after killing {tag}")

RESULT["boot_matrix"] = boots
RESULT["live_config"] = live_tag
print("\nlive config:", live_tag)
'''

CELL_PATH_B = r'''
# ---- PATH B: 4-bit trainable copy CO-RESIDENT with a serving vLLM ---------------------
# Only needed if we want adapters to swap in seconds instead of a ~2 min vLLM restart.
#
# Run 7 booted the engine but died with 0.38 GiB left for KV against 0.67 GiB needed: at
# util 0.45 (=45.9 GB) the 35.7 GB model plus ~10 GB of engine overhead consumed the budget.
# 0.62 gives ~63 GB, i.e. ~17 GB of KV, and still leaves ~39 GB for the trainable copy.
GPU_UTIL = 0.62
PORT = 1234
pathB = {"gpu_util_for_vllm": GPU_UTIL}

vllm_site = "/kaggle/working/vllm-site-packages"
vw = None
for base in (Path("/kaggle/input"), Path("/kaggle/input/datasets")):
    if base.exists():
        for p in base.rglob("requirements.lock"):
            vw = p.parent
            break
if vw:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index",
                    "--find-links", str(vw), "-r", str(vw / "requirements.lock"),
                    "--target", vllm_site, "--upgrade", "--no-warn-conflicts",
                    "--only-binary", ":all:", "--no-compile"], check=False)

env = os.environ.copy()
env["PYTHONPATH"] = vllm_site + os.pathsep + env.get("PYTHONPATH", "")
# flashinfer JIT-compiles kernels at startup and links against libcuda, which is NOT on the
# default linker path in the Kaggle GPU image -- probe run 6 died on
# "/usr/bin/ld: cannot find -lcuda". The production notebook prepends this in cell 2; the probe
# has to do the same for the subprocess it spawns.
CUDA_LIB = "/usr/local/nvidia/lib64"
env["LIBRARY_PATH"] = os.pathsep.join(
    [CUDA_LIB, *[e for e in env.get("LIBRARY_PATH", "").split(os.pathsep) if e and e != CUDA_LIB]]
)
env["LD_LIBRARY_PATH"] = os.pathsep.join(
    [CUDA_LIB, *[e for e in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if e and e != CUDA_LIB]]
)
print("LIBRARY_PATH for vLLM:", env["LIBRARY_PATH"][:120])
log = open("/kaggle/working/vllm-probe.log", "w")
proc = subprocess.Popen(
    [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
     "--model", str(FP8), "--served-model-name", "probe",
     "--host", "127.0.0.1", "--port", str(PORT),
     "--gpu-memory-utilization", str(GPU_UTIL), "--max-model-len", "8192",
     "--enable-lora", "--max-lora-rank", "32"],
    stdout=log, stderr=subprocess.STDOUT, env=env)

ready = False
deadline = time.time() + 1200
while time.time() < deadline:
    if proc.poll() is not None:
        print("vLLM died; tail of log:")
        print(open("/kaggle/working/vllm-probe.log").read()[-2500:])
        break
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        time.sleep(5)
pathB["vllm_ready"] = ready
print("vLLM ready:", ready)
if ready:
    pathB["vram_after_vllm"] = vram("PATH B: vLLM serving")

RESULT["path_B_coresident_4bit"] = pathB
'''

CELL_HOTLOAD = r'''
# ---- Q3: can vLLM take an adapter at runtime? ----------------------------------------
# THE decisive cell: it decides whether Track C swaps adapters in seconds or has to pay a
# ~2 min vLLM restart per wave. Runs BEFORE the 4-bit attempt, because a co-resident OOM can
# take the engine down with it and we are not losing this answer for an eighth run.
# Accepting the POST is not proof -- vLLM can register an adapter and still fail at generation
# -- so we generate through it and require a real completion back.


def post(path, payload, timeout=300):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode()
    return r.status, body


hot = {}
# Path A's real trained adapter is preferred; the no-op synthetic one is the fallback so the
# question still gets answered if training failed.
adapter = next((p for p in ("/kaggle/working/probe_adapter", "/kaggle/working/synth_adapter")
                if Path(p, "adapter_config.json").exists()), None)
hot["adapter_used"] = adapter
hot["live_config"] = RESULT.get("live_config")
if RESULT.get("live_config") and adapter:
    # NOT "probe": that is the --served-model-name, so a request would be ambiguous between the
    # base model and the adapter and a "pass" would prove nothing.
    LORA_NAME = "probe_lora"


    def generate(model):
        _, body = post("/v1/completions", {"model": model, "prompt": "2 + 2 =",
                                           "max_tokens": 12, "temperature": 0.0})
        return json.loads(body)["choices"][0]["text"]


    hot["base_generation"] = generate("probe")   # before any adapter exists
    try:
        hot["load_status"], _ = post("/v1/load_lora_adapter",
                                     {"lora_name": LORA_NAME, "lora_path": adapter})
        hot["loaded"] = True
        print("load_lora_adapter accepted:", hot["load_status"])
    except Exception as exc:
        hot["loaded"] = False
        hot["error"] = repr(exc)[:400]
        print("hot-load rejected:", hot["error"])

    if hot.get("loaded"):
        try:
            t0 = time.time()
            hot["adapter_generation"] = generate(LORA_NAME)
            hot["generate_seconds"] = round(time.time() - t0, 1)
            hot["ok"] = True
            # The synthetic adapter is B=0, i.e. mathematically a no-op, so a correctly applied
            # adapter must reproduce the base output EXACTLY. A mismatch means it is being
            # applied wrongly; a match means the whole path works end to end.
            hot["matches_base"] = hot["adapter_generation"] == hot["base_generation"]
            print(f"GENERATED THROUGH ADAPTER in {hot['generate_seconds']}s")
            print(f"  base   : {hot['base_generation']!r}")
            print(f"  adapter: {hot['adapter_generation']!r}")
            print(f"  no-op adapter reproduces base exactly: {hot['matches_base']}")
        except Exception as exc:
            hot["ok"] = False
            hot["generate_error"] = repr(exc)[:400]
            print("adapter registered but generation FAILED:", hot["generate_error"])
else:
    hot["ok"] = False
    hot["skipped"] = "no vLLM config booted, or no adapter"
RESULT["hot_load"] = hot
'''

CELL_VERDICT9 = r'''
print("=" * 78)
print("TRACK C PROBE v9 VERDICT")
print("=" * 78)
print(json.dumps(RESULT, indent=2, default=str))

B, H = RESULT["boot_matrix"], RESULT["hot_load"]
print("\n" + "-" * 78)
print("  Q2  train with vLLM stopped          : PASS (run 8: 1.77s/step @4096, 60 GB)")
for tag, r in B.items():
    print(f"      boot [{tag:<10}]                 : {'READY' if r['ready'] else 'FAILED'}"
          f"  {r['detail'][:70]}")
print(f"  Q3  adapter hot-load + generate      : {'PASS' if H.get('ok') else 'FAIL'}")
if H.get("ok"):
    print(f"      no-op adapter reproduces base    : {H.get('matches_base')}")

print()
if H.get("ok"):
    print("  -> TRACK C GREEN. Train with vLLM stopped, hot-load the adapter into the running")
    print(f"     engine (config '{RESULT['live_config']}'). No restart per wave.")
    if not H.get("matches_base"):
        print("     WARNING: a B=0 adapter changed the output -- it is being applied wrongly.")
elif B.get("nolora", {}).get("ready"):
    print("  -> LoRA serving is UNAVAILABLE on this hybrid-Mamba model, but plain serving works.")
    print("     Track C must MERGE the adapter into the weights and restart vLLM each wave.")
    print("     Costs a full model reload per wave (~4 min x3) -- still affordable in 9 h.")
elif not any(r["ready"] for r in B.values()):
    print("  -> NOTHING booted, including the production control. The training wheels are")
    print("     contaminating the vLLM environment; install them into a separate --target.")
else:
    print("  -> Partial. See which flag flipped it above.")

json.dump(RESULT, open("/kaggle/working/probe_result.json", "w"), indent=2, default=str)
print("\nwrote /kaggle/working/probe_result.json")
'''

CELL_4BIT = r'''
# ---- Q1: does a 4-bit trainable copy fit ALONGSIDE the serving engine? ----------------
# Runs last: it is the most likely thing to OOM, and by now Q3 is already recorded.
# bitsandbytes may simply refuse an already-quantized checkpoint; that is a real answer too,
# and it would mean co-residency needs a separately shipped bf16/4-bit checkpoint.
four = {}
if RESULT["path_B_coresident_4bit"].get("vllm_ready"):
    try:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        m4 = AutoModelForCausalLM.from_pretrained(
            str(FP8), quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0})
        four["vram_with_4bit"] = vram("+ 4-bit trainable copy, vLLM still up")
        four["ok"] = True
    except Exception as exc:
        four["ok"] = False
        four["error"] = repr(exc)[:500]
        print("4-bit co-residency FAILED:", four["error"])
else:
    four["ok"] = False
    four["skipped"] = "vLLM not ready"
RESULT["coresident_4bit"] = four
'''

CELL_VERDICT = r'''
print("=" * 78)
print("TRACK C PROBE VERDICT")
print("=" * 78)
print(json.dumps(RESULT, indent=2, default=str))

A = RESULT["path_A_train_without_vllm"]
B = RESULT["path_B_coresident_4bit"]
H = RESULT["hot_load"]
F = RESULT.get("coresident_4bit", {})

print("\n" + "-" * 78)
print(f"  Q2  PATH A train with vLLM stopped   : {'PASS' if A.get('ok') else 'FAIL'}")
if A.get("ok"):
    s = A.get("step_seconds_seq4096")
    print(f"          one step @4096 tok           : {s}s")
    if s:
        print(f"          ~500 examples x 1 epoch      : {500*s/60:.0f} min per training event")
print(f"      vLLM boots at util {B.get('gpu_util_for_vllm')}          : "
      f"{'PASS' if B.get('vllm_ready') else 'FAIL'}")
print(f"  Q3  adapter hot-load + generate      : {'PASS' if H.get('ok') else 'FAIL'}"
      f"   (adapter: {H.get('adapter_used')})")
print(f"  Q1  4-bit copy co-resident w/ vLLM   : {'PASS' if F.get('ok') else 'FAIL'}")

print()
if A.get("ok") and H.get("ok"):
    print("  -> Track C VIABLE, best case: train with vLLM stopped, then hot-load the adapter")
    print("     into the running engine. No 4-bit copy and no restart needed.")
elif A.get("ok"):
    print("  -> Track C VIABLE via stop/train/RESTART. Budget a ~2 min engine restart per wave;")
    print("     over 3 training events that is ~6 min of a 9 h run, which is affordable.")
elif F.get("ok"):
    print("  -> Track C viable only co-resident; vLLM must surrender KV cache.")
else:
    print("  -> Track C BLOCKED on this hardware. Report it and fall back to Track B only.")

json.dump(RESULT, open("/kaggle/working/probe_result.json", "w"), indent=2, default=str)
print("\nwrote /kaggle/working/probe_result.json")
'''

# Run 8 settled Q2 (Path A trains: 1.77s/step @4096, 60 GB, adapter saved), so PATH_A is dropped
# here -- re-running it would spend 460s of load and 60 GB to re-prove a passed gate, and the
# synthetic adapter covers exactly the same 10,485,760 params for the hot-load test.
# The whole run is now aimed at the one question eight probes have never reached: Q3.
CELLS = [CELL_SETUP, CELL_SYNTH, CELL_BOOT_MATRIX, CELL_HOTLOAD, CELL_VERDICT9]


def main() -> int:
    nb = {
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": c.strip("\n")}
            for c in CELLS
        ],
    }
    for i, cell in enumerate(nb["cells"]):
        compile(cell["source"], f"cell{i}", "exec")
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}  ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
