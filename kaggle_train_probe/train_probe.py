"""Training probe for Qwen3.8-Flash-Next (Intel W4A16 AutoRound) on one RTX PRO 6000.

Runs inside Franzen's SGLang venv (torch 2.13 / cu130) with the training wheels unpacked on PYTHONPATH:
transformers 5.19.0 (the first release with `qwen4_exp`), tokenizers 0.23.2, peft, accelerate, auto-round 0.16,
and flash-linear-attention if its self-test passed. The notebook stops SGLang first, so the whole card is free.

It answers, in order, writing the results JSON after every stage so a crash keeps what was learned:
  load       does transformers load the INT4 experts as INT4 (not a ~240 GB dequantize), with the 95 GiB n-gram
             table left in host RAM by `_no_placement_params`?
  reference  does the HF forward reproduce SGLang on real harness requests: same prompt length, and greedy
             SGLang tokens are the HF argmax (log-probs compared too when the server returned them)?
  forward    no-grad forward time at long context (what teacher log-probs cost)
  train      LoRA on the BF16 modules (self_attn, linear_attn, shared_expert): forward + backward through the
             INT4 experts, peak memory and seconds per step at each length until one fails
  multimodal one step on a real request with its board images
  merge      the adapter folds into the BF16 base weights exactly (no re-quantization needed)

Environment: MODEL_DIR, PROBE_OUT (results json), PROBE_REFS (reference json), PROBE_LENGTHS, PROBE_BACKEND.
"""
import base64
import gc
import io
import json
import os
import time
import traceback
from collections import Counter
from pathlib import Path

OUT = Path(os.environ["PROBE_OUT"])
MODEL_DIR = os.environ["MODEL_DIR"]
REFS = Path(os.environ["PROBE_REFS"])
LENGTHS = [int(x) for x in os.environ.get("PROBE_LENGTHS", "4096,8192,16384,32768").split(",")]
FORWARD_LENGTHS = [int(x) for x in os.environ.get("PROBE_FORWARD_LENGTHS", "16384,32768,65536").split(",")]
# The checkpoint is packed `auto_round:auto_gptq` (GPTQ with zero points), which only the *_zp kernels read.
# tritonv2_zp's QuantLinearFunction implements backward (grad_input through the INT4 weight), which is what a
# LoRA upstream of the experts needs; torch_zp is plain torch (autograd for free, slower); "auto" would pick the
# fastest inference kernel, which may have no backward -- the train stage then records that.
BACKENDS = os.environ.get("PROBE_BACKENDS", "auto_round:tritonv2_zp,auto_round:torch_zp,auto").split(",")
IMAGE_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"
R = {"stage": "start", "started": time.strftime("%H:%M:%S")}


def save():
    OUT.write_text(json.dumps(R, indent=1, default=str))


def stage(name):
    R["stage"] = name
    save()
    print(f"=== {time.strftime('%H:%M:%S')} {name}", flush=True)


def meminfo():
    out = {}
    try:
        for line in open("/proc/meminfo"):
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                out[key] = round(int(rest.split()[0]) / 2**20, 1)
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS"):
                out["rss_gb"] = round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        pass
    return out


def gpu(tag):
    import torch
    free, total = torch.cuda.mem_get_info()
    return {"tag": tag, "used_gb": round((total - free) / 2**30, 2),
            "alloc_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def err():
    return traceback.format_exc()[-2500:]


try:
    stage("env")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers
    import peft
    import auto_round
    R["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__, "auto_round": getattr(auto_round, "__version__", "?")}
    try:
        import fla
        R["versions"]["fla"] = getattr(fla, "__version__", "present")
    except Exception as exc:
        R["versions"]["fla"] = f"absent: {exc!r}"[:200]
    props = torch.cuda.get_device_properties(0)
    R["gpu"] = {"name": props.name, "total_gb": round(props.total_memory / 2**30, 1), "cc": f"{props.major}.{props.minor}"}
    R["host"] = meminfo()
    assert tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 19), "need transformers >= 5.19 (qwen4_exp)"

    stage("load")
    from transformers import AutoProcessor, AutoRoundConfig
    from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration
    # v1 (2026-10-07) loaded with device_map auto: accelerate sized the INT4 buffers ("62757274280 bytes of buffer
    # for offloaded layers ... does not fit") and dispatched nothing, so every layer stayed in host RAM and each
    # forward died on a cuda/cpu mismatch. Load to host RAM instead, then place by hand below.
    # v2 (2026-10-07) did that, but auto-round picks its kernels from the device_map (convert_model.py:616), and None
    # means "cpu": tritonv2_zp is CUDA-only, so it asked for the CPU kernel library and called exit(-1). The model is
    # moved to CUDA before its first forward, so tell auto-round the target is cuda, as device_map auto did in v1.
    import auto_round.inference.convert_model as ar_convert
    ar_convert.infer_target_device = lambda device_map=None: "cuda"
    model, attempts = None, []
    for backend in BACKENDS:
        t0 = time.time()
        try:
            model = Qwen4ExpForConditionalGeneration.from_pretrained(
                MODEL_DIR, dtype=torch.bfloat16, device_map=None,
                quantization_config=AutoRoundConfig(backend=backend))
            attempts.append({"backend": backend, "seconds": round(time.time() - t0)})
            break
        except (Exception, SystemExit):  # auto-round's missing-library path is exit(-1)
            attempts.append({"backend": backend, "seconds": round(time.time() - t0), "error": err()})
            R["load_attempts"] = attempts
            save()
            model = None
            gc.collect()
            torch.cuda.empty_cache()
    R["load_attempts"] = attempts
    if model is None:
        raise RuntimeError("no backend loaded the checkpoint")
    dev = torch.device("cuda:0")
    quantizer = getattr(model, "hf_quantizer", None)
    load = {"backend": attempts[-1]["backend"], "seconds": attempts[-1]["seconds"],
            "host_after_load": meminfo(), "used_backends": str(getattr(quantizer, "used_backends", None))[:400]}
    # Everything onto the card except the 95 GiB n-gram table: qwen4_exp's NGramEmbedding looks up on whatever
    # device holds its weight and moves the result to the ids' device, so a host-resident table is the designed path.
    ngram_name, ngram_mod = next((n, m) for n, m in model.named_modules() if n.endswith("ngram_embedding"))
    table = ngram_mod._parameters.pop("weight")
    t0 = time.time()
    model.to(dev)
    ngram_mod._parameters["weight"] = table
    torch.cuda.synchronize()
    load["to_gpu_seconds"] = round(time.time() - t0)
    load["ngram_module"] = ngram_name
    load["gpu"] = gpu("placed")
    load["host"] = meminfo()
    by_device, by_dtype = Counter(), Counter()
    for _, p in model.named_parameters():
        by_device[str(p.device)] += p.numel()
        by_dtype[str(p.dtype)] += p.numel()
    buf_bytes = Counter()
    for _, b in model.named_buffers():
        buf_bytes[str(b.device)] += b.numel() * b.element_size()
    load["param_numel_by_device"] = dict(by_device)
    load["param_numel_by_dtype"] = dict(by_dtype)
    load["buffer_gb_by_device"] = {k: round(v / 2**30, 2) for k, v in buf_bytes.items()}
    load["module_classes"] = Counter(type(m).__name__ for m in model.modules()).most_common(30)
    load["device_map"] = dict(Counter(str(v) for v in (getattr(model, "hf_device_map", {}) or {}).values()))
    experts = next((m for n, m in model.named_modules() if n.endswith("layers.0.mlp.experts")), None)
    load["experts_layer0"] = repr(experts)[:1200] if experts is not None else "not found"
    ngram = next((m for n, m in model.named_modules() if n.endswith("ngram_embedding")), None)
    if ngram is not None:
        load["ngram_table"] = {"device": str(ngram.weight.device), "dtype": str(ngram.weight.dtype),
                               "gb": round(ngram.weight.numel() * ngram.weight.element_size() / 2**30, 1)}
    R["load"] = load
    save()

    stage("reference")
    from PIL import Image
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    refs = json.loads(REFS.read_text())
    model.eval()
    R["reference"] = []
    for ref in refs:
        rec = {"id": ref["id"], "served_prompt_tokens": ref.get("served_prompt_tokens"),
               "rendered_prompt_tokens": ref.get("rendered_prompt_tokens")}
        try:
            images = [Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB") for u in ref["images"]]
            inputs = processor(text=[ref["text"]], images=images or None, return_tensors="pt")
            n = int(inputs["input_ids"].shape[1])
            rec["hf_prompt_tokens"] = n
            out_ids = ref.get("output_ids") or []
            rec["output_tokens"] = len(out_ids)
            if out_ids:
                extra = torch.tensor([out_ids], dtype=inputs["input_ids"].dtype)
                ids = torch.cat([inputs["input_ids"], extra], dim=1)
                kw = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
                if "mm_token_type_ids" in kw:
                    kw["mm_token_type_ids"] = torch.cat(
                        [kw["mm_token_type_ids"], torch.zeros_like(extra, dtype=kw["mm_token_type_ids"].dtype)], dim=1)
                kw = {k: v.to(dev) for k, v in kw.items()}
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad():
                    logits = model(input_ids=ids.to(dev), attention_mask=torch.ones_like(ids).to(dev),
                                   logits_to_keep=len(out_ids) + 1, **kw).logits[0, :-1].float()
                torch.cuda.synchronize()
                rec["forward_seconds"] = round(time.time() - t0, 2)
                lp = torch.log_softmax(logits, -1)
                tgt = torch.tensor(out_ids, device=lp.device)
                hf_lp = lp.gather(1, tgt[:, None])[:, 0]
                rec["argmax_agree"] = round((lp.argmax(-1) == tgt).float().mean().item(), 4)
                rec["hf_mean_logprob_of_served"] = round(hf_lp.mean().item(), 4)
                if ref.get("output_logprobs"):
                    sg = torch.tensor(ref["output_logprobs"], device=lp.device, dtype=torch.float32)
                    rec["logprob_mae"] = round((hf_lp - sg).abs().mean().item(), 4)
                    rec["logprob_max_abs"] = round((hf_lp - sg).abs().max().item(), 4)
                rec["gpu"] = gpu("reference")
                del logits, lp
        except Exception:
            rec["error"] = err()
        R["reference"].append(rec)
        save()
        gc.collect()
        torch.cuda.empty_cache()

    # real text, images removed: the token pool for the length sweeps
    tok = processor.tokenizer
    pool = []
    for ref in refs:
        pool += tok(ref["text"].replace(IMAGE_SPAN, ""), add_special_tokens=False)["input_ids"]

    def ids_of(length):
        reps = length // max(len(pool), 1) + 1
        return torch.tensor([(pool * reps)[:length]], device=dev)

    stage("forward")
    R["forward"] = []
    for L in FORWARD_LENGTHS:
        rec = {"tokens": L}
        try:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                model(input_ids=ids_of(L), logits_to_keep=1)
            torch.cuda.synchronize()
            rec.update(seconds=round(time.time() - t0, 2), peak_gb=gpu("forward")["peak_gb"])
            rec["tokens_per_s"] = round(L / rec["seconds"])
        except torch.cuda.OutOfMemoryError as exc:
            rec["oom"] = str(exc)[:300]
        except Exception:
            rec["error"] = err()
        R["forward"].append(rec)
        save()
        gc.collect()
        torch.cuda.empty_cache()
        if "oom" in rec or "error" in rec:
            break

    stage("lora")
    from peft import LoraConfig, get_peft_model
    targets = sorted(name for name, m in model.named_modules()
                     if type(m) is nn.Linear and ".layers." in name and "visual" not in name and "mtp" not in name
                     and any(k in name for k in (".self_attn.", ".linear_attn.", ".shared_expert."))
                     and ".indexer." not in name)
    R["lora"] = {"targets": len(targets), "kinds": sorted({n.rsplit(".", 1)[-1] for n in targets}),
                 "sample": targets[:6]}
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None:
            cfg.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                                             target_modules=targets))
    lora_params = [p for p in model.parameters() if p.requires_grad]
    R["lora"]["trainable_params"] = sum(p.numel() for p in lora_params)
    R["lora"]["gpu"] = gpu("lora attached")
    opt = torch.optim.AdamW(lora_params, lr=1e-5)
    model.train()
    save()

    def train_step(rec, **inputs):
        """Completion-style loss on the last K positions; one optimizer step."""
        ids = inputs["input_ids"]
        K = min(1024, ids.shape[1] // 2)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        out = model(**inputs, logits_to_keep=K + 1)
        loss = F.cross_entropy(out.logits[0, :-1].float(), ids[0, -K:])
        torch.cuda.synchronize()
        t1 = time.time()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        with_grad = sum(int(p.grad is not None and bool(p.grad.abs().sum() > 0)) for p in lora_params)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        rec.update(loss=round(loss.item(), 4), seconds=round(dt, 2), forward_seconds=round(t1 - t0, 2),
                   grad_norm=round(float(norm), 5), lora_tensors_with_grad=with_grad, lora_tensors=len(lora_params),
                   peak_gb=gpu("step")["peak_gb"], tokens_per_s=round(ids.shape[1] / dt))

    stage("train")
    R["train"] = []
    for L in LENGTHS:
        rec = {"tokens": L}
        try:
            train_step(rec, input_ids=ids_of(L))
        except torch.cuda.OutOfMemoryError as exc:
            rec["oom"] = str(exc)[:300]
        except Exception:
            rec["error"] = err()
        R["train"].append(rec)
        save()
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        if "oom" in rec or "error" in rec:
            break

    stage("multimodal")
    rec = {}
    try:
        ref = max(refs, key=lambda r: r.get("rendered_prompt_tokens") or 0)
        images = [Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB") for u in ref["images"]]
        inputs = processor(text=[ref["text"]], images=images or None, return_tensors="pt")
        rec["id"], rec["tokens"], rec["images"] = ref["id"], int(inputs["input_ids"].shape[1]), len(images)
        train_step(rec, **{k: v.to(dev) for k, v in inputs.items()})
    except torch.cuda.OutOfMemoryError as exc:
        rec["oom"] = str(exc)[:300]
    except Exception:
        rec["error"] = err()
    R["multimodal"] = rec
    save()
    gc.collect()
    torch.cuda.empty_cache()

    stage("merge")
    from peft.tuners.lora import Linear as LoraLinear
    rec = {}
    try:
        mod = next(m for m in model.modules() if isinstance(m, LoraLinear))
        base = mod.base_layer
        x = torch.randn(4, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        with torch.no_grad():
            y_lora = mod(x)
            delta = mod.get_delta_weight("default")
            y_merged = F.linear(x, base.weight + delta.to(base.weight.dtype), base.bias)
        rec = {"base_dtype": str(base.weight.dtype), "delta_norm": round(delta.float().norm().item(), 6),
               "max_abs_diff": round((y_lora - y_merged).abs().max().item(), 6)}
        adapter = OUT.parent / "adapter"
        model.save_pretrained(str(adapter))
        rec["adapter_mb"] = round(sum(f.stat().st_size for f in adapter.rglob("*") if f.is_file()) / 2**20, 1)
    except Exception:
        rec["error"] = err()
    R["merge"] = rec
    stage("done")
except Exception:
    R["fatal"] = err()
    print(R["fatal"], flush=True)
save()
