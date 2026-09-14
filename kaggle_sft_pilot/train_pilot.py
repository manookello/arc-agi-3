"""One-hour LoRA pilot for Qwen3.8-27B on the SFT corpus. It measures; it does not produce a model to ship.

Four questions a full training run depends on, answered before one is funded:

  1. fit      -- peak GPU memory for bf16 weights + LoRA + activations at the corpus's lengths
  2. speed    -- trained tokens per second, hence GPU-hours per epoch of the capped corpus
  3. kernels  -- whether flash-linear-attention serves the 48 Gated DeltaNet layers, or the slow
                 torch fallback does (which alone could make training unaffordable)
  4. signal   -- whether target-token loss on HELD-OUT games falls after a few dozen steps

Before the 55 GB checkpoint is loaded, a SMOKE stage builds a 4-layer, randomly initialised copy of the
same architecture (real widths, 2-block vision tower) and runs one training step and one eval pass
through exactly the code the real model uses: LoRA wrapping, image tokens, M-RoPE token types, the
linear-attention kernels, gradient checkpointing and the target-position loss. A bug there costs a
couple of minutes, not a model load. Pilot run 1 died on the install; reading transformers 5.8.0
afterwards found a second certain crash (M-RoPE requires `mm_token_type_ids`), which is why this stage
exists.

Loss is computed only at target positions: the hidden states at those positions go through lm_head,
never the full sequence. At a 248,320-token vocabulary, full logits for a 16K sequence would be
~16 GB on their own.

Configuration comes from the environment (the notebook sets it):
  SFT_CORPUS, SFT_MODEL_DIR, PILOT_OUT, PILOT_MAX_TOKENS, PILOT_TRAIN_SAMPLES, PILOT_EVAL_SAMPLES,
  PILOT_MAX_MINUTES, PILOT_LR, PILOT_LORA_R, PILOT_SEED
Writes PILOT_OUT (a JSON report) after every stage and step, so a crash still leaves the numbers so far.
"""

from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sft_data  # noqa: E402

CORPUS = Path(os.environ.get("SFT_CORPUS", "sft_bench110_v1.jsonl"))
MODEL_DIR = Path(os.environ.get("SFT_MODEL_DIR", "."))
OUT = Path(os.environ.get("PILOT_OUT", "/kaggle/working/pilot_report.json"))
MAX_TOKENS = int(os.environ.get("PILOT_MAX_TOKENS", "16384"))
TRAIN_N = int(os.environ.get("PILOT_TRAIN_SAMPLES", "64"))
EVAL_N = int(os.environ.get("PILOT_EVAL_SAMPLES", "8"))
MAX_MINUTES = float(os.environ.get("PILOT_MAX_MINUTES", "35"))
LR = float(os.environ.get("PILOT_LR", "1e-4"))
RANK = int(os.environ.get("PILOT_LORA_R", "16"))
SEED = int(os.environ.get("PILOT_SEED", "7"))
WARMUP_STEPS = 2  # triton JIT-compiles kernels on the first steps; excluded from throughput

report: dict = {"config": {"corpus": str(CORPUS), "model_dir": str(MODEL_DIR), "max_tokens": MAX_TOKENS,
                           "train_samples": TRAIN_N, "eval_samples": EVAL_N, "max_minutes": MAX_MINUTES,
                           "lr": LR, "lora_r": RANK, "seed": SEED},
                "stage": "start"}


def save() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")


def log(message: str) -> None:
    print(f"[pilot {time.strftime('%H:%M:%S')}] {message}", flush=True)


def stage(name: str) -> None:
    report["stage"] = name
    save()
    log(f"stage: {name}")


PEFT_OPTIONAL_BACKEND_CHECKS = ("is_torchao_available", "is_gptqmodel_available")


def neutralize_peft_optional_backends() -> dict:
    """Stop peft from raising over quantization backends this pilot never uses.

    Pilot run 2 died in the smoke stage inside `get_peft_model`: peft 0.20's LoRA dispatch calls
    `is_torchao_available()`, which RAISES (rather than returning False) when it finds torchao older
    than 0.16.0 -- and the Kaggle base image ships torchao 0.10.0 in its own dist-packages, outside the
    install target, where no overlay can remove it. `is_gptqmodel_available` is the only other peft
    0.20 check with the same raise-on-old-version shape. Both are replaced with `False` in every
    loaded peft module that holds a reference, since `peft/tuners/lora/torchao.py` imports the
    function by name.
    """
    import importlib
    import importlib.metadata as metadata

    import peft  # noqa: F401 -- loads the tuner modules that bind these names
    importlib.import_module("peft.tuners.lora.torchao")

    def unavailable() -> bool:
        return False

    patched = []
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith("peft"):
            continue
        for attr in PEFT_OPTIONAL_BACKEND_CHECKS:
            if callable(getattr(module, attr, None)):
                setattr(module, attr, unavailable)
                patched.append(f"{module_name}.{attr}")
    found = {}
    for dist in ("torchao", "gptqmodel"):
        try:
            found[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            found[dist] = None
    return {"patched": sorted(patched), "installed_versions": found}


def main() -> int:
    import torch
    import torch.nn as nn
    import transformers
    import peft
    report["peft_backend_guard"] = neutralize_peft_optional_backends()
    log(f"peft backend guard: {report['peft_backend_guard']}")
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import import_utils

    def available(name: str):
        fn = getattr(import_utils, name, None)
        return bool(fn()) if callable(fn) else None

    try:
        import fla  # noqa: F401
        fla_import = getattr(sys.modules["fla"], "__version__", "imported")
    except Exception as exc:  # noqa: BLE001
        fla_import = f"import failed: {exc}"
    props = torch.cuda.get_device_properties(0)
    report["env"] = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                     "device": props.name, "device_gb": round(props.total_memory / 2**30, 1),
                     "transformers": transformers.__version__, "peft": peft.__version__, "fla": fla_import,
                     "fla_available_to_transformers": available("is_flash_linear_attention_available"),
                     "causal_conv1d_available": available("is_causal_conv1d_available")}
    log(f"env: {report['env']}")

    stage("tokenizer")
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR))
    tokenizer = processor.tokenizer
    if not getattr(tokenizer, "chat_template", None):
        template = MODEL_DIR / "chat_template.jinja"
        tokenizer.chat_template = (template.read_text(encoding="utf-8") if template.is_file()
                                   else processor.chat_template)
    image_processor = processor.image_processor
    image_token_id = tokenizer.convert_tokens_to_ids(sft_data.IMAGE_PAD)
    report["image_token_id"] = image_token_id

    stage("corpus")
    samples = [json.loads(line) for line in CORPUS.open(encoding="utf-8")]
    started = time.time()
    capped_tokens = capped_targets = kept = 0
    encode_errors: list[str] = []

    def safe_encode(sample: dict):
        """A sample that fails to encode is counted and skipped -- never allowed to kill the run."""
        try:
            return sft_data.encode(sample, tokenizer, max_tokens=MAX_TOKENS)
        except Exception as exc:  # noqa: BLE001
            if len(encode_errors) < 20:
                encode_errors.append(f"{sample.get('id')}: {type(exc).__name__}: {exc}")
            return None

    for sample in samples:
        encoded = safe_encode(sample)
        if encoded is not None:
            kept += 1
            capped_tokens += encoded["n_tokens"]
            capped_targets += encoded["n_target_tokens"]
    report["corpus"] = {"samples": len(samples), "kept_under_cap": kept, "capped_tokens": capped_tokens,
                        "capped_target_tokens": capped_targets, "encode_errors": encode_errors,
                        "encode_seconds": round(time.time() - started, 1)}
    log(f"corpus: {report['corpus']}")

    rng = random.Random(SEED)
    games = sorted({s["game"] for s in samples})
    eval_games = set(rng.sample(games, max(1, len(games) // 10)))
    pool_train = [s for s in samples if s["game"] not in eval_games]
    pool_eval = [s for s in samples if s["game"] in eval_games]
    rng.shuffle(pool_train)
    rng.shuffle(pool_eval)

    def take(pool: list[dict], n: int) -> list[dict]:
        out = []
        for sample in pool:
            if len(out) >= n:
                break
            encoded = safe_encode(sample)
            if encoded is not None and encoded["n_target_tokens"]:
                encoded["id"] = sample["id"]
                out.append(encoded)
        return out

    train_set, eval_set = take(pool_train, TRAIN_N), take(pool_eval, EVAL_N)
    del samples, pool_train, pool_eval
    report["split"] = {"eval_games": sorted(eval_games), "train": len(train_set), "eval": len(eval_set),
                       "train_mean_tokens": int(statistics.mean(e["n_tokens"] for e in train_set)),
                       "eval_mean_tokens": int(statistics.mean(e["n_tokens"] for e in eval_set))}
    log(f"split: {report['split']}")

    # ------------------------------------------------------------------------------------------
    # Shared by the smoke model and the real one, so the smoke stage tests the real code path.
    # ------------------------------------------------------------------------------------------
    def prepare(model):
        model.config.use_cache = False
        if getattr(model.config, "text_config", None) is not None:
            model.config.text_config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        suffixes, lm_linears, all_linears = set(), 0, []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                all_linears.append(name)
                if "language_model" in name and "lm_head" not in name:
                    suffixes.add(name.rsplit(".", 1)[-1])
                    lm_linears += 1
        if not suffixes:
            report["linear_names_sample"] = all_linears[:60]
            raise RuntimeError("found no language_model Linear layers to adapt; see linear_names_sample")
        pattern = r".*language_model\..*\.(" + "|".join(sorted(suffixes)) + r")$"
        wrapped = peft.get_peft_model(model, peft.LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0,
                                                             target_modules=pattern, bias="none"))
        info = {"target_suffixes": sorted(suffixes), "language_model_linears": lm_linears,
                "trainable_params": sum(p.numel() for p in wrapped.parameters() if p.requires_grad)}
        base = wrapped.get_base_model()
        return wrapped, base.model, base.lm_head, info

    def make_loss(inner, lm_head):
        def target_loss(encoded: dict):
            ids = torch.tensor([encoded["input_ids"]], device="cuda")
            images = [sft_data.render_board(b) for b in encoded["boards"]]
            vision = image_processor(images=images, return_tensors="pt")
            grid = vision["image_grid_thw"]
            expected = [int(t * h * w) // (sft_data.MERGE ** 2) for t, h, w in grid.tolist()]
            if expected != encoded["per_image_tokens"]:
                raise RuntimeError(f"processor grid {expected} != encoded {encoded['per_image_tokens']}")
            positions = torch.tensor(sft_data.loss_positions(encoded["mask"]), device="cuda")
            labels = ids[0, positions + 1]
            # Qwen3.5's M-RoPE must know which tokens are image tokens (text 0, image 1). The processor
            # builds this; we tokenize with the tokenizer directly, so build it the same way. Without
            # it, compute_3d_position_ids raises as soon as image_grid_thw is passed.
            mm_token_type_ids = (ids == image_token_id).to(torch.int32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = inner(input_ids=ids, attention_mask=torch.ones_like(ids),
                            pixel_values=vision["pixel_values"].to("cuda", dtype=torch.bfloat16),
                            image_grid_thw=grid.to("cuda"), mm_token_type_ids=mm_token_type_ids,
                            use_cache=False)
                logits = lm_head(out.last_hidden_state[0, positions]).float()
            return torch.nn.functional.cross_entropy(logits, labels), int(positions.numel())
        return target_loss

    def train_step(wrapped, target_loss, optimizer, params, encoded):
        loss, k = target_loss(encoded)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss.item(), k

    # ------------------------------------------------------------------------------------------
    stage("smoke tiny model")
    config = AutoConfig.from_pretrained(str(MODEL_DIR))
    text, vision_cfg = config.text_config, config.vision_config
    text.num_hidden_layers = 4
    if getattr(text, "layer_types", None):
        text.layer_types = list(text.layer_types[:4])
    vision_cfg.depth = 2
    if getattr(vision_cfg, "deepstack_visual_indexes", None):
        vision_cfg.deepstack_visual_indexes = []
    started = time.time()
    with torch.device("cuda"):
        tiny = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    tiny_wrapped, tiny_inner, tiny_head, tiny_info = prepare(tiny)
    tiny_loss = make_loss(tiny_inner, tiny_head)
    tiny_params = [p for p in tiny_wrapped.parameters() if p.requires_grad]
    tiny_opt = torch.optim.AdamW(tiny_params, lr=LR)
    shortest = min(train_set, key=lambda e: e["n_tokens"])
    tiny_wrapped.train()
    smoke_loss, smoke_k = train_step(tiny_wrapped, tiny_loss, tiny_opt, tiny_params, shortest)
    tiny_wrapped.eval()
    with torch.no_grad():
        smoke_eval, _ = tiny_loss(eval_set[0])
    report["smoke"] = {"layer_types": list(getattr(text, "layer_types", []) or []), "lora": tiny_info,
                       "train_loss": round(smoke_loss, 4), "target_tokens": smoke_k,
                       "eval_loss": round(smoke_eval.item(), 4), "sequence_tokens": shortest["n_tokens"],
                       "seconds": round(time.time() - started, 1),
                       "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    log(f"smoke passed: {report['smoke']}")
    del tiny, tiny_wrapped, tiny_inner, tiny_head, tiny_loss, tiny_params, tiny_opt, smoke_eval
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------------------------------
    stage("load model")
    started = time.time()
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16,
                                                        device_map={"": 0}, attn_implementation="sdpa")
    report["load_seconds"] = round(time.time() - started, 1)
    report["weights_gb"] = round(torch.cuda.memory_allocated() / 2**30, 1)
    log(f"loaded in {report['load_seconds']}s, {report['weights_gb']} GB on GPU")
    model, inner, lm_head, report["lora"] = prepare(model)
    log(f"lora: {report['lora']}")
    target_loss = make_loss(inner, lm_head)

    def evaluate() -> float:
        model.eval()
        total = count = 0.0
        with torch.no_grad():
            for encoded in eval_set:
                loss, k = target_loss(encoded)
                total += loss.item() * k
                count += k
        model.train()
        return total / max(1.0, count)

    stage("eval before")
    started = time.time()
    report["eval_loss_before"] = round(evaluate(), 4)
    report["eval_seconds"] = round(time.time() - started, 1)
    log(f"eval loss before: {report['eval_loss_before']} ({report['eval_seconds']}s)")

    stage("train")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    deadline = time.time() + MAX_MINUTES * 60
    steps, ooms = [], 0
    report["stop_reason"] = "samples exhausted"
    model.train()
    for index, encoded in enumerate(train_set):
        if time.time() > deadline:
            report["stop_reason"] = "time budget"
            break
        torch.cuda.synchronize()
        started = time.time()
        try:
            loss_value, k = train_step(model, target_loss, optimizer, params, encoded)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            ooms += 1
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            steps.append({"id": encoded["id"], "tokens": encoded["n_tokens"], "oom": True})
            log(f"OOM at {encoded['n_tokens']} tokens ({ooms})")
            if ooms >= 3:
                report["stop_reason"] = "repeated OOM"
                break
            continue
        steps.append({"id": encoded["id"], "tokens": encoded["n_tokens"], "target_tokens": k,
                      "seconds": round(time.time() - started, 2), "loss": round(loss_value, 4),
                      "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
        report["steps"] = steps
        save()
        log(f"step {index}: {steps[-1]}")

    done = [s for s in steps if not s.get("oom")]
    timed = done[WARMUP_STEPS:] or done
    tokens_per_second = sum(s["tokens"] for s in timed) / max(1e-9, sum(s["seconds"] for s in timed))
    report["train"] = {
        "steps": len(done), "ooms": ooms,
        "tokens_per_second": round(tokens_per_second, 1),
        "tokens_per_gpu_hour": int(tokens_per_second * 3600),
        "gpu_hours_per_epoch_capped_corpus": round(capped_tokens / max(1e-9, tokens_per_second) / 3600, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 1),
        "longest_sequence_trained": max((s["tokens"] for s in done), default=0),
        "train_loss_first5": round(statistics.mean(s["loss"] for s in done[:5]), 4) if done else None,
        "train_loss_last5": round(statistics.mean(s["loss"] for s in done[-5:]), 4) if done else None,
    }
    log(f"train: {report['train']}")

    stage("eval after")
    report["eval_loss_after"] = round(evaluate(), 4)
    log(f"eval loss after: {report['eval_loss_after']} (before {report['eval_loss_before']})")

    stage("save adapter")
    adapter_dir = OUT.parent / "pilot_adapter"
    model.save_pretrained(str(adapter_dir))
    report["adapter_mb"] = round(sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file()) / 2**20, 1)
    stage("done")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:  # noqa: BLE001 -- the report must record every failure
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        save()
        log(report["traceback"])
        code = 1
    sys.exit(code)
