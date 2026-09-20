"""Training pieces for the full SFT run, lifted from the pilot that proved them on the real GPU stack.

`train_pilot.py` (nancyadhiambo/arc3-sft-pilot v3) established these exact pieces on an RTX PRO 6000 with
Qwen3.8-27B bf16: the peft backend guard, LoRA over every language_model Linear, the target-position
loss with M-RoPE token types, and token-weighted evaluation. The pilot keeps its own copy as the record
of what ran; `train_full.py` uses this module, and adds what the pilot never had -- gradient
accumulation, a learning-rate schedule, periodic evaluation and adapter checkpoints -- all inside
`run_training`, which the full run rehearses on a 4-layer random model before loading the checkpoint.

torch / transformers / peft are imported inside functions, so this module imports without them and
`run_training`'s logic can be tested on a CPU with stand-ins.
"""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import sft_data

PEFT_OPTIONAL_BACKEND_CHECKS = ("is_torchao_available", "is_gptqmodel_available")


def neutralize_peft_optional_backends() -> dict:
    """Stop peft 0.20 raising over the Kaggle base image's torchao 0.10.0 (pilot run 2's crash)."""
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


def load_tokenizer(model_dir: Path):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_dir))
    tokenizer = processor.tokenizer
    if not getattr(tokenizer, "chat_template", None):
        template = model_dir / "chat_template.jinja"
        tokenizer.chat_template = (template.read_text(encoding="utf-8") if template.is_file()
                                   else processor.chat_template)
    return tokenizer, processor.image_processor, tokenizer.convert_tokens_to_ids(sft_data.IMAGE_PAD)


class Encoder:
    """Encode a sample under the token cap; a sample that fails is counted, never allowed to kill a run."""

    def __init__(self, tokenizer, max_tokens: int):
        self.tokenizer, self.max_tokens = tokenizer, max_tokens
        self.failed, self.errors = 0, []

    def __call__(self, sample: dict):
        try:
            encoded = sft_data.encode(sample, self.tokenizer, max_tokens=self.max_tokens)
        except Exception as exc:  # noqa: BLE001
            self.failed += 1
            if len(self.errors) < 20:
                self.errors.append(f"{sample.get('id')}: {type(exc).__name__}: {exc}")
            return None
        if encoded is not None:
            encoded["id"] = sample["id"]
            # v3 corpora carry a per-sample loss weight: 1.0 for a call inside a level the run
            # completed, --failed-weight for one inside a level it never finished. v1/v2 corpora
            # have no `weight` key at all, so they default to 1.0 and train exactly as before.
            encoded["weight"] = float(sample.get("weight", 1.0))
        return encoded


def split_by_game(samples: list[dict], seed: int):
    """Hold out ~10% of GAMES. Same RNG sequence as the pilot, so the same seed holds out the same games."""
    rng = random.Random(seed)
    games = sorted({s["game"] for s in samples})
    eval_games = set(rng.sample(games, max(1, len(games) // 10)))
    train = [s for s in samples if s["game"] not in eval_games]
    held = [s for s in samples if s["game"] in eval_games]
    rng.shuffle(train)
    rng.shuffle(held)
    return sorted(eval_games), train, held


def take_encoded(pool: list[dict], n: int, encode) -> list[dict]:
    out = []
    for sample in pool:
        if len(out) >= n:
            break
        encoded = encode(sample)
        if encoded is not None and encoded["n_target_tokens"]:
            out.append(encoded)
    return out


def prepare(model, rank: int):
    """Gradient checkpointing + LoRA r/2r on every language_model Linear, vision and lm_head untouched."""
    import peft
    import torch.nn as nn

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
        raise RuntimeError(f"no language_model Linear layers to adapt; first linears: {all_linears[:40]}")
    pattern = r".*language_model\..*\.(" + "|".join(sorted(suffixes)) + r")$"
    wrapped = peft.get_peft_model(model, peft.LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                                                         target_modules=pattern, bias="none"))
    info = {"target_suffixes": sorted(suffixes), "language_model_linears": lm_linears,
            "trainable_params": sum(p.numel() for p in wrapped.parameters() if p.requires_grad)}
    base = wrapped.get_base_model()
    return wrapped, base.model, base.lm_head, info


def make_loss(inner, lm_head, image_processor, image_token_id: int):
    import torch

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
        # M-RoPE must know image tokens (text 0, image 1); the processor normally builds this.
        mm_token_type_ids = (ids == image_token_id).to(torch.int32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = inner(input_ids=ids, attention_mask=torch.ones_like(ids),
                        pixel_values=vision["pixel_values"].to("cuda", dtype=torch.bfloat16),
                        image_grid_thw=grid.to("cuda"), mm_token_type_ids=mm_token_type_ids, use_cache=False)
            logits = lm_head(out.last_hidden_state[0, positions]).float()
        return torch.nn.functional.cross_entropy(logits, labels), int(positions.numel())

    return target_loss


def build_smoke_model(model_dir: Path):
    """A 4-layer (3 linear + 1 full attention), 2-block-vision random copy of the real architecture."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(str(model_dir))
    config.text_config.num_hidden_layers = 4
    if getattr(config.text_config, "layer_types", None):
        config.text_config.layer_types = list(config.text_config.layer_types[:4])
    config.vision_config.depth = 2
    if getattr(config.vision_config, "deepstack_visual_indexes", None):
        config.vision_config.deepstack_visual_indexes = []
    with torch.device("cuda"):
        return AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_gb() -> float:
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else 0.0


def evaluate(wrapped, target_loss, eval_set: list[dict]) -> dict:
    """Token-weighted target loss over the eval set, plus the pilot's first-8 subset for continuity."""
    import torch

    wrapped.eval()
    per_sample = []
    with torch.no_grad():
        for encoded in eval_set:
            loss, k = target_loss(encoded)
            per_sample.append((float(loss.item()), k))
    wrapped.train()

    def weighted(rows):
        total = sum(k for _, k in rows)
        return round(sum(v * k for v, k in rows) / total, 4) if total else None

    return {"eval_loss": weighted(per_sample), "eval_loss_first8": weighted(per_sample[:8]),
            "samples": len(per_sample)}


def lr_multiplier(update: int, total_updates: int, warmup_updates: int, floor: float = 0.1) -> float:
    """Linear warmup, then cosine decay to `floor` of the base rate at the last update."""
    if update < warmup_updates:
        return (update + 1) / max(1, warmup_updates)
    progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def run_training(wrapped, target_loss, samples: list[dict], encode, eval_set: list[dict], *, out_dir: Path,
                 lr: float, grad_accum: int, warmup_updates: int, eval_every_updates: int, deadline: float,
                 on_progress=None, max_updates: int | None = None, save_checkpoints: bool = True) -> dict:
    """One pass over `samples`, batch 1 with gradient accumulation, cosine schedule, periodic eval + checkpoints.

    Samples are encoded as they are reached, so the run never holds a whole encoded corpus. A sample
    that fails to encode is skipped; an OOM drops the current accumulation window and moves on.
    """
    import torch

    params = [p for p in wrapped.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total_updates = max_updates if max_updates is not None else max(1, math.ceil(len(samples) / grad_accum))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda u: lr_multiplier(u, total_updates, warmup_updates))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    steps, evals = [], []
    ooms = updates = in_window = 0
    stop_reason = "epoch complete"
    started = time.time()

    def update() -> None:
        nonlocal updates, in_window
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        in_window = 0
        updates += 1
        if eval_every_updates and updates % eval_every_updates == 0:
            result = evaluate(wrapped, target_loss, eval_set)
            result.update({"update": updates, "samples_seen": len(steps),
                           "hours": round((time.time() - started) / 3600, 3)})
            evals.append(result)
            if save_checkpoints:
                wrapped.save_pretrained(str(out_dir / "checkpoints" / f"update_{updates:05d}"))

    wrapped.train()
    for sample in samples:
        if time.time() > deadline:
            stop_reason = "time budget"
            break
        if max_updates is not None and updates >= max_updates:
            stop_reason = "max updates"
            break
        encoded = encode(sample)
        if encoded is None or not encoded["n_target_tokens"]:
            steps.append({"id": sample.get("id"), "skipped": True})
            continue
        _sync()
        t0 = time.time()
        try:
            loss, k = target_loss(encoded)
            # Weight the GRADIENT only. `loss_value` stays the unweighted target loss so the
            # training curve remains comparable to the v1/v2 runs, and `evaluate` is untouched
            # for the same reason -- held-out loss has to mean the same thing across versions.
            weight = float(encoded.get("weight", 1.0))
            ((loss * weight) / grad_accum).backward()
            loss_value = float(loss.item())
            del loss
            in_window += 1
            if in_window == grad_accum:
                update()
            _sync()
        except torch.cuda.OutOfMemoryError:
            ooms += 1
            optimizer.zero_grad(set_to_none=True)
            in_window = 0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            steps.append({"id": encoded["id"], "tokens": encoded["n_tokens"], "oom": True})
            if ooms >= 5:
                stop_reason = "repeated OOM"
                break
            continue
        steps.append({"id": encoded["id"], "tokens": encoded["n_tokens"], "target_tokens": k,
                      "seconds": round(time.time() - t0, 2), "loss": round(loss_value, 4),
                      "lr": float(scheduler.get_last_lr()[0]), "update": updates, "peak_gb": _peak_gb()})
        if on_progress is not None:
            on_progress(steps, evals)

    if in_window:  # the last partial window still counts
        update()

    trained = [s for s in steps if "seconds" in s]
    timed = trained[2:] or trained  # first steps compile kernels
    seconds = sum(s["seconds"] for s in timed)
    tokens_per_second = sum(s["tokens"] for s in timed) / seconds if seconds else 0.0
    return {"steps": steps, "evals": evals, "stop_reason": stop_reason, "updates": updates,
            "summary": {"trained_samples": len(trained), "skipped": sum(1 for s in steps if s.get("skipped")),
                        "ooms": ooms, "updates": updates, "planned_updates": total_updates,
                        "tokens_per_second": round(tokens_per_second, 1),
                        "trained_tokens": sum(s["tokens"] for s in trained),
                        "trained_target_tokens": sum(s["target_tokens"] for s in trained),
                        "hours": round((time.time() - started) / 3600, 3), "peak_memory_gb": _peak_gb()}}
