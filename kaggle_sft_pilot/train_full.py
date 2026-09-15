"""Full SFT epoch: LoRA on Qwen3.8-27B over a corpus, with the pilot's proven pieces.

What it adds over the pilot, and why each is safe to trust with a 5-6 hour run:

  * gradient accumulation, a warmup + cosine schedule, periodic held-out evaluation and adapter
    checkpoints -- all in `sft_train_lib.run_training`, which is REHEARSED end to end (encode, loss,
    accumulation, scheduler, eval, checkpoint save) on a 4-layer random copy of the architecture before
    the 55 GB checkpoint loads. A bug in any of it costs minutes, not the run.
  * a wall-clock deadline that stops training, then still evaluates and saves, so a run that is slower
    than the pilot's 3.73M tokens/GPU-hour ends with an adapter instead of being killed at the session
    limit.

Held-out data, two ways:
  * v1 (no TRAIN_HELDOUT_CORPUS): games held out by the pilot's seeded split of the one corpus, so
    `eval_loss_first8` compares directly with the pilot's 0.340 -> 0.286.
  * v2 (TRAIN_HELDOUT_CORPUS set): the corpora were already split BY GAME when they were built
    (kaggle_sft_data/public25_split.json). Every training-corpus sample trains, and the held-out corpus
    -- entirely different games -- is only ever evaluated. A game in both stops the run.

Environment (the notebook sets it): SFT_CORPUS, SFT_MODEL_DIR, TRAIN_REPORT, TRAIN_HELDOUT_CORPUS (optional),
TRAIN_MAX_TOKENS, TRAIN_EVAL_SAMPLES, TRAIN_LR, TRAIN_LORA_R, TRAIN_SEED, TRAIN_GRAD_ACCUM,
TRAIN_WARMUP_UPDATES, TRAIN_EVALS, TRAIN_MAX_HOURS, TRAIN_LIMIT_SAMPLES (0 = all).
Writes TRAIN_REPORT, `checkpoints/update_*`, and the final adapter to `sft_adapter/` beside the report.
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
import sft_train_lib as lib  # noqa: E402

STARTED = time.time()
CORPUS = Path(os.environ.get("SFT_CORPUS", "sft_bench110_v1.jsonl"))
HELDOUT = Path(os.environ["TRAIN_HELDOUT_CORPUS"]) if os.environ.get("TRAIN_HELDOUT_CORPUS") else None
MODEL_DIR = Path(os.environ.get("SFT_MODEL_DIR", "."))
REPORT = Path(os.environ.get("TRAIN_REPORT", "/kaggle/working/train_report.json"))
OUT_DIR = REPORT.parent
MAX_TOKENS = int(os.environ.get("TRAIN_MAX_TOKENS", "16384"))
EVAL_N = int(os.environ.get("TRAIN_EVAL_SAMPLES", "48"))
LR = float(os.environ.get("TRAIN_LR", "1e-4"))
RANK = int(os.environ.get("TRAIN_LORA_R", "16"))
SEED = int(os.environ.get("TRAIN_SEED", "7"))
GRAD_ACCUM = int(os.environ.get("TRAIN_GRAD_ACCUM", "4"))
WARMUP_UPDATES = int(os.environ.get("TRAIN_WARMUP_UPDATES", "10"))
EVALS = int(os.environ.get("TRAIN_EVALS", "4"))
MAX_HOURS = float(os.environ.get("TRAIN_MAX_HOURS", "10.0"))
LIMIT = int(os.environ.get("TRAIN_LIMIT_SAMPLES", "0"))

report: dict = {"config": {"corpus": str(CORPUS), "heldout_corpus": str(HELDOUT) if HELDOUT else None,
                           "model_dir": str(MODEL_DIR), "max_tokens": MAX_TOKENS,
                           "eval_samples": EVAL_N, "lr": LR, "lora_r": RANK, "seed": SEED,
                           "grad_accum": GRAD_ACCUM, "warmup_updates": WARMUP_UPDATES, "evals": EVALS,
                           "max_hours": MAX_HOURS, "limit_samples": LIMIT},
                "stage": "start"}


def save() -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1), encoding="utf-8")


def log(message: str) -> None:
    print(f"[train {time.strftime('%H:%M:%S')} +{(time.time() - STARTED) / 3600:.2f}h] {message}", flush=True)


def stage(name: str) -> None:
    report["stage"] = name
    save()
    log(f"stage: {name}")


def main() -> int:
    import torch
    import transformers
    import peft

    report["peft_backend_guard"] = lib.neutralize_peft_optional_backends()
    props = torch.cuda.get_device_properties(0)
    report["env"] = {"torch": torch.__version__, "device": props.name,
                     "device_gb": round(props.total_memory / 2**30, 1),
                     "transformers": transformers.__version__, "peft": peft.__version__}
    log(f"env: {report['env']}")

    stage("tokenizer")
    tokenizer, image_processor, image_token_id = lib.load_tokenizer(MODEL_DIR)
    encode = lib.Encoder(tokenizer, MAX_TOKENS)

    stage("corpus")
    samples = [json.loads(line) for line in CORPUS.open(encoding="utf-8")]
    if HELDOUT is not None:
        rng = random.Random(SEED)
        pool_train = samples
        rng.shuffle(pool_train)
        pool_held = [json.loads(line) for line in HELDOUT.open(encoding="utf-8")]
        rng.shuffle(pool_held)
        eval_games = sorted({s["game"] for s in pool_held})
        overlap = set(eval_games) & {s["game"] for s in pool_train}
        if overlap:
            raise RuntimeError(f"held-out games also appear in the training corpus: {sorted(overlap)}")
    else:
        eval_games, pool_train, pool_held = lib.split_by_game(samples, SEED)
    del samples
    if LIMIT:
        pool_train = pool_train[:LIMIT]
    eval_set = lib.take_encoded(pool_held, EVAL_N, encode)
    report["split"] = {"mode": "pre-split corpora" if HELDOUT else "seeded game split",
                       "eval_games": eval_games, "train_samples": len(pool_train), "eval_samples": len(eval_set),
                       "train_games": len({s["game"] for s in pool_train}),
                       "eval_mean_tokens": int(statistics.mean(e["n_tokens"] for e in eval_set))}
    log(f"split: {report['split']}")

    stage("rehearsal on a 4-layer random model")
    started = time.time()
    tiny = lib.build_smoke_model(MODEL_DIR)
    tiny_wrapped, tiny_inner, tiny_head, tiny_info = lib.prepare(tiny, RANK)
    tiny_loss = lib.make_loss(tiny_inner, tiny_head, image_processor, image_token_id)
    rehearsal = lib.run_training(
        tiny_wrapped, tiny_loss, pool_train[:4], encode, eval_set[:2], out_dir=Path("/tmp/sft-rehearsal"),
        lr=LR, grad_accum=2, warmup_updates=1, eval_every_updates=1, deadline=time.time() + 900,
        max_updates=2, save_checkpoints=True)
    checkpoint_files = sorted(p.name for p in Path("/tmp/sft-rehearsal/checkpoints").rglob("*") if p.is_file())
    report["rehearsal"] = {"lora": tiny_info, "summary": rehearsal["summary"], "evals": rehearsal["evals"],
                           "stop_reason": rehearsal["stop_reason"], "checkpoint_files": checkpoint_files,
                           "seconds": round(time.time() - started, 1)}
    if rehearsal["updates"] != 2 or len(rehearsal["evals"]) != 2 or "adapter_model.safetensors" not in checkpoint_files:
        raise RuntimeError(f"rehearsal did not exercise the loop as planned: {report['rehearsal']}")
    log(f"rehearsal passed: {report['rehearsal']}")
    del tiny, tiny_wrapped, tiny_inner, tiny_head, tiny_loss, rehearsal
    torch.cuda.empty_cache()

    stage("load model")
    started = time.time()
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16,
                                                        device_map={"": 0}, attn_implementation="sdpa")
    report["load_seconds"] = round(time.time() - started, 1)
    model, inner, lm_head, report["lora"] = lib.prepare(model, RANK)
    target_loss = lib.make_loss(inner, lm_head, image_processor, image_token_id)
    log(f"loaded in {report['load_seconds']}s; lora {report['lora']}")

    stage("eval before")
    report["eval_before"] = lib.evaluate(model, target_loss, eval_set)
    log(f"eval before: {report['eval_before']}")

    stage("train")
    planned_updates = max(1, -(-len(pool_train) // GRAD_ACCUM))
    eval_every = max(1, planned_updates // max(1, EVALS))
    report["plan"] = {"planned_updates": planned_updates, "eval_every_updates": eval_every}
    deadline = STARTED + MAX_HOURS * 3600

    def progress(steps, evals) -> None:
        report["steps"], report["evals"] = steps, evals
        if len(steps) % 10 == 0:
            save()
            last = steps[-1]
            if "seconds" in last:
                log(f"step {len(steps)}/{len(pool_train)} update {last['update']} loss {last['loss']} "
                    f"lr {last['lr']:.2e} {last['tokens']} tok {last['seconds']}s peak {last['peak_gb']} GB")

    result = lib.run_training(model, target_loss, pool_train, encode, eval_set, out_dir=OUT_DIR, lr=LR,
                              grad_accum=GRAD_ACCUM, warmup_updates=WARMUP_UPDATES,
                              eval_every_updates=eval_every, deadline=deadline, on_progress=progress)
    report["steps"], report["evals"] = result["steps"], result["evals"]
    report["train"] = {**result["summary"], "stop_reason": result["stop_reason"]}
    report["encode_failures"] = {"count": encode.failed, "examples": encode.errors}
    log(f"train: {report['train']}")

    stage("save final adapter")
    model.save_pretrained(str(OUT_DIR / "sft_adapter"))
    report["adapter_mb"] = round(sum(p.stat().st_size for p in (OUT_DIR / "sft_adapter").rglob("*")
                                     if p.is_file()) / 2**20, 1)

    stage("eval after")
    last_eval_update = result["evals"][-1]["update"] if result["evals"] else None
    report["eval_after"] = (result["evals"][-1] if last_eval_update == result["updates"]
                            else lib.evaluate(model, target_loss, eval_set))
    log(f"eval before {report['eval_before']} -> after {report['eval_after']}")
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
