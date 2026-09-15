"""Build `sft-train-v2.ipynb`: SFT v2 -- LoRA on Qwen3.8-27B over the public-25 TRAIN half, rebalanced.

    python kaggle_sft_train_v2/build_notebook.py

Identical training stack and code to v1 (`kaggle_sft_train/`), which trained and served cleanly. The
only change is the data -- the v1 adapter learned to act sooner and lost 40% of its levels:

  * corpus `sft_public25_v2_train.jsonl`: Qwen3.8-27B-FP8's own winning play on 13 public games,
    action-calling targets rebalanced to the base model's 43.6%
  * held-out corpus `sft_public25_v2_heldout.jsonl`: the other 12 public games, evaluated only
  * both come from the CPU notebook `nancyadhiambo/arc3-sft-data-v2`, attached as a kernel source

Do not hand-edit the .ipynb.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "kaggle_sft_pilot"
sys.path.insert(0, str(PILOT))
import build_notebook as shared  # noqa: E402  (kaggle_sft_pilot/build_notebook.py)

DATA_KERNEL = "nancyadhiambo/arc3-sft-data-v2"

INTRO = f"""# ARC-AGI-3 SFT v2 -- LoRA on Qwen3.8-27B, public-25 train half

The v1 stack, unchanged, on v2 data: Qwen3.8-27B-FP8's own winning play on 13 public games, with
action-calling targets rebalanced to the base model's 43.6%. Held-out loss is measured only on the other 12
games. Corpora come from `{DATA_KERNEL}`. The whole loop is rehearsed on a 4-layer random model before
the checkpoint loads.

Built by `kaggle_sft_train_v2/build_notebook.py` -- do not edit by hand."""

RUN_ENV = {
    "TRAIN_MAX_TOKENS": "16384",   # v1 peaked at 93.0 GB of 95 at this cap
    "TRAIN_EVAL_SAMPLES": "48",
    "TRAIN_LR": "2e-4",            # v1's rate: the data is the variable, not the optimiser
    "TRAIN_LORA_R": "16",
    "TRAIN_SEED": "7",
    "TRAIN_GRAD_ACCUM": "4",
    "TRAIN_WARMUP_UPDATES": "10",
    "TRAIN_EVALS": "4",
    "TRAIN_MAX_HOURS": "10.0",
    "TRAIN_LIMIT_SAMPLES": "0",
}


def main() -> int:
    original_here = shared.HERE
    shared.HERE = PILOT  # sources are read from kaggle_sft_pilot/
    try:
        shared.build(HERE / "sft-train-v2.ipynb", HERE / "kernel-metadata.json", intro=INTRO,
                     script="train_full.py", report_name="train_report.json", report_env="TRAIN_REPORT",
                     run_env=RUN_ENV, sources=("sft_data.py", "sft_train_lib.py", "train_full.py"),
                     corpus_name="sft_public25_v2_train.jsonl", heldout_name="sft_public25_v2_heldout.jsonl",
                     required_sources=shared.STACK_SOURCES, required_kernels={DATA_KERNEL})
    finally:
        shared.HERE = original_here
    return 0


if __name__ == "__main__":
    sys.exit(main())
