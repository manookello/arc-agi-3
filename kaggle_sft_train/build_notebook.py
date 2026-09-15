"""Build `sft-train.ipynb`: the full SFT epoch, LoRA on Qwen3.8-27B over the whole community-game corpus.

    python kaggle_sft_train/build_notebook.py

Same environment and cells as the pilot that proved the stack (`kaggle_sft_pilot/build_notebook.py`),
running `train_full.py` instead of `train_pilot.py`. The training code lives beside the pilot's, in
`kaggle_sft_pilot/`, and is inlined from there. Do not hand-edit the .ipynb.

Budget, from the pilot (nancyadhiambo/arc3-sft-pilot v3): 3.73M tokens/GPU-hour and a 19.8M-token capped
epoch give ~5.3 GPU-hours of training. Add 48-sample evaluations before training and at 4 points in it
(~5 min each), the rehearsal and the model load, and it comes to ~6 hours. TRAIN_MAX_HOURS=10 stops
training with room to save and evaluate inside Kaggle's 12-hour session.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "kaggle_sft_pilot"
sys.path.insert(0, str(PILOT))
import build_notebook as shared  # noqa: E402  (kaggle_sft_pilot/build_notebook.py)

INTRO = """# ARC-AGI-3 SFT -- full epoch, LoRA on Qwen3.8-27B

One pass over the community-game corpus (public 25 held out), on the stack the pilot proved: bf16
weights, LoRA r=16 on every language_model Linear, fla kernels, loss only at target positions. The whole
training loop is rehearsed on a 4-layer random model before the checkpoint loads. Held-out loss is
measured before training and at four checkpoints; adapters land in `/kaggle/working/checkpoints/` and
`/kaggle/working/sft_adapter/`, the report in `/kaggle/working/train_report.json`.

Built by `kaggle_sft_train/build_notebook.py` -- do not edit by hand."""

RUN_ENV = {
    "TRAIN_MAX_TOKENS": "16384",   # the cap the pilot measured: 74.7 GB peak, 0 OOMs
    "TRAIN_EVAL_SAMPLES": "48",
    "TRAIN_LR": "2e-4",            # accumulation means ~4x fewer updates than the pilot's 1e-4 per sample
    "TRAIN_LORA_R": "16",
    "TRAIN_SEED": "7",             # same held-out games as the pilot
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
        shared.build(HERE / "sft-train.ipynb", HERE / "kernel-metadata.json", intro=INTRO, script="train_full.py",
                     report_name="train_report.json", report_env="TRAIN_REPORT", run_env=RUN_ENV,
                     sources=("sft_data.py", "sft_train_lib.py", "train_full.py"))
    finally:
        shared.HERE = original_here
    return 0


if __name__ == "__main__":
    sys.exit(main())
