"""Build `sft-train-v3.ipynb`: SFT v3 -- LoRA on Qwen3.8-27B over the public-25 TRAIN half, selection fixed.

    python kaggle_sft_train_v3/build_notebook.py

Identical training stack, code and hyperparameters to v1 and v2, which both trained and served cleanly.
The only change is the data, and within the data the only change is the SELECTION:

  * corpus `sft_public25_v3_train.jsonl`: the same 13 public games and the same source runs as v2, but
    calls inside a level the run never completed are KEPT at loss weight 0.3 instead of discarded, and
    there is NO action-share rebalancing. v2's post-mortem identified that selection -- not the
    action/inspection mix -- as the cause of the act-sooner drift that cost v1 40% of its levels.
  * held-out corpus `sft_public25_v3_heldout.jsonl`: the other 12 games, built exactly as v2 built its
    held-out set, so held-out loss stays comparable across v1, v2 and v3.
  * both come from the CPU notebook `nancyadhiambo/arc3-sft-data-v3`, attached as a kernel source.

The hyperparameters below are v1's and v2's, unchanged and deliberately so: three versions differing
only in data is the only way any of this is attributable. `sft_train_lib.run_training` multiplies each
sample's gradient by its `weight`; a corpus without that key trains exactly as before, so v1 and v2
remain reproducible from the same code.

Do not hand-edit the .ipynb.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "kaggle_sft_pilot"
sys.path.insert(0, str(PILOT))
import build_notebook as shared  # noqa: E402  (kaggle_sft_pilot/build_notebook.py)

DATA_KERNEL = "nancyadhiambo/arc3-sft-data-v3"

INTRO = f"""# ARC-AGI-3 SFT v3 -- LoRA on Qwen3.8-27B, public-25 train half, selection fixed

The v1/v2 stack and hyperparameters, unchanged, on v3 data. v1 trained only on levels the model
completed and learned to act sooner (+8.0 pp act share, -40% levels). v2 rebalanced the target mix to
43.6% and still carried +4.67 pp, because the bias lives in *which* calls are kept, not in their ratio.
v3 keeps the discarded half -- calls inside levels the run never finished -- at loss weight 0.3, with no
rebalancing at all. On CPU that lands the corpus at 45.9% action share against the base model's 43.6%.

Held-out loss is measured on the other 12 games, built exactly as v2 built them. Corpora come from
`{DATA_KERNEL}`. The whole loop is rehearsed on a 4-layer random model before the checkpoint loads.

Built by `kaggle_sft_train_v3/build_notebook.py` -- do not edit by hand."""

# v1's and v2's values, unchanged. The data is the variable.
RUN_ENV = {
    "TRAIN_MAX_TOKENS": "16384",   # v1 peaked at 93.0 GB of 95 at this cap
    "TRAIN_EVAL_SAMPLES": "48",
    "TRAIN_LR": "2e-4",
    "TRAIN_LORA_R": "16",
    "TRAIN_SEED": "7",
    "TRAIN_GRAD_ACCUM": "4",
    "TRAIN_WARMUP_UPDATES": "10",
    "TRAIN_EVALS": "4",
    "TRAIN_MAX_HOURS": "10.0",
    # The built corpus is 3,230 samples / ~66M approx tokens. At the pilot's measured 3.73M
    # tokens/GPU-hour that is ~14 h of training against a 10 h deadline. `run_training` would stop
    # cleanly and still save an adapter, but the cosine schedule is sized from len(samples), so a
    # deadline stop trains a ~60% epoch on a schedule that never finishes decaying -- a second
    # uncontrolled variable on top of the one we are testing.
    #
    # Capping instead keeps the schedule correct: planned_updates = ceil(len(pool_train)/GRAD_ACCUM)
    # is computed after the limit. 2,000 samples is ~8.5 h of training at the measured rate, leaving
    # room for the 55 GB load, the rehearsal, four evals and the adapter save.
    #
    # Recorded confound: v2 trained on ~987 samples, v3 on 2,000, so this arm moves selection AND
    # volume. They are not separable here -- recovering the discarded half IS the extra volume -- and
    # the gate measures WHAT was learned (act-share drift), not how much.
    "TRAIN_LIMIT_SAMPLES": "2000",
}


def main() -> int:
    original_here = shared.HERE
    shared.HERE = PILOT  # sources are read from kaggle_sft_pilot/
    try:
        shared.build(HERE / "sft-train-v3.ipynb", HERE / "kernel-metadata.json", intro=INTRO,
                     script="train_full.py", report_name="train_report.json", report_env="TRAIN_REPORT",
                     run_env=RUN_ENV, sources=("sft_data.py", "sft_train_lib.py", "train_full.py"),
                     corpus_name="sft_public25_v3_train.jsonl", heldout_name="sft_public25_v3_heldout.jsonl",
                     required_sources=shared.STACK_SOURCES, required_kernels={DATA_KERNEL})
    finally:
        shared.HERE = original_here
    return 0


if __name__ == "__main__":
    sys.exit(main())
