"""Generate the q38 notebook: the 1.50 config, served by Qwen3.8 instead of Qwen3.6.

Why this arm exists: the ~1.71 public notebook (jakobbrggen/taaf-model-20260815-q38-p1) is
line-for-line ours except the base model, and its harness scored WORSE than ours on the old model
(1.03 vs our 1.50). So the model is the lever, and this arm changes only that.

The swap is notebook-only. `setup_commands.json` already honours env overrides:

    MODEL_REF         = os.environ.get('TAAF_MODEL_REF', '') or 'driessmit1/vrfai-qwen3-6-...'
    SERVED_MODEL_NAME = os.environ.get('TAAF_SERVED_MODEL_NAME', '') or 'vrfai/Qwen3.6-27B-FP8'

and it propagates SERVED_MODEL_NAME to the client as LOCAL_ANALYZER_MODEL_ID /
INFERENCE_ANALYZER_MODEL. Cell 3's `_command_env()` starts from `os.environ.copy()`, so a value set
in cell 0 reaches the setup subprocess. That means NO source-bundle edit, NO pickle rewrite (the
old/new refs differ in length, so byte-patching a pickle would corrupt it), and NO new dataset --
this arm reuses `taaf-source-animfix` with the animation flag OFF, which our own gate proves is
prompt-identical to the 1.50 baseline.

Run: python kaggle_submission_llm_q38/build_notebook.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "kaggle_submission_llm_imagefix" / "arc_agi_3_duck_llm_solver.ipynb"
OUT = HERE / "arc_agi_3_duck_llm_solver.ipynb"
METADATA = HERE / "kernel-metadata.json"

ANCHOR = 'if ARM == "A" else "none (shipped defaults)"))'

# (old, new) rewrites applied to every code cell. The notebook carries its own DATASET_SOURCES
# list independent of kernel-metadata.json -- when those disagreed, Kaggle mounted one dataset
# while the notebook declared another.
REWRITES = (
    ("amosokello451/taaf-source-imagefix", "amosokello451/taaf-source-animfix"),
    ("driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot", "jakobbrggen/qwen3-8-27b-fp8-hf-snapshot"),
)

BLOCK = '''

# --- BASE MODEL SWAP: Qwen3.6 -> Qwen3.8 (this arm's ONLY behavioural delta) -----------
# Read by setup_commands.json, which falls back to the shipped 3.6 refs when these are unset.
# It also exports SERVED_MODEL_NAME to the client as LOCAL_ANALYZER_MODEL_ID /
# INFERENCE_ANALYZER_MODEL, so server and client cannot drift apart.
#
# Qwen3.8-27B-FP8 is a genuine drop-in: model_type qwen3_5, Qwen3_5ForConditionalGeneration,
# fp8, and a vision_config (we need a VLM for MULTIMODAL_CONTEXT=current_grid) -- the same
# architecture class our own vLLM logs name, on the same wheelhouse and the same GPU.
os.environ["TAAF_MODEL_REF"] = "jakobbrggen/qwen3-8-27b-fp8-hf-snapshot"
os.environ["TAAF_SERVED_MODEL_NAME"] = "Qwen/Qwen3.8-27B-FP8"
print(f"taaf.kaggle: model_ref = {os.environ['TAAF_MODEL_REF']}")
print(f"taaf.kaggle: served_model_name = {os.environ['TAAF_SERVED_MODEL_NAME']}")

# Animation stays OFF so exactly one variable moves and the draw is attributable. The code ships
# in the animfix source bundle but is inert at 0, and the prompt is byte-identical either way.
ANIMATION = "0"
os.environ["LOCAL_ANALYZER_ANIMATION"] = ANIMATION
print(f"taaf.kaggle: animation_awareness = {ANIMATION}")'''


def main() -> int:
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))

    nb = json.loads(BASELINE.read_text(encoding="utf-8"))
    hits = 0
    applied = {old: 0 for old, _ in REWRITES}
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = cell["source"]
        joined = src if isinstance(src, str) else "".join(src)
        patched = joined
        if ANCHOR in patched:
            hits += 1
            patched = patched.replace(ANCHOR, ANCHOR + BLOCK, 1)
        for old, new in REWRITES:
            if old in patched:
                applied[old] += patched.count(old)
                patched = patched.replace(old, new)
        if patched != joined:
            cell["source"] = patched if isinstance(src, str) else patched.splitlines(keepends=True)

    if hits != 1:
        raise SystemExit(f"expected the ARM anchor exactly once, found {hits}")
    for old, count in applied.items():
        if count < 1:
            raise SystemExit(f"expected {old!r} in the baseline notebook, found none")

    body = "\n".join(
        c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        for c in nb["cells"] if c.get("cell_type") == "code"
    )

    # No trace of the old model may survive in CODE: a swap that silently does not take is the
    # expensive failure mode (the 08-14 draw was wasted re-running a superseded config).
    # Comments are exempt -- the block above legitimately says "Qwen3.6 -> Qwen3.8" to explain
    # itself, and matching that would be a false positive.
    code_only = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))
    for stale in ("qwen3-6", "Qwen3.6", "vrfai", "taaf-source-imagefix"):
        if stale in code_only:
            raise SystemExit(f"stale reference {stale!r} still present in notebook CODE")

    for source in metadata["dataset_sources"]:
        if source not in body:
            raise SystemExit(f"kernel-metadata declares {source} but the notebook does not")
    if metadata.get("machine_shape") != "NvidiaRtxPro6000":
        # Omitting this got us a Tesla P100 and an instant assertion failure.
        raise SystemExit("kernel-metadata must pin machine_shape=NvidiaRtxPro6000")
    if 'os.environ["LOCAL_ANALYZER_ANIMATION"] = ANIMATION' not in body or 'ANIMATION = "0"' not in body:
        raise SystemExit("animation must be explicitly set to 0 in this arm")

    # PyCF_ALLOW_TOP_LEVEL_AWAIT: notebook cells legitimately await at top level.
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = cell["source"]
            compile(src if isinstance(src, str) else "".join(src), f"cell{i}", "exec",
                    ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    for old, count in applied.items():
        print(f"  rewrote {count}x  {old}")
    print("  no stale qwen3-6/vrfai/imagefix refs; metadata agrees; machine_shape pinned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
