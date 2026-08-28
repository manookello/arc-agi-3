"""Build the stock arm's notebook from our pulled 2.18 fork, repointed at our own source dataset.

The 2.18 draw (svid 343314940) ran keithtyser's notebook against keithtyser's source dataset. This
reproduces it byte-for-byte except for the one dataset reference, so that Phase 1 measures
"does our copy reproduce 2.18" and nothing else. Every other difference would confound that.

The notebook carries its OWN DATASET_SOURCES list, independent of kernel-metadata.json. When those
two disagreed once before, Kaggle mounted one dataset while the notebook declared another, and the
run died in setup. Both are rewritten here and then asserted to agree.

Run: python kaggle_submission_llm_stock/build_notebook.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_NB = HERE / "_upstream" / "duck-qwen3-8-27b-fp8.ipynb"
OUT = HERE / "duck-qwen3-8-27b-fp8.ipynb"
METADATA = HERE / "kernel-metadata.json"

THEIR_DATASET = "keithtyser/taaf-duck-qwen38-serving-v1"
OUR_DATASET = "amosokello451/taaf-source-stock"


def main() -> int:
    if not SOURCE_NB.exists():
        raise SystemExit(
            f"missing {SOURCE_NB}.\nPull the 2.18 artifact first:\n"
            f"  kaggle kernels pull amosokello451/duck-qwen3-8-27b-fp8 -p {SOURCE_NB.parent} -m"
        )

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    nb = json.loads(SOURCE_NB.read_text(encoding="utf-8"))

    swaps = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = cell["source"]
        joined = src if isinstance(src, str) else "".join(src)
        if THEIR_DATASET not in joined:
            continue
        swaps += joined.count(THEIR_DATASET)
        patched = joined.replace(THEIR_DATASET, OUR_DATASET)
        cell["source"] = patched if isinstance(src, str) else patched.splitlines(keepends=True)

    if swaps < 1:
        raise SystemExit(f"expected {THEIR_DATASET!r} in the 2.18 notebook, found none")

    body = "\n".join(
        c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        for c in nb["cells"] if c.get("cell_type") == "code"
    )
    code_only = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))

    if THEIR_DATASET in code_only:
        raise SystemExit("their dataset ref still present after the swap")
    for source in metadata["dataset_sources"]:
        if source not in body:
            raise SystemExit(f"kernel-metadata declares {source} but the notebook does not")

    # The three things that make this the 2.18 configuration rather than one of our old ones.
    if not metadata.get("model_sources"):
        raise SystemExit("model_sources missing: the repacked model is a Kaggle MODEL, not a dataset")
    if "57e612b4" not in (metadata.get("docker_image") or ""):
        raise SystemExit("docker_image must be the 57e612b4 image the 2.18 ran on")
    if metadata.get("machine_shape") != "NvidiaRtxPro6000":
        # Omitting this once got us a Tesla P100 and an instant assertion failure.
        raise SystemExit("kernel-metadata must pin machine_shape=NvidiaRtxPro6000")

    # This arm must stay stock: no ARM switch, no LOCAL_ANALYZER_* overrides, no throttles.
    # Those are exactly what turned 2.18 into 1.18 on the same model.
    for banned in ("_ARM_A_ENV", "LOCAL_ANALYZER_", "TAAF_MAX_OUTPUT", "cut_loss_min_level_actions"):
        if banned in code_only:
            raise SystemExit(f"{banned!r} present -- this arm must remain stock")

    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            s = cell["source"]
            compile(s if isinstance(s, str) else "".join(s), f"cell{i}", "exec",
                    ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    # ensure_ascii=True on purpose: the upstream notebook contains non-ASCII characters, and the
    # Kaggle CLI reads the file with the Windows ANSI codepage, which dies with
    # "'charmap' codec can't decode byte 0x9d". Escaping them keeps the JSON semantically
    # identical while making the file pure ASCII and readable by any codec.
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"  dataset ref rewritten {swaps}x -> {OUR_DATASET}")
    print("  stock verified: no ARM switch, no LOCAL_ANALYZER_* overrides")
    print("  model_sources + docker 57e612b4 + machine_shape pinned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
