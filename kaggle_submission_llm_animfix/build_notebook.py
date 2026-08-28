"""Generate the animfix notebook from the FROZEN imagefix notebook plus one env block.

The point of this arm is to measure exactly one thing: animation type-1 awareness on top of the
config that scored 1.50. So the notebook is not hand-edited -- it is derived from the frozen
baseline notebook, and the ONLY delta is the block inserted below. If that delta ever fails to
apply, this script raises instead of silently shipping the baseline under a new name (which is
precisely how the 08-14 draw wasted itself on an old imagefix version).

Run: python kaggle_submission_llm_animfix/build_notebook.py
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

# The notebook carries its OWN copy of the dataset list, independent of kernel-metadata.json.
# Patching only the ARM cell left cell 6 still naming taaf-source-imagefix while Kaggle mounted
# taaf-source-animfix, so the two disagreed. Rewrite it here and then assert the two agree.
BASELINE_DATASET = "amosokello451/taaf-source-imagefix"

# Anchor on the tail of the ARM logging statement, so the new block lands immediately after the
# arm is applied and its own log line sits next to `taaf.kaggle: arm_env =`.
ANCHOR = 'if ARM == "A" else "none (shipped defaults)"))'

BLOCK = '''

# --- ANIMATION AWARENESS (this arm's ONLY delta vs the 1.50 baseline) ------------------
# arcengine renders a frame after every internal step, so one action can return a short
# animation, but only raw.frame[-1] was ever shown. We already reported frame COUNTS in the
# 1.50; what was missing is the type-1 case (ft09, sb26): animations whose first and last frame
# are IDENTICAL, so a real, consumed action is indistinguishable from a no-op to anything reading
# the final frame. The agent concluded "that did nothing" and stopped trying it.
#
# With this on, such an action reports board_unchanged plus the transient pixel count and bbox,
# and says so in prose. Deliberately stage 1 only: no retrieval tool and no no-op guard, because
# a guard that cannot see intermediate frames would BLOCK legitimate type-1 actions.
#
# The system prompt is byte-identical either way -- this rides in the runtime observation text --
# so the prefix cache is untouched and a disappointing draw is attributable to the mechanism.
ANIMATION = "1"
os.environ["LOCAL_ANALYZER_ANIMATION"] = ANIMATION
print(f"taaf.kaggle: animation_awareness = {ANIMATION} (stage 1: type-1 detection, no retrieval tool)")'''


def main() -> int:
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    our_dataset = next(s for s in metadata["dataset_sources"] if "taaf" in s.lower())

    nb = json.loads(BASELINE.read_text(encoding="utf-8"))
    hits = 0
    swaps = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = cell["source"]
        joined = src if isinstance(src, str) else "".join(src)
        patched = joined
        if ANCHOR in patched:
            hits += 1
            patched = patched.replace(ANCHOR, ANCHOR + BLOCK, 1)
        if BASELINE_DATASET in patched:
            swaps += patched.count(BASELINE_DATASET)
            patched = patched.replace(BASELINE_DATASET, our_dataset)
        if patched != joined:
            cell["source"] = patched if isinstance(src, str) else patched.splitlines(keepends=True)

    if hits != 1:
        raise SystemExit(
            f"expected the ARM anchor exactly once in {BASELINE.name}, found {hits}. "
            "The baseline notebook changed -- re-read it before shipping this arm."
        )
    if swaps < 1:
        raise SystemExit(
            f"expected {BASELINE_DATASET} in the baseline notebook's DATASET_SOURCES, found none"
        )

    # The notebook's own DATASET_SOURCES and kernel-metadata.json must name the same datasets.
    # When they disagreed, Kaggle mounted animfix but the notebook declared imagefix.
    body = "\n".join(
        c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        for c in nb["cells"] if c.get("cell_type") == "code"
    )
    if BASELINE_DATASET in body:
        raise SystemExit(f"{BASELINE_DATASET} still present after the swap")
    for source in metadata["dataset_sources"]:
        if source not in body:
            raise SystemExit(
                f"kernel-metadata declares {source} but the notebook's DATASET_SOURCES does not"
            )
    if metadata.get("machine_shape") != "NvidiaRtxPro6000":
        # Omitting this got us a Tesla P100 and an instant assertion failure.
        raise SystemExit("kernel-metadata must pin machine_shape=NvidiaRtxPro6000")
    print(f"dataset ref rewritten in {swaps} place(s) -> {our_dataset}")
    print("notebook DATASET_SOURCES agrees with kernel-metadata; machine_shape pinned")

    # PyCF_ALLOW_TOP_LEVEL_AWAIT: notebook cells legitimately `await` at top level (cell 14
    # does), which plain compile() rejects even though Jupyter runs it fine.
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = cell["source"]
            compile(src if isinstance(src, str) else "".join(src), f"cell{i}", "exec",
                    ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"delta vs baseline: +{len(BLOCK.splitlines())} lines in the ARM cell")
    return 0


if __name__ == "__main__":
    sys.exit(main())
