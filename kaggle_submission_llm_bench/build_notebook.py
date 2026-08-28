"""Build the 4-pass MEASUREMENT kernel. This is never a draw -- it exists to reject bad configs.

Why it exists: 12 of our 25 games flipped between zero and non-zero across two single-pass runs,
so any decision taken on a 1-pass benchmark is noise. That is exactly what produced the "+69%
mean" reading for Qwen3.8 -- which then drew 1.18. Four offline improvements in a row have failed
to reach the leaderboard.

n_passes=4 matches the rerun's ~4.4 passes. Budget: 100 runs / concurrency 28 ~ 3.6 waves x 132
min ~ 8 h, inside Kaggle's 12 h limit. The guard is `not TRUE_SUBMISSION`, so a scored rerun would
still be 1 pass -- but this kernel must not be submitted regardless.

Two arms, so the throttle is measured against its own control rather than against a 1-pass run:
    python kaggle_submission_llm_bench/build_notebook.py --arm throttled   (MAX_OUTPUT/TOOL_STEPS capped)
    python kaggle_submission_llm_bench/build_notebook.py --arm control     (uncapped, today's config)
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "kaggle_submission_llm_imagefix" / "arc_agi_3_duck_llm_solver.ipynb"
OUT = HERE / "arc_agi_3_duck_llm_solver.ipynb"
METADATA = HERE / "kernel-metadata.json"

N_PASSES = 4
ARM_ANCHOR = 'if ARM == "A" else "none (shipped defaults)"))'
PASSES_ANCHOR = "bm.n_passes = 1"

REWRITES = (
    ("amosokello451/taaf-source-imagefix", "amosokello451/taaf-source-animfix"),
    ("driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot", "jakobbrggen/qwen3-8-27b-fp8-hf-snapshot"),
)

# Qwen3.8 costs 2135 tokens/action against Qwen3.6's 738 (2.89x). Our own notes say to judge model
# swaps on tokens/action -- a previous swap failed at only 1.9x. Both offline runs hit the 132-min
# per-game cap, so under a fixed clock that 2.89x is paid directly in actions not taken.
# Thinking stays ON: it is where 3.8's per-action quality comes from, and killing it would discard
# the reason we wanted the model. Cap the budget instead.
THROTTLE = {"MAX_OUTPUT": '"2048"', "TOOL_STEPS": '"8"'}

MODEL_BLOCK = '''

# --- base model: Qwen3.8 (see kaggle_submission_llm_q38) -------------------------------
os.environ["TAAF_MODEL_REF"] = "jakobbrggen/qwen3-8-27b-fp8-hf-snapshot"
os.environ["TAAF_SERVED_MODEL_NAME"] = "Qwen/Qwen3.8-27B-FP8"
print(f"taaf.kaggle: model_ref = {os.environ['TAAF_MODEL_REF']}")
print(f"taaf.kaggle: served_model_name = {os.environ['TAAF_SERVED_MODEL_NAME']}")

# Animation off: one variable at a time.
os.environ["LOCAL_ANALYZER_ANIMATION"] = "0"
print("taaf.kaggle: animation_awareness = 0")
print("taaf.kaggle: BENCH KERNEL -- measurement only, do NOT submit")'''

PASSES_BLOCK = f'''# --- 4 passes offline: the whole point of this kernel ---------------------------------
# 12/25 games flipped zero<->non-zero between two 1-pass runs, so 1 pass cannot rank configs.
# 4 passes matches the rerun's ~4.4. Guarded on `not TRUE_SUBMISSION`; 100 runs ~ 8 h.
bm.n_passes = 1 if TRUE_SUBMISSION else {N_PASSES}
print(f"taaf.kaggle: n_passes = {{bm.n_passes}} "
      f"({{'submission' if TRUE_SUBMISSION else 'BENCH 4-pass'}})")'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("throttled", "control"), default="throttled")
    args = ap.parse_args()

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    nb = json.loads(BASELINE.read_text(encoding="utf-8"))
    arm_hits = pass_hits = 0
    throttled: dict[str, str] = {}

    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = cell["source"]
        joined = src if isinstance(src, str) else "".join(src)
        patched = joined

        if ARM_ANCHOR in patched:
            arm_hits += 1
            patched = patched.replace(ARM_ANCHOR, ARM_ANCHOR + MODEL_BLOCK, 1)

        if PASSES_ANCHOR in patched:
            pass_hits += 1
            patched = patched.replace(PASSES_ANCHOR, PASSES_BLOCK, 1)

        if args.arm == "throttled":
            for key, value in THROTTLE.items():
                needle = f'{key} = ""'
                if needle in patched:
                    patched = patched.replace(needle, f"{key} = {value}", 1)
                    throttled[key] = value

        for old, new in REWRITES:
            patched = patched.replace(old, new)

        if patched != joined:
            cell["source"] = patched if isinstance(src, str) else patched.splitlines(keepends=True)

    if arm_hits != 1:
        raise SystemExit(f"expected the ARM anchor exactly once, found {arm_hits}")
    if pass_hits != 1:
        raise SystemExit(f"expected {PASSES_ANCHOR!r} exactly once, found {pass_hits}")
    if args.arm == "throttled" and len(throttled) != len(THROTTLE):
        raise SystemExit(f"throttle did not apply: got {throttled}, wanted {THROTTLE}")

    body = "\n".join(
        c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        for c in nb["cells"] if c.get("cell_type") == "code"
    )
    code_only = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))

    for stale in ("qwen3-6", "vrfai", "taaf-source-imagefix"):
        if stale in code_only:
            raise SystemExit(f"stale reference {stale!r} still in notebook CODE")
    for source in metadata["dataset_sources"]:
        if source not in body:
            raise SystemExit(f"kernel-metadata declares {source} but the notebook does not")
    if metadata.get("machine_shape") != "NvidiaRtxPro6000":
        raise SystemExit("kernel-metadata must pin machine_shape=NvidiaRtxPro6000")
    if f"else {N_PASSES}" not in code_only:
        raise SystemExit("n_passes block did not apply")
    if "OFFLINE_GAME_LIMIT = 25" not in code_only:
        raise SystemExit("expected all 25 games (OFFLINE_GAME_LIMIT = 25)")

    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = cell["source"]
            compile(src if isinstance(src, str) else "".join(src), f"cell{i}", "exec",
                    ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"  arm      : {args.arm}" + (f"  {throttled}" if throttled else "  (uncapped)"))
    print(f"  n_passes : {N_PASSES} offline, 1 if TRUE_SUBMISSION")
    print("  games    : all 25;  model Qwen3.8;  animation off")
    return 0


if __name__ == "__main__":
    sys.exit(main())
