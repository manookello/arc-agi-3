"""Build the CPU kernel that builds G0-F's states on Kaggle (no GPU quota; this PC's RAM is the bottleneck).

    python kaggle_g0f/build_states_notebook.py      # -> kaggle_g0f/states/{notebook.ipynb, kernel-metadata.json}

The kernel attaches our scheduler run's output (its p0 request logs and benchmark.json) plus other Franzen-stack
runs (for the c3 oracle) as kernel sources, installs the ARC runtime from the competition's wheels, and runs
tools/g0f_build.py unchanged -- inlined with the slice of `agent/` it imports -- writing only states.jsonl to the
output. The GPU gate (kaggle_g0f/build_notebook.py) attaches this kernel's output.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT_DIR = HERE / "states"
SLUG = "arc3-g0f-states"
SOURCES = ["agent/__init__.py", "agent/grid_utils.py", "agent/segmentation.py", "agent/board_view.py",
           "agent/avo/__init__.py", "agent/avo/vision.py", "agent/avo/observation.py", "agent/avo/env.py",
           "agent/avo/goals.py", "tools/g0_build.py", "tools/g0f_build.py"]
KERNEL_SOURCES = [
    "nancyadhiambo/franzen-solvedmem-truth-sched-rerun",        # the request logs (v2) + its benchmark.json
    "nancyadhiambo/franzen-solvedmem-truth-rerun",
    "nancyadhiambo/franzen-solvedmem-truth-sched-assay-rerun",
    "dfranzen/arc-agi-3-milestone-2-solution",                 # his 4-pass run
    "hknight888/hknight3-0",
    "vladimiryakunin/df-wm",
]
PER_GAME, ON_PATH_PER_GAME, SEED = 14, 5, 7

CELL = r'''import json, os, subprocess, sys, time
from pathlib import Path

t0 = time.time()
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-warn-conflicts",
                       "--disable-pip-version-check", "--find-links",
                       "/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels", "arc-agi"],
                      stdout=subprocess.DEVNULL)
env_dir = Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files")
assert env_dir.is_dir(), env_dir

src = Path("/tmp/g0f_src")
for rel, text in SOURCES.items():
    path = src / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

# every attached run, linked under /tmp so /kaggle/working never copies the mounted gigabytes
traces = Path("/tmp/run_traces")
traces.mkdir(exist_ok=True)
runs = {}
for bench in sorted(Path("/kaggle/input").rglob("benchmark.json")):
    name = "__".join(bench.parent.relative_to("/kaggle/input").parts)
    (traces / name).symlink_to(bench.parent, target_is_directory=True)
    runs[name] = bench.parent
request = [n for n, d in runs.items() if "franzen-solvedmem-truth-sched-rerun" in n and any(d.glob("*_p0_requests.jsonl"))]
print("runs:", json.dumps({n: len(list(d.glob("*_requests.jsonl"))) for n, d in runs.items()}, indent=1), flush=True)
assert len(request) == 1, request
os.environ.update(G0F_TRACES=str(traces), G0F_REQUEST_RUN=request[0], G0F_ORACLE_RUNS=",".join(runs),
                  G0F_ENV_DIR=str(env_dir))
sys.path[:0] = [str(src), str(src / "tools")]
import logging
logging.disable(logging.INFO)
import g0f_build

n = g0f_build.build(PER_GAME, ON_PATH_PER_GAME, SEED, False, Path("/kaggle/working/states.jsonl"))
size = Path("/kaggle/working/states.jsonl").stat().st_size / 1e6
print(f"g0f states: {n} written ({size:.0f} MB) in {(time.time() - t0) / 60:.1f} min", flush=True)'''


def build() -> tuple[dict, dict]:
    sources = {rel: (REPO / rel).read_text(encoding="utf-8") for rel in SOURCES}
    head = (f"SOURCES = {json.dumps(sources)}\nPER_GAME, ON_PATH_PER_GAME, SEED = {PER_GAME}, {ON_PATH_PER_GAME}, {SEED}\n")
    code = head + CELL
    compile(code, "states cell", "exec")
    intro = ("# ARC-AGI-3 gate G0-F -- build the states (CPU)\n\n"
             "Rebuilds real Franzen-harness decisions from our scheduler run's request logs in the offline engine, "
             "checks each against its board image, and adds the c1/c2/c3 hindsight contexts. Output: "
             "`states.jsonl`, read by the GPU gate `arc3-g0f-gap`.\n\n"
             "Built by `kaggle_g0f/build_states_notebook.py` -- do not edit by hand.")
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "cells": [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
                    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": code.splitlines(keepends=True)}]}
    franzen_meta = json.loads((REPO / "notebooks" / "milestone2" / "dfranzen" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta = {"id": f"nancyadhiambo/{SLUG}", "title": SLUG, "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "dataset_sources": [], "kernel_sources": KERNEL_SOURCES,
            "competition_sources": ["arc-prize-2026-arc-agi-3"], "model_sources": [],
            "docker_image": franzen_meta.get("docker_image")}
    return nb, meta


def main() -> int:
    nb, meta = build()
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote kaggle_g0f/states/notebook.ipynb ({len(json.dumps(nb)) / 1e3:.0f} KB) id={meta['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
