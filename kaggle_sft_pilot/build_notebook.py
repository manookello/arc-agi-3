"""Build the SFT notebooks: `sft-pilot.ipynb` here, and (via `build()`) the full runs in ../kaggle_sft_train*.

    python kaggle_sft_pilot/build_notebook.py
    python kaggle_sft_train/build_notebook.py
    python kaggle_sft_train_v2/build_notebook.py

Do not hand-edit an .ipynb. The Python sources are read off disk and inlined into a cell that writes them
back out on Kaggle, so a notebook cannot drift from the code that was validated. Each directory's
`kernel-metadata.json` is hand-maintained and only validated here.

The environment copies the Corvid arm's proven offline install (same wheelhouse lock and pip flags, same
docker image and machine), minus the four serving-only packages. It overlays transformers 5.8.0 +
huggingface-hub 1.5.0 from corvid-source and peft / accelerate / flash-linear-attention from
arc3-train-wheels, clearing whatever each overlay replaces first (pilot run 1 died on a stale
dist-info). It installs into /tmp so site-packages never lands in saved output.

The corpus is found by file name anywhere under /kaggle/input, so it can come from a dataset (v1:
arc3-sft-bench110-v1) or a kernel's output (v2: arc3-sft-data-v2). An optional held-out corpus is passed
to the training script as TRAIN_HELDOUT_CORPUS.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SERVING_ONLY = ("vllm", "flashinfer-cubin", "flashinfer-python", "xgrammar")
STACK_SOURCES = {
    "driessmit1/arc3-vllm-h100-wheelhouse-v3",
    "amosokello451/corvid-source",
    "nancyadhiambo/arc3-train-wheels-v1",
}
REQUIRED_SOURCES = STACK_SOURCES | {"nancyadhiambo/arc3-sft-bench110-v1"}

PILOT_INTRO = """# ARC-AGI-3 SFT pilot -- LoRA on Qwen3.8-27B

Measures, does not ship. One hour answers four questions before a full training run is funded:
**fit** (peak memory), **speed** (tokens per GPU-hour, hence cost per epoch), **kernels**
(flash-linear-attention in use or the torch fallback), and **signal** (held-out target-token loss
before vs after a few dozen steps). Everything lands in `/kaggle/working/pilot_report.json`.

Built by `kaggle_sft_pilot/build_notebook.py` -- do not edit by hand."""

PILOT_ENV = {
    "PILOT_MAX_TOKENS": "16384",
    "PILOT_TRAIN_SAMPLES": "64",
    "PILOT_EVAL_SAMPLES": "8",
    "PILOT_MAX_MINUTES": "35",
    "PILOT_LR": "1e-4",
    "PILOT_LORA_R": "16",
    "PILOT_SEED": "7",
}

LOCATE = r'''import json, os, shutil, subprocess, sys, time
from pathlib import Path

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
ROOTS = [INPUT / "models", INPUT / "datasets", INPUT]


def find(pattern, predicate=lambda p: True):
    for root in ROOTS:
        if root.is_dir():
            for path in root.rglob(pattern):
                if predicate(path):
                    return path
    raise FileNotFoundError(f"no {pattern} under {INPUT}")


def is_qwen38(config):
    try:
        arch = json.loads(config.read_text()).get("architectures", [])
    except Exception:
        return False
    return "Qwen3_5ForConditionalGeneration" in arch and (config.parent / "model.safetensors.index.json").exists()


WHEELHOUSE = find("requirements.lock").parent
SERVING_WHEELS = find("transformers-5.8.0-py3-none-any.whl").parent
TRAIN_WHEELS = find("peft-0.20.0-py3-none-any.whl").parent
CORPUS = find(CORPUS_NAME)
HELDOUT_CORPUS = find(HELDOUT_NAME) if HELDOUT_NAME else None
MODEL_DIR = find("config.json", is_qwen38).parent
for label, path in [("wheelhouse", WHEELHOUSE), ("serving wheels", SERVING_WHEELS), ("train wheels", TRAIN_WHEELS),
                    ("corpus", CORPUS), ("held-out corpus", HELDOUT_CORPUS), ("model", MODEL_DIR)]:
    print(f"{label:<15} {path}")
print("model files:", sorted(p.name for p in MODEL_DIR.iterdir() if not p.name.endswith(".safetensors")))

gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True)
print("GPU:", gpu.stdout.strip() or gpu.stderr.strip())
assert gpu.returncode == 0 and "RTX PRO 6000" in gpu.stdout.upper(), "expected an RTX Pro 6000"
print("free disk /tmp GB:", round(shutil.disk_usage("/tmp").free / 2**30, 1))'''

INSTALL = r'''TARGET = Path("/tmp/train-site-packages")
shutil.rmtree(TARGET, ignore_errors=True)
TARGET.mkdir(parents=True)

lock = [line.strip() for line in (WHEELHOUSE / "requirements.lock").read_text().splitlines() if line.strip()]
keep = [line for line in lock if line.split("==")[0].lower().replace("_", "-") not in SERVING_ONLY]
requirements = Path("/tmp/train-requirements.txt")
requirements.write_text("\n".join(keep) + "\n")
print(f"lock: {len(lock)} pins, installing {len(keep)} (dropped {sorted(set(lock) - set(keep))})")


def pip(label, *args):
    started = time.time()
    result = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--target", str(TARGET),
                             "--no-compile", "--disable-pip-version-check", "--no-warn-conflicts", *args],
                            capture_output=True, text=True)
    print(f"{label}: rc={result.returncode} in {time.time() - started:.0f}s")
    if result.returncode:
        print(result.stdout[-4000:])
        print(result.stderr[-4000:])
        raise SystemExit(f"pip failed: {label}")


import zipfile


def clear_for_overlay(wheels):
    """Delete what each overlay wheel is about to replace, as the Corvid arm's overlay does.

    `pip install --target` does not remove the version already in the target: the old
    `*.dist-info` survives beside the new one, importlib.metadata keeps reporting the old version,
    and transformers 5.8.0 refuses to import ("huggingface-hub>=1.5.0 ... found 0.36.2"). That is
    exactly how pilot run 1 died.
    """
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
        tops = {n.split("/", 1)[0] for n in names if "/" in n}
        dist = next(t for t in tops if t.endswith(".dist-info")).split("-")[0]
        doomed = {t for t in tops if not t.endswith((".dist-info", ".data"))}
        doomed |= {p.name for p in TARGET.glob(f"{dist}-*.dist-info")}
        doomed |= {p.name for p in TARGET.glob(f"{dist.replace('_', '-')}-*.dist-info")}
        for name in sorted(doomed):
            path = TARGET / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        print(f"  cleared for {wheel.name}: {sorted(doomed)}")


# The Corvid arm's own flags for the wheelhouse install.
pip("wheelhouse", "--find-links", str(WHEELHOUSE), "--requirement", str(requirements),
    "--upgrade", "--ignore-installed", "--only-binary", ":all:")
# The Corvid arm's own overlay: Qwen3.8 does not load without transformers 5.8.0.
serving = [SERVING_WHEELS / "transformers-5.8.0-py3-none-any.whl", SERVING_WHEELS / "huggingface_hub-1.5.0-py3-none-any.whl"]
clear_for_overlay(serving)
pip("serving overlay", "--no-deps", "--upgrade", "--force-reinstall", *map(str, serving))
training = sorted(TRAIN_WHEELS.glob("*.whl"))
clear_for_overlay(training)
pip("training wheels", "--no-deps", "--upgrade", "--force-reinstall", *map(str, training))

ENV = dict(os.environ)
ENV["PYTHONPATH"] = os.pathsep.join(p for p in (str(TARGET), os.environ.get("PYTHONPATH", "")) if p)
probe = subprocess.run([sys.executable, "-c",
                        "import torch, transformers, peft, accelerate, fla; "
                        "print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), "
                        "torch.cuda.get_device_name(0), transformers.__version__, peft.__version__, "
                        "accelerate.__version__, getattr(fla, '__version__', '?'))"],
                       env=ENV, capture_output=True, text=True)
print("probe:", probe.stdout.strip())
if probe.returncode:
    print(probe.stderr[-4000:])
    raise SystemExit("training stack does not import")'''

RUN = r'''run_env = dict(ENV, SFT_CORPUS=str(CORPUS), SFT_MODEL_DIR=str(MODEL_DIR), TOKENIZERS_PARALLELISM="false",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **RUN_ENV)
if HELDOUT_CORPUS is not None:
    run_env["TRAIN_HELDOUT_CORPUS"] = str(HELDOUT_CORPUS)
report_path = WORK / "__REPORT_NAME__"
run_env["__REPORT_ENV__"] = str(report_path)
started = time.time()
process = subprocess.Popen([sys.executable, str(CODE_DIR / "__SCRIPT__")], env=run_env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in process.stdout:
    print(line, end="", flush=True)
code = process.wait()
print(f"exit code {code} after {(time.time() - started) / 60:.1f} min")
report = json.loads(report_path.read_text()) if report_path.exists() else {}
print(json.dumps({k: v for k, v in report.items() if k not in ("steps", "evals", "traceback")}, indent=2))
if report.get("evals"):
    print("evals:", json.dumps(report["evals"], indent=1))
if report.get("traceback"):
    print(report["traceback"])'''


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": source.splitlines(keepends=True)}


def build(out: Path, metadata_path: Path, *, intro: str, script: str, report_name: str, report_env: str,
          run_env: dict, sources: tuple[str, ...], corpus_name: str = "sft_bench110_v1.jsonl",
          heldout_name: str | None = None, required_sources: set[str] = REQUIRED_SOURCES,
          required_kernels: set[str] = frozenset()) -> None:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    missing = required_sources - set(metadata.get("dataset_sources", []))
    if missing:
        raise SystemExit(f"{metadata_path} is missing dataset_sources {sorted(missing)}")
    missing_kernels = required_kernels - set(metadata.get("kernel_sources", []))
    if missing_kernels:
        raise SystemExit(f"{metadata_path} is missing kernel_sources {sorted(missing_kernels)}")
    if metadata.get("enable_internet") or metadata.get("machine_shape") != "NvidiaRtxPro6000":
        raise SystemExit(f"{metadata_path} must pin machine_shape=NvidiaRtxPro6000 with internet off")
    if not any("qwen3.8-27b-bf16" in m for m in metadata.get("model_sources", [])):
        raise SystemExit(f"{metadata_path} must attach the bf16 Qwen3.8-27B weights")
    if metadata.get("code_file") != out.name:
        raise SystemExit(f"{metadata_path} code_file {metadata.get('code_file')!r} != {out.name!r}")
    if script not in sources:
        raise SystemExit(f"{script} is not among the inlined sources {sources}")

    texts = {name: (HERE / name).read_text(encoding="utf-8") for name in sources}
    write_sources = "CODE_DIR = WORK / 'pilot'\nCODE_DIR.mkdir(parents=True, exist_ok=True)\n"
    for name, text in texts.items():
        write_sources += f"(CODE_DIR / {name!r}).write_text({text!r}, encoding='utf-8')\n"
    write_sources += f"RUN_ENV = {run_env!r}\n"
    write_sources += "print('wrote', sorted(p.name for p in CODE_DIR.iterdir()), 'env', RUN_ENV)"
    locate = f"CORPUS_NAME = {corpus_name!r}\nHELDOUT_NAME = {heldout_name!r}\n" + LOCATE
    install = f"SERVING_ONLY = {SERVING_ONLY!r}\n" + INSTALL
    run = (RUN.replace("__REPORT_NAME__", report_name).replace("__REPORT_ENV__", report_env)
           .replace("__SCRIPT__", script))

    cells = [locate, install, write_sources, run]
    for index, source in enumerate(cells):
        compile(source, f"cell {index}", "exec")
    for name, text in texts.items():
        compile(text, name, "exec")

    notebook = {
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
                  *map(code_cell, cells)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}: {len(cells)} code cells, runs {script}, corpus {corpus_name}, held-out {heldout_name}; "
          f"inlined {sorted(texts)}; env {run_env}")


def main() -> int:
    build(HERE / "sft-pilot.ipynb", HERE / "kernel-metadata.json", intro=PILOT_INTRO, script="train_pilot.py",
          report_name="pilot_report.json", report_env="PILOT_OUT", run_env=PILOT_ENV,
          sources=("sft_data.py", "train_pilot.py"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
