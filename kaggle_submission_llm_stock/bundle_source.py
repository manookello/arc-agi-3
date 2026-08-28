"""Bundle `notebooks/taaf-source-stock/` into our own copy of the 2.18 serving source.

Why a copy: the 2.18 draw ran keithtyser's `taaf-duck-qwen38-serving-v1`, which we cannot modify.
Test-time training has to be built INTO the source bundle, so we need an identical bundle under our
own account to build on. This ships that copy unchanged first, so Phase 1 measures reproduction and
nothing else.

Critically, this bundles `notebooks/taaf-source-stock/` -- the STOCK tree -- not
`notebooks/taaf-source/`, which carries our own edits to five files. Those edits, together with
ARM-A, are what turned 2.18 into 1.18 on the same model.

Usage:
    python kaggle_submission_llm_stock/bundle_source.py
    python kaggle_submission_llm_stock/bundle_source.py --push -m "stock 2.18 source, unmodified"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "notebooks" / "taaf-source-stock"
KERNEL_METADATA = Path(__file__).resolve().parent / "kernel-metadata.json"
BUNDLE_MARKER = "taaf-kaggle-bundle.json"
EXCLUDED_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".venv"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}

# The five files we historically edit. In THIS bundle they must match keithtyser's stock copies,
# so a stray edit cannot silently reintroduce the config that cost us a full point.
STOCK_GUARDED = (
    "src/ARC3-Inference/inference/agent/action_names.py",
    "src/ARC3-Inference/inference/agent/prompts.py",
    "src/ARC3-Inference/inference/agent/python_tool_sandbox.py",
    "src/ARC3-Inference/inference/agent/tool_agent.py",
    "src/ARC3-Inference/inference/framework/solver.py",
)


def dataset_slug() -> str:
    metadata = json.loads(KERNEL_METADATA.read_text(encoding="utf-8"))
    candidates = [s for s in metadata.get("dataset_sources", []) if "taaf" in s.lower()]
    if len(candidates) != 1:
        raise SystemExit(f"expected exactly one taaf dataset, got {candidates}")
    return candidates[0]


def collect_files() -> list[Path]:
    if not (SOURCE_DIR / BUNDLE_MARKER).is_file():
        raise SystemExit(f"{SOURCE_DIR} is missing {BUNDLE_MARKER}; wrong directory?")
    files = []
    for path in sorted(SOURCE_DIR.rglob("*")):
        if not path.is_file():
            continue
        if any(part in EXCLUDED_DIRS for part in path.relative_to(SOURCE_DIR).parts):
            continue
        if path.suffix in EXCLUDED_SUFFIXES:
            continue
        files.append(path)
    return files


def build(stage_dir: Path, slug: str) -> Path:
    stage_dir.mkdir(parents=True, exist_ok=True)
    for stale in stage_dir.glob("*"):
        stale.unlink()

    archive = stage_dir / "taaf-source.zip"
    files = collect_files()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(SOURCE_DIR).as_posix())

    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        missing = [n for n in STOCK_GUARDED if n not in names]
        if missing:
            raise SystemExit(f"staged bundle is missing {missing}; refusing to continue")
        # This bundle must be STOCK: our animation port must not be present.
        if "src/ARC3-Inference/inference/utils/animation.py" in names:
            raise SystemExit("animation.py is in the stock bundle; this is not keithtyser's source")
        setup = bundle.read("setup_commands.json").decode("utf-8")
    if "Qwen3.8-27B-FP8" not in setup:
        raise SystemExit("setup_commands.json does not serve Qwen3.8; wrong source tree")
    print(f"bundle verified: {len(files)} files, stock (no animation.py), serves Qwen3.8")

    metadata_path = stage_dir / "dataset-metadata.json"
    with metadata_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            {"title": slug.split("/", 1)[1], "id": slug, "licenses": [{"name": "CC0-1.0"}]},
            handle,
            indent=2,
        )
        handle.write("\n")

    print(f"staged {len(files)} files -> {archive} ({archive.stat().st_size/1048576:.2f} MB)")
    print(f"dataset: {slug}")
    return archive


def dataset_exists(slug: str) -> bool:
    r = subprocess.run(["kaggle", "datasets", "status", slug], capture_output=True, text=True)
    return r.returncode == 0 and "ready" in (r.stdout or "").lower()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, default=Path(__file__).resolve().parent / "_stage")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("-m", "--message", default="stock 2.18 source")
    args = parser.parse_args()

    slug = dataset_slug()
    build(args.stage_dir, slug)

    if not args.push:
        print(f'\nstaged only. To upload:\n  python {Path(__file__).name} --push -m "{args.message}"')
        return 0

    if dataset_exists(slug):
        cmd = ["kaggle", "datasets", "version", "-p", str(args.stage_dir),
               "-m", args.message, "--dir-mode", "zip"]
    else:
        print(f"{slug} does not exist yet -- creating it")
        cmd = ["kaggle", "datasets", "create", "-p", str(args.stage_dir), "--dir-mode", "zip"]
    print("+ " + " ".join(cmd))
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
