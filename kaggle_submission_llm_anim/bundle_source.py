"""Re-bundle `notebooks/taaf-source-anim/` into our fork of the public 1.61 dataset.

The 1.61 solver (`jakobbrggen/taaf-anim-arc-agi-3-solver`, source dataset
`jakobbrggen/taaf-kaggle-source-anim-20260807-anim`, CC0) is base TAAF plus two modules we did
not have: `inference/utils/animation.py` and `inference/agent/noop_guard.py`. We fork it so our
runs are reproducible and so we can stack changes on it one at a time.

Stage 0 ships it VERBATIM. Do not edit `notebooks/taaf-source-anim/` until we have our own draws
of the unmodified config to measure against.

Same Windows gotchas handled as the other copies: `json.dump` avoids the BOM that breaks the
Kaggle CLI's metadata parse, and `zipfile` always writes forward-slash entry names (PowerShell's
`Compress-Archive` writes backslashes, which Kaggle's Linux-side extractor flattens into broken
filenames).

Usage:
    python kaggle_submission_llm_anim/bundle_source.py                     # stage only
    python kaggle_submission_llm_anim/bundle_source.py --create            # first upload
    python kaggle_submission_llm_anim/bundle_source.py --push -m "notes"   # new version
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "notebooks" / "taaf-source-anim"
KERNEL_METADATA = Path(__file__).resolve().parent / "kernel-metadata.json"
BUNDLE_MARKER = "taaf-kaggle-bundle.json"
EXCLUDED_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".venv"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def dataset_slug() -> str:
    """Read the fork slug out of the kernel metadata so the two cannot drift."""
    metadata = json.loads(KERNEL_METADATA.read_text(encoding="utf-8"))
    candidates = [s for s in metadata.get("dataset_sources", []) if "taaf" in s.lower()]
    if len(candidates) != 1:
        raise SystemExit(
            f"expected exactly one taaf dataset in {KERNEL_METADATA.name} dataset_sources, "
            f"got {candidates}"
        )
    return candidates[0]


def collect_files() -> list[Path]:
    if not (SOURCE_DIR / BUNDLE_MARKER).is_file():
        raise SystemExit(f"{SOURCE_DIR} is missing the {BUNDLE_MARKER} marker; wrong directory?")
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

    metadata_path = stage_dir / "dataset-metadata.json"
    with metadata_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            {"title": slug.split("/", 1)[1], "id": slug, "licenses": [{"name": "CC0-1.0"}]},
            handle,
            indent=2,
        )
        handle.write("\n")

    print(f"staged {len(files)} files -> {archive} "
          f"({archive.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"dataset: {slug}")
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path,
                        default=Path(__file__).resolve().parent / "_stage")
    parser.add_argument("--push", action="store_true", help="upload a new dataset version")
    parser.add_argument("--create", action="store_true", help="first upload of a new dataset")
    parser.add_argument("-m", "--message", default="update taaf-anim source")
    args = parser.parse_args()

    slug = dataset_slug()
    build(args.stage_dir, slug)

    if not (args.push or args.create):
        print("\nstaged only. To upload:")
        print(f'  python {Path(__file__).name} --create        # first time')
        print(f'  python {Path(__file__).name} --push -m "..."  # thereafter')
        return 0

    if args.create:
        command = ["kaggle", "datasets", "create", "-p", str(args.stage_dir), "--dir-mode", "zip"]
    else:
        command = ["kaggle", "datasets", "version", "-p", str(args.stage_dir),
                   "-m", args.message, "--dir-mode", "zip"]
    print("+ " + " ".join(command))
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
