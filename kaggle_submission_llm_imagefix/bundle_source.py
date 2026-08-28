"""Re-bundle `notebooks/taaf-source/` into the Kaggle fork dataset the HUD kernel loads.

The visible notebook is only glue: the real solver logic comes from the dataset in
`kernel-metadata.json` -> `dataset_sources` (the fork of Tufa Labs'
`jeroencottaar/taaf-kaggle-source-share`). Any edit under `notebooks/taaf-source/src/`
therefore has to be re-uploaded as a new dataset version before a kernel run picks it up.

Written in Python rather than PowerShell on purpose — it sidesteps the two Windows
gotchas that have bitten this pipeline before:
  * `Set-Content -Encoding utf8` writes a BOM, and the Kaggle CLI then fails to parse
    dataset-metadata.json ("Expecting value: line 1 column 1"). `json.dump` to a
    plain UTF-8 file does not.
  * `Compress-Archive` writes backslash zip entry names, which Kaggle's Linux-side
    extraction turns into flat broken filenames. `zipfile` always writes forward
    slashes.

Usage:
    python kaggle_submission_llm_hud/bundle_source.py            # stage only
    python kaggle_submission_llm_hud/bundle_source.py --push -m "batch cap + cut-loss"
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "notebooks" / "taaf-source"
KERNEL_METADATA = Path(__file__).resolve().parent / "kernel-metadata.json"
BUNDLE_MARKER = "taaf-kaggle-bundle.json"
EXCLUDED_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".venv"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def dataset_slug() -> str:
    """Read the fork slug out of the kernel metadata so the two cannot drift."""
    metadata = json.loads(KERNEL_METADATA.read_text(encoding="utf-8"))
    candidates = [
        source
        for source in metadata.get("dataset_sources", [])
        if "taaf" in source.lower()
    ]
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
            # as_posix() keeps entry names forward-slashed for Kaggle's extractor.
            bundle.write(path, path.relative_to(SOURCE_DIR).as_posix())

    # No BOM: json.dump + encoding="utf-8" writes bare UTF-8.
    metadata_path = stage_dir / "dataset-metadata.json"
    with metadata_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            {"title": slug.split("/", 1)[1], "id": slug, "licenses": [{"name": "CC0-1.0"}]},
            handle,
            indent=2,
        )
        handle.write("\n")

    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"staged {len(files)} files -> {archive} ({size_mb:.2f} MB)")
    print(f"dataset: {slug}")
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # Relative to THIS script's folder, not a hard-coded sibling: this file is copied per arm
    # (hud / imagefix / modelswap) and a fixed path would silently stage into the wrong one.
    parser.add_argument("--stage-dir", type=Path, default=Path(__file__).resolve().parent / "_stage")
    parser.add_argument("--push", action="store_true", help="upload a new dataset version")
    parser.add_argument("-m", "--message", default="update taaf source", help="version notes")
    args = parser.parse_args()

    slug = dataset_slug()

    # --- FROZEN -------------------------------------------------------------------------
    # `taaf-source-imagefix` backs the measured baseline (notebook scriptVersionId 341188019,
    # the 1.50 draw). A dataset push does NOT stay scoped to new notebook versions: it silently
    # changes what every EXISTING version does on its next run. That already cost us one
    # comparison -- svid 339758614 scored 1.48 on 08-02 and 0.88 on 08-07 from a byte-identical
    # notebook, with a re-upload in between.
    #
    # So development belongs on `taaf-source-wm` via kaggle_submission_llm_wm/. If you genuinely
    # mean to move the baseline, set TAAF_UNFREEZE_BASELINE=1 and know that every future draw of
    # 341188019 measures something new.
    if args.push and os.environ.get("TAAF_UNFREEZE_BASELINE") != "1":
        raise SystemExit(
            f"REFUSING to push {slug}: it is frozen as the measurement baseline.\n"
            f"Push development to taaf-source-wm instead:\n"
            f"  python kaggle_submission_llm_wm/bundle_source.py --push -m \"...\"\n"
            f"Override only if you mean it: set TAAF_UNFREEZE_BASELINE=1"
        )

    build(args.stage_dir, slug)

    if not args.push:
        print("\nstaged only. To upload:")
        print(f'  kaggle datasets version -p "{args.stage_dir}" -m "{args.message}" --dir-mode zip')
        return 0

    command = [
        "kaggle", "datasets", "version",
        "-p", str(args.stage_dir),
        "-m", args.message,
        "--dir-mode", "zip",
    ]
    print("+ " + " ".join(command))
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
