"""Bundle `notebooks/taaf-source/` into the animfix arm's own dataset.

Adapted from kaggle_submission_llm_imagefix/bundle_source.py. Two deliberate differences:

  * It targets `taaf-source-animfix`, NOT the frozen `taaf-source-imagefix`. A dataset push does
    not stay scoped to new notebook versions -- it silently changes what every EXISTING notebook
    version does on its next run. Keeping this arm on its own dataset is what lets svid 341188019
    stay a reproducible 1.50 measurement.
  * `--push` creates the dataset on first use and versions it afterwards, since a brand-new slug
    has no version to bump.

The Windows gotchas from the original still apply and are still handled here: `json.dump` to a
plain UTF-8 file (no BOM, which the Kaggle CLI rejects) and `zipfile` (forward-slash entry names,
which Kaggle's Linux extractor needs).

Usage:
    python kaggle_submission_llm_animfix/bundle_source.py
    python kaggle_submission_llm_animfix/bundle_source.py --push -m "animation stage 1"
"""

from __future__ import annotations

import argparse
import json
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

# Files this arm exists to ship. Verified present in the staged zip before any push, because a
# stale staged bundle has already cost us a run once.
REQUIRED_IN_BUNDLE = (
    "src/ARC3-Inference/inference/utils/animation.py",
    "src/ARC3-Inference/inference/framework/solver.py",
    "src/ARC3-Inference/inference/agent/tool_agent.py",
)


def dataset_slug() -> str:
    """Read the fork slug out of the kernel metadata so the two cannot drift."""
    metadata = json.loads(KERNEL_METADATA.read_text(encoding="utf-8"))
    candidates = [s for s in metadata.get("dataset_sources", []) if "taaf" in s.lower()]
    if len(candidates) != 1:
        raise SystemExit(
            f"expected exactly one taaf dataset in {KERNEL_METADATA.name}, got {candidates}"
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

    # Verify the arm's own files actually made it in, rather than trusting the glob.
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
    missing = [name for name in REQUIRED_IN_BUNDLE if name not in names]
    if missing:
        raise SystemExit(f"staged bundle is missing {missing}; refusing to continue")
    # Content, not just presence: a stale zip would still have the right filenames. Check the
    # actual wiring, since the mechanism is inert without every one of these.
    with zipfile.ZipFile(archive) as bundle:
        read = lambda name: bundle.read(name).decode("utf-8")  # noqa: E731
        contents = {
            "animation.py defines summarize_animation":
                "def summarize_animation" in read(REQUIRED_IN_BUNDLE[0]),
            "solver.py declares the flag":
                '_ANIMATION_ENABLED = _env_int("LOCAL_ANALYZER_ANIMATION", 0)' in read(REQUIRED_IN_BUNDLE[1]),
            "solver.py emits the payload field":
                '"animation": animation_summary,' in read(REQUIRED_IN_BUNDLE[1]),
            "tool_agent.py renders the prose line":
                "animation_line = describe_animation(" in read(REQUIRED_IN_BUNDLE[2]),
            "no-op guard did NOT sneak in":
                "src/ARC3-Inference/inference/agent/noop_guard.py" not in names,
        }
    bad = [k for k, ok in contents.items() if not ok]
    if bad:
        raise SystemExit(f"staged bundle content is wrong: {bad}")
    print(f"bundle verified: {len(REQUIRED_IN_BUNDLE)} files present, {len(contents)} content checks passed")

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


def dataset_exists(slug: str) -> bool:
    result = subprocess.run(
        ["kaggle", "datasets", "status", slug], capture_output=True, text=True
    )
    return result.returncode == 0 and "ready" in (result.stdout or "").lower()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, default=Path(__file__).resolve().parent / "_stage")
    parser.add_argument("--push", action="store_true", help="create or version the dataset")
    parser.add_argument("-m", "--message", default="animation stage 1", help="version notes")
    args = parser.parse_args()

    slug = dataset_slug()
    build(args.stage_dir, slug)

    if not args.push:
        print("\nstaged only. To upload:")
        print(f'  python {Path(__file__).name} --push -m "{args.message}"')
        return 0

    if dataset_exists(slug):
        command = ["kaggle", "datasets", "version", "-p", str(args.stage_dir),
                   "-m", args.message, "--dir-mode", "zip"]
    else:
        print(f"{slug} does not exist yet -- creating it")
        command = ["kaggle", "datasets", "create", "-p", str(args.stage_dir), "--dir-mode", "zip"]

    print("+ " + " ".join(command))
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
