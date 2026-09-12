"""Build `notebooks/corvid-nvfp4-source/` — the NVFP4 arm's Kaggle source bundle.

Chain of custody, deliberately in this order so each step is separately reviewable:

    notebooks/nvfp4-serving-stock/   (keithtyser's serving layer, exactly as pulled)
      -> sha256 gate                  (six files, against his own SOURCE_IDENTITY.json)
      -> rebrand_text()               (same rules as the source tree; one implementation)
      -> PATCHES                      (the deliberate changes, one named patch each)
    notebooks/corvid-source/          (our policy tree, already carrying ACTIVE_ARMS)
      -> copied verbatim
      -> regenerated SOURCE_IDENTITY.json
      -> notebooks/corvid-nvfp4-source/

Why the merge runs in this direction. keithtyser's bundle is stock Duck on the policy side --
his manifest says `policy_source_changes: []` and `unchanged_baseline_file_count: 4400` -- so
his `src/` carries none of our levers. Corvid's `src/` is the same upstream plus the rename plus
whatever `rebrand_corvid.ACTIVE_ARMS` selects. So we keep his serving layer and our policy tree,
not the other way round.

The load-bearing detail: `serving_setup.py` hashes ITSELF at startup and compares against
`SOURCE_IDENTITY.json["serving_setup_sha256"]` (`source_identity()`, line ~603). Renaming one
identifier therefore makes the file refuse to run unless that hash is recomputed here. This
script recomputes it and then asserts the round trip, because the failure mode is a hard stop
~20 minutes into a Kaggle run, after the layer extraction, with the GPU quota already spent.

`vllm-patches/` is copied VERBATIM and must stay that way: `serving_setup.py` pins the byte
count and sha256 of all four files as module constants (`PLE_PATCH_*`), and the diff itself has
to keep matching vLLM's own source context to apply at all.

Run: python tools/build_nvfp4_bundle.py --force
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from rebrand_corvid import ACTIVE_ARMS, rebrand_text  # noqa: E402  (needs the path insert above)

STOCK = REPO_ROOT / "notebooks" / "nvfp4-serving-stock"
POLICY = REPO_ROOT / "notebooks" / "corvid-source"
OUT = REPO_ROOT / "notebooks" / "corvid-nvfp4-source"

OUR_DATASET = "amosokello451/corvid-nvfp4-source"

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".venv"}
SKIP_SUFFIXES = {".pyc", ".pyo"}

# Taken from the frozen serving stock and rebranded.
SERVING_REBRANDED = [
    "serving_setup.py",
    "serving_teardown.py",
    "vllm_server_watchdog.py",
    "setup_commands.json",
    "teardown_commands.json",
]

# Taken from the frozen serving stock byte-for-byte. serving_setup.py pins each of these by size
# AND sha256 (`PLE_PATCH_APPLICATOR_*`, `PLE_PATCH_DIFF_*`, `PLE_PATCH_IDENTITY_*`,
# `PLE_PATCH_README_*`), and the diff must still apply against vLLM's own source.
SERVING_VERBATIM = [
    "vllm-patches/apply_radixark_nvfp4_ple_fp8_patch.py",
    "vllm-patches/PATCH_IDENTITY.json",
    "vllm-patches/radixark_nvfp4_ple_fp8.patch",
    "vllm-patches/README.md",
]

# Taken from notebooks/corvid-source/ byte-for-byte: the policy tree and the pickled benchmark.
# The pickles name `corvid.*` modules, so they belong with corvid-source's `src/`, not his.
POLICY_TREES = ["src"]
POLICY_FILES = ["deploy_target.pkl", "benchmark_initial.pkl"]

# The six files whose sha256 his manifest declares. A mismatch means the frozen stock drifted or
# the download was truncated, and every downstream hash would be wrong.
STOCK_GATE = {
    "serving_setup.py": ("serving_setup_sha256",),
    "serving_teardown.py": ("serving_teardown_sha256",),
    "setup_commands.json": ("setup_commands_sha256",),
    "teardown_commands.json": ("teardown_commands_sha256",),
    "vllm_server_watchdog.py": ("server_watchdog", "sha256"),
    "vllm-patches/radixark_nvfp4_ple_fp8.patch": ("ple_patch", "artifact_sha256"),
}

# Each patch is (name, anchor, replacement), applied to the rebranded serving text. The anchor
# must appear exactly once across the serving files; zero or several matches is a build failure
# rather than a silent no-op. Same contract as build_notebook.py's PATCHES.
PATCHES: list[tuple[str, str, str]] = [
    (
        # The bundle we ship is ours, not his. rebrand_text() masks `keithtyser/<slug>` so the
        # foreign refs survive it intact -- which is right for the runtime and model datasets,
        # since we attach his, but wrong for the source dataset, which is this tree.
        "source-dataset",
        'SOURCE_DATASET = "keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1"',
        f'SOURCE_DATASET = "{OUR_DATASET}"',
    ),
    (
        # ANALYZER_CONTEXT drives BOTH `--max-model-len` (serving_setup.py:2322) and
        # `LOCAL_ANALYZER_CONTEXT_WINDOW` (:2935), so one constant keeps the server and the
        # analyzer in agreement -- which is the only reason this is safe to move.
        #
        # Why it moves. v4 measured the NVFP4 checkpoint at 81.8 GiB of weights on a 94.43 GiB
        # card, leaving the 5 GiB KV cache the profile pins: 105,202 tokens. At 32,768 per
        # request vLLM reported `Maximum concurrency ... 3.21x` while the harness ran 25 games,
        # and the log read `Running: 3 reqs, Waiting: 22 reqs` for the whole run. Halving the
        # context doubles that to 6.4 requests, which is what makes 6 lanes serviceable.
        #
        # The cost is real and should be stated: the analyzer budget goes 31,744 -> 15,360
        # tokens, so history holds roughly 3 assistant turns instead of 6. That is a bet that
        # being served at all beats remembering more, and v4 is the evidence for it -- a queued
        # request blows the 60 s turn box before the model answers, so the deeper history was
        # not being spent on reasoning anyway.
        "context-16k",
        "ANALYZER_CONTEXT = 32_768\n",
        "ANALYZER_CONTEXT = 16_384\n",
    ),
]

# `vision-8x` is three patches, and only one of them lives here. The other two -- `grid-lines`
# (vision_context.py) and `goal-discrimination` (prompts.py) -- are in rebrand_corvid.ALL_PATCHES
# and are gated on ACTIVE_ARMS. This one used to be unconditional, so with the arm dropped from
# ACTIVE_ARMS the bundle shipped ONE THIRD of it: 512x512 images, no grid lines, no goal-
# discrimination prompt, and nothing in `active_arms` saying so. That is the failure this repo
# keeps re-learning -- the tree holds every lever anyone ever added, and an undeclared one is
# indistinguishable from a bug. It matters more on this stack than on FP8: the profile sets
# CORVID_VLLM_ENABLE_PREFIX_CACHING=0, so 8x quadruples an image prefill that is never cached.
if "vision-8x" in ACTIVE_ARMS:
    PATCHES.append(
        (
            # Corvid runs the grid image at 8x; his bundle is at 4x. Everything else in his
            # `persist_analyzer_environment` already matches Corvid's analyzer block exactly --
            # MAX_OUTPUT=0, thinking on, context 32768, temp 0.6 / top_p 0.95 / top_k 20 -- so
            # this is the only analyzer-side difference between the two stacks.
            "vision-8x",
            '        "MULTIMODAL_UPSCALE": "4",\n',
            '        "MULTIMODAL_UPSCALE": "8",\n',
        )
    )

BUNDLE_JSON = {
    "schema_version": 1,
    "created_at": "2026-06-12T09:57:04.082789",
    "benchmark_label": "corvid-harness-kaggle",
    "notebook": "corvid_kaggle_run_share.ipynb",
}

PREAMBLE = """benchmark.label : corvid
benchmark.solver: corvid harness (Qwen3.8-Flash-Next-NVFP4, vLLM + native MTP, single RTX Pro 6000)
benchmark.passes: 1
"""

GIT_STATUS = (
    "corvid-nvfp4-source: built by tools/build_nvfp4_bundle.py from "
    "notebooks/nvfp4-serving-stock (serving) and notebooks/corvid-source (policy).\n"
)

README = """# CORVID NVFP4 Kaggle Source Bundle

Generated by `tools/build_nvfp4_bundle.py`. Do not hand-edit: `serving_setup.py` verifies its
own sha256 against `SOURCE_IDENTITY.json` at startup, so an edit here makes the run refuse to
start. Edit the generator instead and rebuild.

Serving layer from `keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1` (rebranded); policy tree
from `notebooks/corvid-source/`. Requires the runtime dataset
`keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1` and the model
`keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1` to be attached.

This dataset intentionally does not contain Kaggle credentials.
"""

# After the rename, no upstream branding should survive in the serving files. The source-dataset
# patch removes the one foreign ref that contained "duck", so this can be an equality check
# rather than an allowlist.
RESIDUAL = re.compile(r"TAAF|[Tt]aaf|TUFA|[Tt]ufa|Tufalabs|tufalabs|DUCK|[Dd]uck")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dig(value, path: tuple[str, ...]):
    for key in path:
        value = value[key]
    return value


def gate_stock(identity: dict) -> None:
    """Refuse to build unless the frozen stock still matches his declared hashes."""
    bad = []
    for rel, path in STOCK_GATE.items():
        actual = sha256_bytes((STOCK / rel).read_bytes())
        expected = str(dig(identity, path))
        if actual != expected:
            bad.append(f"  {rel}: {actual} != {expected}")
    if bad:
        raise SystemExit(
            "notebooks/nvfp4-serving-stock has drifted from its declared identity:\n"
            + "\n".join(bad)
        )
    print(f"  stock gate: {len(STOCK_GATE)} files match SOURCE_IDENTITY.json")


def iter_tree(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        files.append(path)
    return files


def apply_patches(texts: dict[str, str]) -> dict[str, str]:
    """Apply each named patch exactly once across the serving files."""
    for name, anchor, replacement in PATCHES:
        hits = [rel for rel, text in texts.items() if anchor in text]
        total = sum(texts[rel].count(anchor) for rel in hits)
        if total != 1:
            raise SystemExit(
                f"patch {name!r} matched {total} times (files={hits}); expected exactly 1"
            )
        rel = hits[0]
        texts[rel] = texts[rel].replace(anchor, replacement)
        print(f"  patch {name}: applied in {rel}")
    return texts


def build_identity(stock_identity: dict, written: dict[str, bytes]) -> dict:
    """Regenerate SOURCE_IDENTITY.json so the self-check inside serving_setup.py passes.

    Everything that pins the three indivisible inputs -- model, runtime image, PLE patch -- is
    carried forward verbatim, because we attach exactly his artifacts. Only the hashes of files
    this script rewrote, and the provenance of the bundle itself, change.
    """
    # Run the rename over the carried-forward manifest too. It is not just cosmetic: the recipe
    # records `fast_start_environment`, which names a live env var the rebranded code now reads
    # as CORVID_*. Hex digests cannot contain "taaf"/"duck", and FOREIGN_REF still masks
    # keithtyser's runtime/model slugs, which `source_identity()` compares against the module
    # constants -- so both sides of that comparison move together or not at all.
    identity = json.loads(rebrand_text(json.dumps(stock_identity)))

    identity["serving_setup_sha256"] = sha256_bytes(written["serving_setup.py"])
    identity["serving_teardown_sha256"] = sha256_bytes(written["serving_teardown.py"])
    identity["setup_commands_sha256"] = sha256_bytes(written["setup_commands.json"])
    identity["teardown_commands_sha256"] = sha256_bytes(written["teardown_commands.json"])
    identity["server_watchdog"] = dict(identity.get("server_watchdog") or {})
    identity["server_watchdog"]["sha256"] = sha256_bytes(written["vllm_server_watchdog.py"])
    identity["server_watchdog"]["bytes"] = len(written["vllm_server_watchdog.py"])

    identity["derived_source_dataset"] = OUR_DATASET
    identity["purpose"] = "Corvid NVFP4 arm: keithtyser serving layer, Corvid policy tree"
    identity["corvid"] = {
        "generator": "tools/build_nvfp4_bundle.py",
        "serving_stock": "notebooks/nvfp4-serving-stock",
        "policy_source": "notebooks/corvid-source",
        "active_arms": sorted(ACTIVE_ARMS),
        "patches": [name for name, _, _ in PATCHES],
    }
    # His value describes HIS policy tree. Ours is Corvid's, so the claim would be false.
    identity.pop("policy_source_changes", None)
    identity.pop("baseline", None)
    identity.pop("baseline_replaced_files", None)
    identity.pop("baseline_replaced_old_records", None)
    identity.pop("baseline_replaced_records", None)
    identity.pop("replacement_records", None)
    identity.pop("unchanged_baseline_file_count", None)
    identity.pop("unchanged_baseline_manifest_sha256", None)
    identity["competition_submission_authorized"] = False
    return identity


def module_constants(path: Path) -> dict[str, str]:
    """Read module-level string constants without importing.

    `serving_setup.py` touches os.environ at import time (BUNDLE_DIR and friends), so it cannot
    be imported here -- and importing the thing under test would be the wrong check anyway.
    """
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError):
            continue
        if isinstance(value, str):
            out[target.id] = value
    return out


def replicate_kaggle_identity_check(bundle: Path) -> None:
    """Run the same comparisons `source_identity()` runs on Kaggle, here, for free.

    Every one of these raises RuntimeError inside `main()` on the Kaggle host -- after the 7.9 GB
    runtime extraction, with the GPU quota already spent. They cost nothing to check now.
    """
    setup = bundle / "serving_setup.py"
    const = module_constants(setup)
    identity = json.loads((bundle / "SOURCE_IDENTITY.json").read_text(encoding="utf-8"))

    failures = []

    actual = sha256_bytes(setup.read_bytes())
    if identity.get("serving_setup_sha256") != actual:
        failures.append(
            f"serving_setup_sha256 {identity.get('serving_setup_sha256')} != {actual}"
        )
    if identity.get("model_manifest_sha256") != const["MODEL_MANIFEST_SHA256"]:
        failures.append("model_manifest_sha256 disagrees with MODEL_MANIFEST_SHA256")
    if identity.get("runtime_manifest_sha256") != const["VLLM_RUNTIME_MANIFEST_SHA256"]:
        failures.append("runtime_manifest_sha256 disagrees with VLLM_RUNTIME_MANIFEST_SHA256")
    model = identity.get("model") or {}
    if model.get("hf_repo") != const["MODEL_HF_REPO"]:
        failures.append("model.hf_repo disagrees with MODEL_HF_REPO")
    if model.get("hf_revision") != const["MODEL_HF_REVISION"]:
        failures.append("model.hf_revision disagrees with MODEL_HF_REVISION")
    runtime = identity.get("runtime") or {}
    if runtime.get("image") != const["VLLM_IMAGE"]:
        failures.append("runtime.image disagrees with VLLM_IMAGE")
    if runtime.get("kaggle_dataset") != const["RUNTIME_DATASET"]:
        failures.append(
            f"runtime.kaggle_dataset {runtime.get('kaggle_dataset')!r} != "
            f"RUNTIME_DATASET {const['RUNTIME_DATASET']!r}"
        )

    # Not checked by source_identity(), but it names a live env var and a stale value here is a
    # lie in the manifest that costs an afternoon to track down.
    recipe = identity.get("serving_recipe") or {}
    if recipe.get("fast_start_environment") != const["FAST_START_ENV"]:
        failures.append(
            f"serving_recipe.fast_start_environment {recipe.get('fast_start_environment')!r} != "
            f"FAST_START_ENV {const['FAST_START_ENV']!r}"
        )

    if failures:
        raise SystemExit(
            "the Kaggle-side identity check would fail:\n  " + "\n  ".join(failures)
        )
    print(f"  source_identity() replica: {7} comparisons pass")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace an existing tree")
    args = parser.parse_args()

    if not (STOCK / "serving_setup.py").is_file():
        raise SystemExit(f"{STOCK} is not the frozen serving stock")
    if not (POLICY / "corvid-bundle.json").is_file():
        raise SystemExit(f"{POLICY} is not the corvid source bundle")
    if OUT.exists():
        if not args.force:
            raise SystemExit(f"{OUT} already exists; pass --force to rebuild it")
        shutil.rmtree(OUT)

    stock_identity = json.loads((STOCK / "SOURCE_IDENTITY.json").read_text(encoding="utf-8"))
    print("gate")
    gate_stock(stock_identity)

    # --- serving layer: rebrand, then patch -------------------------------------------------
    print("serving")
    texts: dict[str, str] = {}
    # His two *_commands.json genuinely ship with CRLF and hash to his declared values with it,
    # so the invariant is "do not change the line endings", not "they are LF". Decode/rebrand/
    # encode preserves them; this records the profile so the write-back can prove it.
    endings: dict[str, tuple[int, int]] = {}
    for rel in SERVING_REBRANDED:
        raw = (STOCK / rel).read_bytes()
        endings[rel] = (raw.count(b"\r\n"), raw.count(b"\n"))
        texts[rel] = rebrand_text(raw.decode("utf-8"))
    texts = apply_patches(texts)

    written: dict[str, bytes] = {}
    for rel, text in texts.items():
        residual = sorted(set(RESIDUAL.findall(text)))
        if residual:
            raise SystemExit(f"{rel} still carries upstream branding: {residual}")
        data = text.encode("utf-8")
        if (data.count(b"\r\n"), data.count(b"\n")) != endings[rel]:
            raise SystemExit(f"{rel}: the rebuild changed line endings")
        target = OUT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        written[rel] = data
        print(f"  rebranded {rel} ({len(data)} B)")

    for rel in SERVING_VERBATIM:
        target = OUT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(STOCK / rel, target)
        print(f"  verbatim  {rel} ({target.stat().st_size} B)")

    # --- policy layer: straight copy from corvid-source --------------------------------------
    print("policy")
    copied = 0
    for tree in POLICY_TREES:
        for path in iter_tree(POLICY / tree):
            target = OUT / tree / path.relative_to(POLICY / tree)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
    for rel in POLICY_FILES:
        shutil.copy2(POLICY / rel, OUT / rel)
        copied += 1
    print(f"  copied {copied} files from {POLICY.name}")

    # --- bundle metadata ---------------------------------------------------------------------
    print("metadata")
    (OUT / "corvid-bundle.json").write_bytes(
        (json.dumps(BUNDLE_JSON, indent=2) + "\n").encode("utf-8")
    )
    (OUT / "preamble.txt").write_bytes(PREAMBLE.encode("utf-8"))
    (OUT / "git_status.txt").write_bytes(GIT_STATUS.encode("utf-8"))
    (OUT / "README.dataset.md").write_bytes(README.encode("utf-8"))

    identity = build_identity(stock_identity, written)
    (OUT / "SOURCE_IDENTITY.json").write_bytes(
        (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )

    # --- the round trip that the Kaggle run will perform -------------------------------------
    print("verify")
    on_disk = sha256_bytes((OUT / "serving_setup.py").read_bytes())
    declared = json.loads((OUT / "SOURCE_IDENTITY.json").read_text(encoding="utf-8"))[
        "serving_setup_sha256"
    ]
    if on_disk != declared:
        raise SystemExit(f"self-check would fail on Kaggle: {on_disk} != {declared}")
    print(f"  serving_setup.py self-check OK ({on_disk[:16]})")
    replicate_kaggle_identity_check(OUT)

    text = (OUT / "serving_setup.py").read_text(encoding="utf-8")
    for needle in (
        f'SOURCE_DATASET = "{OUR_DATASET}"',
        'RUNTIME_DATASET = "keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1"',
        'MODEL_HF_REPO = "RadixArk/Qwen3.8-Flash-Next-NVFP4"',
        # Follows ACTIVE_ARMS, like the patch itself. Pinning "8" here kept this check green
        # while `vision-8x` was off, which is half of why the arm shipped undeclared.
        f'"MULTIMODAL_UPSCALE": "{"8" if "vision-8x" in ACTIVE_ARMS else "4"}"',
        # vLLM's own env name -- nothing for the rename to touch, so it must survive verbatim.
        '"VLLM_PLE_CPU_OFFLOAD": "1"',
    ):
        if needle not in text:
            raise SystemExit(f"expected {needle!r} in the built serving_setup.py")
    print("  pinned inputs and patched values present")

    for rel in SERVING_VERBATIM:
        if (OUT / rel).read_bytes() != (STOCK / rel).read_bytes():
            raise SystemExit(f"{rel} must be byte-identical to the stock copy")
    print(f"  {len(SERVING_VERBATIM)} vllm-patches files byte-identical")

    total = len(iter_tree(OUT))
    size = sum(p.stat().st_size for p in iter_tree(OUT))
    print(f"\nbuilt {OUT.relative_to(REPO_ROOT)}: {total} files, {size / 1024 / 1024:.1f} MB")
    print(f"active arms: {sorted(ACTIVE_ARMS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
