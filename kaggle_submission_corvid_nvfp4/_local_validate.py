"""Validate the NVFP4 arm locally, before spending GPU quota.

Why this matters more here than on the other arms. This arm's setup does three things that only
exist on the Kaggle host -- extract 7.9 GB of container layers, patch vLLM's `ple_layer.py`, and
load a 135 GB NVFP4 checkpoint with the PLE on CPU. None of that can run here. What CAN run here
is everything that fails *before* or *because of* those steps, and each of those failures costs
the same ~30 minutes of quota as a real one:

  * `serving_setup.py` hashes itself against `SOURCE_IDENTITY.json` at startup. A hand-edit or a
    stale bundle is a hard stop on line one of setup.
  * the pickles name `taaf.*` while the bundle ships `corvid.*`. A broken alias kills the run at
    the unpickle, after setup has already succeeded.
  * the tuning profile and the serving layer agree on env-var NAMES or the server silently comes
    up on defaults -- no error, just a different experiment than the one you meant to run.

What this does NOT prove: that the runtime extracts, that the patch applies, that the checkpoint
loads, or that MTP engages. Those are only observable on the RTX Pro 6000.

Usage: python kaggle_submission_corvid_nvfp4/_local_validate.py
"""
from __future__ import annotations

import ast
import hashlib
import importlib.abc
import importlib.machinery
import json
import pathlib
import pickle
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from rebrand_corvid import rebrand_text  # noqa: E402

NOTEBOOK = HERE / "corvid-nvfp4-arc3-solver.ipynb"
METADATA = HERE / "kernel-metadata.json"
UPSTREAM = HERE / "_upstream" / "duck-qwen3-8-flash-next-nvfp4-mtp.ipynb"
BUNDLE = REPO_ROOT / "notebooks" / "corvid-nvfp4-source"
STOCK = REPO_ROOT / "notebooks" / "nvfp4-serving-stock"
POLICY = REPO_ROOT / "notebooks" / "corvid-source"

SERVING_REBRANDED = [
    "serving_setup.py",
    "serving_teardown.py",
    "vllm_server_watchdog.py",
    "setup_commands.json",
    "teardown_commands.json",
]
SERVING_VERBATIM = [
    "vllm-patches/apply_radixark_nvfp4_ple_fp8_patch.py",
    "vllm-patches/PATCH_IDENTITY.json",
    "vllm-patches/radixark_nvfp4_ple_fp8.patch",
    "vllm-patches/README.md",
]

FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILURES.append(label)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_cells(nb: dict) -> list[str]:
    return [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    ]


def module_string_constants(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError):
                    continue
                if isinstance(value, str):
                    out[target.id] = value
    return out


def dict_literal(code: str, name: str):
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)
    return None


def iter_tree(root: Path) -> list[Path]:
    skip = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".venv"}
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and not any(part in skip for part in p.relative_to(root).parts)
        and p.suffix not in {".pyc", ".pyo"}
    ]


def load_pickles_through_alias() -> str:
    """Replay the notebook's alias shim, then load both pickles."""

    class StubLoader(importlib.abc.Loader):
        def create_module(self, spec):
            module = types.ModuleType(spec.name)
            module.__path__ = []
            return module

        def exec_module(self, module):
            pass

    class StubFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            # imageio is a diagnostics-only dependency present on Kaggle, absent here.
            if fullname.split(".")[0] == "imageio":
                return importlib.machinery.ModuleSpec(fullname, StubLoader(), is_package=True)
            return None

    sys.meta_path.insert(0, StubFinder())
    sys.path.insert(0, str(BUNDLE / "src" / "corvid-framework" / "src"))
    sys.path.insert(0, str(BUNDLE / "src" / "ARC3-Inference"))
    # The pickles were written on Linux and carry PosixPath instances.
    pathlib.PosixPath = pathlib.WindowsPath

    import corvid  # noqa: F401
    import corvid.benchmark  # noqa: F401
    import corvid.deploy_kaggle  # noqa: F401
    import corvid.game  # noqa: F401
    import corvid.game_api  # noqa: F401
    import corvid.solver  # noqa: F401

    for name, module in list(sys.modules.items()):
        if name == "corvid" or name.startswith("corvid."):
            sys.modules["taaf" + name[len("corvid"):]] = module

    target = pickle.loads((BUNDLE / "deploy_target.pkl").read_bytes())
    bm = pickle.loads((BUNDLE / "benchmark_initial.pkl").read_bytes())
    return (
        f"target.max_runtime_s={target.max_runtime_s:.0f}s  "
        f"solver.concurrency={bm.solver.concurrency}  "
        f"per_game={bm.solver.max_runtime_s_per_game:.0f}s"
    )


def main() -> int:
    for path in (NOTEBOOK, METADATA, UPSTREAM):
        if not path.is_file():
            raise SystemExit(f"missing {path}; run build_notebook.py first")
    if not (BUNDLE / "serving_setup.py").is_file():
        raise SystemExit("missing the bundle; run tools/build_nvfp4_bundle.py --force first")

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    cells = code_cells(nb)
    joined = "\n".join(cells)

    print("notebook")
    ok = True
    for i, source in enumerate(cells):
        try:
            # cell 15 awaits bm.run() at top level.
            compile(source, f"<cell {i}>", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except SyntaxError as exc:
            ok = False
            check(f"cell {i} compiles", False, f"{exc}")
    check(f"all {len(cells)} code cells compile", ok)
    check("pickle alias registered before the unpickle",
          'sys.modules["taaf"' in joined
          and joined.index('sys.modules["taaf"') < joined.index("deploy_target.pkl"))
    for stale in ("TAAF_KAGGLE", "TAAF_VLLM", "taaf.kaggle:", "taaf-source-stock"):
        check(f"{stale!r} does not survive the rebrand", stale not in joined)

    print("\nmetadata / notebook agreement")
    declared = metadata.get("dataset_sources", [])
    for source in declared:
        check(f"notebook names {source}", source in joined)
    nb_sources = dict_literal(joined, "DATASET_SOURCES")
    if nb_sources is None:
        nb_sources = []
        for node in ast.parse(joined).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "DATASET_SOURCES":
                nb_sources = ast.literal_eval(node.value)
    check("notebook DATASET_SOURCES == kernel-metadata dataset_sources",
          sorted(nb_sources) == sorted(declared), f"{nb_sources}")
    check("machine_shape pinned to NvidiaRtxPro6000",
          metadata.get("machine_shape") == "NvidiaRtxPro6000")
    check("enable_internet is false", metadata.get("enable_internet") is False)
    check("model_sources names the NVFP4 checkpoint",
          metadata.get("model_sources") == [
              "keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1"
          ])

    print("\nbundle reproducibility")
    # Recompute the rename from the frozen stock in memory. Any hand-edit to the bundle's serving
    # layer shows up here, without touching the tree on disk.
    drift = []
    for rel in SERVING_REBRANDED:
        expected = rebrand_text((STOCK / rel).read_bytes().decode("utf-8"))
        expected = expected.replace(
            'SOURCE_DATASET = "keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1"',
            'SOURCE_DATASET = "amosokello451/corvid-nvfp4-source"',
        ).replace('        "MULTIMODAL_UPSCALE": "4",\n', '        "MULTIMODAL_UPSCALE": "8",\n')
        if expected.encode("utf-8") != (BUNDLE / rel).read_bytes():
            drift.append(rel)
    check("serving layer is exactly rebrand(stock) + the named patches", not drift, str(drift))
    check("vllm-patches byte-identical to stock (sha-pinned inside serving_setup.py)",
          all((BUNDLE / r).read_bytes() == (STOCK / r).read_bytes() for r in SERVING_VERBATIM))

    policy_drift = [
        p.relative_to(BUNDLE / "src").as_posix()
        for p in iter_tree(BUNDLE / "src")
        if not (POLICY / "src" / p.relative_to(BUNDLE / "src")).is_file()
        or (POLICY / "src" / p.relative_to(BUNDLE / "src")).read_bytes() != p.read_bytes()
    ]
    check("policy tree byte-identical to notebooks/corvid-source",
          not policy_drift, f"{len(policy_drift)} differ" if policy_drift else "")
    check("no __pycache__ / .pyc shipped in the bundle",
          not list(BUNDLE.rglob("__pycache__")) and not list(BUNDLE.rglob("*.pyc")))

    print("\nKaggle-side identity check (replica)")
    setup = BUNDLE / "serving_setup.py"
    const = module_string_constants(setup)
    identity = json.loads((BUNDLE / "SOURCE_IDENTITY.json").read_text(encoding="utf-8"))
    check("serving_setup.py self-hash matches SOURCE_IDENTITY.json",
          identity.get("serving_setup_sha256") == sha(setup))
    check("model manifest hash agrees",
          identity.get("model_manifest_sha256") == const["MODEL_MANIFEST_SHA256"])
    check("runtime manifest hash agrees",
          identity.get("runtime_manifest_sha256") == const["VLLM_RUNTIME_MANIFEST_SHA256"])
    check("model revision agrees",
          (identity.get("model") or {}).get("hf_revision") == const["MODEL_HF_REVISION"])
    check("runtime dataset agrees",
          (identity.get("runtime") or {}).get("kaggle_dataset") == const["RUNTIME_DATASET"])
    check("bundle names itself as the source dataset",
          const["SOURCE_DATASET"] == "amosokello451/corvid-nvfp4-source")

    print("\nserving coupling (silent-failure guards)")
    setup_text = setup.read_text(encoding="utf-8")
    known = {v for k, v in const.items() if k.endswith("_ENV")}
    profile = dict_literal(joined, "PUBLIC25_VLLM_PROFILE_ENV") or {}
    unknown = sorted(set(profile) - known)
    check("every tuning var in the profile is read by serving_setup.py",
          not unknown, str(unknown))
    check("profile is the measured winner (mtp3 / 8 seqs / no prefix cache)",
          profile.get("CORVID_VLLM_MTP_TOKENS") == "3"
          and profile.get("CORVID_VLLM_MAX_NUM_SEQS") == "8"
          and profile.get("CORVID_VLLM_ENABLE_PREFIX_CACHING") == "0",
          f"{len(profile)} vars")
    for name in ("CORVID_KAGGLE_BUNDLE_DIR", "CORVID_KAGGLE_WORKING_DIR",
                 "CORVID_KAGGLE_SETUP_ENV", "CORVID_KAGGLE_INPUT_PATHS"):
        check(f"notebook exports {name}", name in joined)
    check("vision-8x survived into the analyzer environment",
          '"MULTIMODAL_UPSCALE": "8"' in setup_text)
    check("PLE CPU offload still enabled", '"VLLM_PLE_CPU_OFFLOAD": "1"' in setup_text)
    check("analyzer output cap left at the server default",
          '"LOCAL_ANALYZER_MAX_OUTPUT": "0"' in setup_text)

    print("\npickles")
    try:
        summary = load_pickles_through_alias()
        check("both pickles load through the alias shim", True, summary)
    except Exception as exc:  # noqa: BLE001 - any failure here is the thing we are testing for
        check("both pickles load through the alias shim", False, f"{type(exc).__name__}: {exc}")

    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): " + "; ".join(FAILURES))
        return 1
    print("all checks passed")
    print("NOT covered locally: layer extraction, PLE patch, NVFP4 load, MTP engagement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
