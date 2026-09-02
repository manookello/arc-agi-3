"""Build `corvid-nvfp4-arc3-solver.ipynb` from keithtyser's NVFP4 notebook.

Chain of custody, deliberately in this order so each step is separately reviewable:

    _upstream/duck-qwen3-8-flash-next-nvfp4-mtp.ipynb   (his notebook, exactly as pulled)
      -> sha256 freeze gate
      -> rebrand_text()                                  (one implementation, shared with the tree)
      -> our bundle slug
      -> PATCHES                                         (one named patch each)
      -> corvid-nvfp4-arc3-solver.ipynb

This arm differs from `kaggle_submission_corvid/` in exactly one dimension: serving. The policy
tree inside the bundle is the same `notebooks/corvid-source/` tree that arm ships, carrying the
same ACTIVE_ARMS. What changes is the model (Qwen3.8-Flash-Next-NVFP4 rather than
Qwen3.8-27B-FP8) and how it is served (a pinned vLLM nightly extracted from container layers,
with CPU-offloaded PLE and native 3-token MTP, rather than a wheelhouse install).

Two couplings are checked here because both fail SILENTLY -- the run starts, the config is
simply not what you think it is, and you find out from a leaderboard number:

  * `PUBLIC25_VLLM_PROFILE_ENV` in cell 3 sets tuning by env var; `serving_setup.py` reads it by
    env var. Rename one side and the profile is ignored and the server comes up on defaults.
  * the notebook exports `CORVID_KAGGLE_*` and the serving layer reads `CORVID_KAGGLE_*`. Same
    failure mode, except that one at least raises.

Both are asserted against the constants actually present in
`notebooks/corvid-nvfp4-source/serving_setup.py`, which is the file the run will execute.

Run: python kaggle_submission_corvid_nvfp4/build_notebook.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from rebrand_corvid import ACTIVE_ARMS, rebrand_text  # noqa: E402  (needs the path insert above)

SOURCE_NB = HERE / "_upstream" / "duck-qwen3-8-flash-next-nvfp4-mtp.ipynb"
# Pinned so an accidental re-pull of a newer kernel version cannot silently change the baseline.
# Kernel version 14, run 2026-09-01, the offline public-25 draw this arm is derived from.
SOURCE_NB_SHA256 = "72d6f35147b5d1c422a2959cc378727df6b688c4f478c2aa9ad3580b4a247122"

OUT = HERE / "corvid-nvfp4-arc3-solver.ipynb"
METADATA = HERE / "kernel-metadata.json"
BUNDLE = REPO_ROOT / "notebooks" / "corvid-nvfp4-source"

THEIR_BUNDLE = "keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1"
OUR_BUNDLE = "amosokello451/corvid-nvfp4-source"
# His, and attached as his: 7.9 GB of container layers and a 135 GB checkpoint. We do not
# republish either, so rebrand_text's FOREIGN_REF masking keeps both refs intact on purpose.
RUNTIME_DATASET = "keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1"
MODEL_SOURCE = "keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1"

# The run contract from his cell 13. These are the values his 3695-action draw ran at, and the
# ones our offline comparison is against, so the build asserts them rather than trusting the
# rebrand to have left them alone.
RUN_CONTRACT = {
    "bm.solver.max_runtime_s_per_game = 7920.0",
    "bm.solver.analyzer_timeout = 900.0",
    "bm.solver.concurrency = 28",
    "bm.solver.max_actions_per_game = None",
}

HEADER = """# Corvid NVFP4 — ARC-AGI-3 solver

An LLM agent that plays the ARC-AGI-3 competition arcade. A Qwen3.8-Flash-Next-NVFP4 policy is
served locally by vLLM on a single RTX Pro 6000 with native 3-token MTP speculative decoding and
a CPU-offloaded n-gram PLE; the agent sees each frame as both an ascii grid and an upscaled
image, reasons in a Python sandbox, and emits environment actions through a tool call.

This notebook is infrastructure only. It installs the ARC runtime from the competition
wheelhouse, mounts the Corvid NVFP4 source bundle, runs the solver's setup commands (runtime
extraction, PLE patch, vLLM startup), loads the pickled benchmark, plays the games, and writes
results to `/kaggle/working`. The solver itself lives in the attached `corvid-nvfp4-source`
dataset.

Diagnostics are minimised during a real competition rerun (`KAGGLE_IS_COMPETITION_RERUN`) and
kept full otherwise, where the notebook plays the competition's bundled environment files
offline instead of the live gateway.

**Note**: if you copy this notebook you must select the RTX Pro 6000 GPU manually.

*Provenance: the solver derives from the ARC-AGI-3 harness published by the Tufa Labs team
(Harold Bessis, Jeroen Cottaar, Isaiah Pressman, Andries Smit, Michal Tesnar, Stefano Viel),
shared publicly on the competition forum. The scheduling, budgeting and action-filtering changes
on top of it are ours.*
"""

# Replaces his cell 1, which carries a Tufa Labs logo attachment we should not republish under
# our own kernel. The credit it conveyed is kept, in words, here and in HEADER above.
PROVENANCE = """## Serving provenance

The serving layer — pinned vLLM runtime, ModelOpt NVFP4 weights, the FP8 PLE compatibility
patch, native MTP speculative decoding, and the owned-server watchdog — is ported from
[Duck Qwen3.8 Flash Next NVFP4 MTP](https://www.kaggle.com/code/keithtyser/duck-qwen3-8-flash-next-nvfp4-mtp)
by Keith Tyser, itself a serving-only fork of the Tufa Labs Duck harness. Full credit to both.

Our policy tree replaces theirs: the bundle's `src/` is Corvid's, not stock Duck's. The runtime
dataset and the model are attached as published, not redistributed.
"""

# Each patch is (name, anchor, replacement). The anchor must appear in exactly one code cell; a
# patch that matches zero or several places is a build failure rather than a silent no-op.
PATCHES: list[tuple[str, str, str]] = [
    (
        "pickle-alias",
        "# Restore the deployment target and record the real submission state on it.\n",
        # The bundle's own modules are `corvid.*`, but `deploy_target.pkl` and
        # `benchmark_initial.pkl` were pickled against `taaf.*` and name those modules
        # internally. Alias them before either load, or the run dies before a single action.
        # Identical in purpose to the same-named patch in kaggle_submission_corvid; it is needed
        # here for the same reason, because this bundle ships the same pickles.
        "# The pickles below were written against the upstream `taaf` package; the bundle now ships\n"
        "# the same modules as `corvid`. Alias them so pickle can resolve the recorded module paths.\n"
        "import corvid\n"
        "import corvid.benchmark\n"
        "import corvid.deploy_kaggle\n"
        "import corvid.game\n"
        "import corvid.game_api\n"
        "import corvid.solver\n"
        "\n"
        "for _module_name, _module in list(sys.modules.items()):\n"
        '    if _module_name == "corvid" or _module_name.startswith("corvid."):\n'
        '        sys.modules["taaf" + _module_name[len("corvid"):]] = _module\n'
        "\n"
        "# Restore the deployment target and record the real submission state on it.\n",
    ),
]


def cell_sources(nb: dict) -> list[str]:
    return [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in nb["cells"]
    ]


def set_cell(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True) if isinstance(cell["source"], list) else text


def apply_everywhere(nb: dict, transform, *, cell_type: str = "code") -> None:
    for cell in nb["cells"]:
        if cell.get("cell_type") == cell_type:
            source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            set_cell(cell, transform(source))


def module_string_constants(path: Path) -> dict[str, str]:
    """Module-level string constants, read without importing (it touches os.environ at import)."""
    out: dict[str, str] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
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


def notebook_dict_literal(code: str, name: str) -> dict:
    """Read `name = {...}` out of notebook source without executing the cell."""
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)
    raise SystemExit(f"could not find `{name} = {{...}}` in the built notebook")


def check_serving_coupling(code_only: str, full_code: str) -> None:
    """Assert the notebook and the bundle's serving layer agree on every env-var name."""
    setup = BUNDLE / "serving_setup.py"
    if not setup.is_file():
        raise SystemExit(
            f"missing {setup}.\nBuild the bundle first:\n"
            f"  python tools/build_nvfp4_bundle.py --force"
        )

    identity = json.loads((BUNDLE / "SOURCE_IDENTITY.json").read_text(encoding="utf-8"))
    actual = hashlib.sha256(setup.read_bytes()).hexdigest()
    if identity.get("serving_setup_sha256") != actual:
        raise SystemExit(
            "notebooks/corvid-nvfp4-source is stale or hand-edited "
            "(serving_setup.py does not match its manifest); rebuild it before building here"
        )

    const = module_string_constants(setup)
    # Every CORVID_VLLM_* / CORVID_KAGGLE_* name the serving layer is willing to read.
    known = {v for k, v in const.items() if k.endswith("_ENV")}
    known |= set(re.findall(r'os\.environ(?:\.get)?[\[(]"(CORVID_[A-Z_]+)"', setup.read_text(encoding="utf-8")))

    profile = notebook_dict_literal(full_code, "PUBLIC25_VLLM_PROFILE_ENV")
    unknown = sorted(set(profile) - known)
    if unknown:
        raise SystemExit(
            "the vLLM tuning profile sets env vars the serving layer never reads "
            f"(the server would come up on defaults): {unknown}"
        )
    print(f"  profile: {len(profile)} tuning vars, all read by serving_setup.py")

    # The four the serving layer requires the notebook to have exported.
    required = {
        const[name]
        for name in ("BUNDLE_DIR", "WORKING_DIR", "SETUP_ENV_PATH")
        if name in const
    }
    required |= {"CORVID_KAGGLE_BUNDLE_DIR", "CORVID_KAGGLE_WORKING_DIR",
                 "CORVID_KAGGLE_SETUP_ENV", "CORVID_KAGGLE_INPUT_PATHS"}
    missing = sorted(n for n in required if n.startswith("CORVID_") and n not in code_only)
    if missing:
        raise SystemExit(f"the notebook never exports env vars the serving layer reads: {missing}")
    print(f"  handshake: {len(required)} CORVID_KAGGLE_* names exported by the notebook")


def main() -> int:
    if not SOURCE_NB.exists():
        raise SystemExit(
            f"missing {SOURCE_NB}.\nPull it first:\n"
            f"  kaggle kernels pull keithtyser/duck-qwen3-8-flash-next-nvfp4-mtp "
            f"-p {SOURCE_NB.parent} -m"
        )
    raw = SOURCE_NB.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != SOURCE_NB_SHA256:
        raise SystemExit(
            f"upstream notebook changed: {actual} != {SOURCE_NB_SHA256}\n"
            "Re-read the diff before bumping the pin -- his kernel is still being edited."
        )

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    nb = json.loads(raw.decode("utf-8"))

    if not any(THEIR_BUNDLE in src for src in cell_sources(nb)):
        raise SystemExit(f"expected {THEIR_BUNDLE!r} in the upstream notebook, found none")

    apply_everywhere(nb, rebrand_text)
    apply_everywhere(nb, lambda s: s.replace(THEIR_BUNDLE, OUR_BUNDLE))
    apply_everywhere(nb, rebrand_text, cell_type="markdown")

    # Last, so the rebrand rules cannot touch them: both name the upstream authors and their lab
    # on purpose, and running `Tufa -> Corvid` over that would credit their work to us.
    markdown = [c for c in nb["cells"] if c.get("cell_type") == "markdown"]
    set_cell(markdown[0], HEADER)
    markdown[0].pop("attachments", None)
    set_cell(markdown[1], PROVENANCE)
    markdown[1].pop("attachments", None)

    for name, anchor, replacement in PATCHES:
        hits = [
            c for c in nb["cells"]
            if c.get("cell_type") == "code" and anchor in "".join(c["source"])
        ]
        if len(hits) != 1:
            raise SystemExit(f"patch {name!r}: anchor matched {len(hits)} cells, expected exactly 1")
        source = "".join(hits[0]["source"])
        set_cell(hits[0], source.replace(anchor, replacement))
        print(f"  patch {name}: applied")

    body = "\n".join(cell_sources(nb))
    full_code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"
    )
    code_only = "\n".join(
        line for line in full_code.splitlines() if not line.lstrip().startswith("#")
    )

    if THEIR_BUNDLE in code_only:
        raise SystemExit("upstream's bundle ref is still live in code after the swap")
    for source in metadata["dataset_sources"]:
        if source not in body:
            raise SystemExit(f"kernel-metadata declares {source} but the notebook does not")
    if OUR_BUNDLE not in code_only or RUNTIME_DATASET not in code_only:
        raise SystemExit("the notebook must name both our bundle and the runtime dataset in code")

    if metadata.get("model_sources") != [MODEL_SOURCE]:
        raise SystemExit(f"model_sources must be exactly [{MODEL_SOURCE!r}]")
    if "57e612b4" not in (metadata.get("docker_image") or ""):
        raise SystemExit("docker_image must be the 57e612b4 image the other arms ran on")
    if metadata.get("machine_shape") != "NvidiaRtxPro6000":
        # Omitting this once got us a Tesla P100 and an instant assertion failure.
        raise SystemExit("kernel-metadata must pin machine_shape=NvidiaRtxPro6000")
    if metadata.get("enable_internet") is not False:
        raise SystemExit("enable_internet must be false: the scored rerun has no network")

    # The run contract. `analyzer_timeout` is asserted at its stock 900.0 rather than banned:
    # cutting it burned 40% of all game time in l5l6_run, and raising it is untested. See
    # data/run_archive/README.md before touching any of these.
    for required in RUN_CONTRACT:
        if required not in code_only:
            raise SystemExit(f"run contract changed: expected {required!r}")
    # Anchored to the start of a statement: cell 13 also prints the value inside an f-string
    # (`analyzer_timeout={bm.solver.analyzer_timeout}`), which is a log line, not an override.
    strays = [
        line.strip()
        for line in code_only.splitlines()
        if re.match(r"^[\w.]*analyzer_timeout\s*=[^=]", line.strip())
        and line.strip() != "bm.solver.analyzer_timeout = 900.0"
    ]
    if strays:
        raise SystemExit(f"unexpected analyzer_timeout assignment: {strays}")

    if 'sys.modules["taaf"' not in code_only:
        raise SystemExit("pickle-alias shim missing: the unpickle in cell 11 will fail")
    for stale in ("taaf-source-stock", "TAAF_KAGGLE", "TAAF_VLLM", "taaf.kaggle:"):
        if stale in body:
            raise SystemExit(f"{stale!r} survived the rebrand")

    check_serving_coupling(code_only, full_code)

    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(REPO_ROOT)} ({len(nb['cells'])} cells)")
    print(f"bundle: {OUR_BUNDLE}   runtime: {RUNTIME_DATASET}")
    print(f"active arms: {sorted(ACTIVE_ARMS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
