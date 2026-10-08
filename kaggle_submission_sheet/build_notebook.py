"""Build the sheetu12b arms from Scott Le Grand's pinned public notebook.

    python kaggle_submission_sheet/build_notebook.py --arm memory
    python kaggle_submission_sheet/build_notebook.py --all

Upstream is `scottlegrand/taaf-flashnext-sheetu12b-0922` (public LB 5.19; our byte-identical copy drew
4.55). It is Tufa's Duck harness on keithtyser's NVFP4 Flash-Next serving stack plus Scott's
"agentfix" runtime patches (cell 10). Every arm is upstream + named, exactly-once patches; nothing
here edits the Duck source bundle, which is attached as keithtyser's dataset exactly as upstream
attaches it. Do not hand-edit the generated notebooks -- edit this file and rebuild.

Arms -- one lever each against `baseline`, the control (evidence: data/run_archive/README.md, "sheetu12b"):
  baseline   upstream + instrumentation only (the control, and a redraw we can read afterwards)
  refresh    F20 agentfix_refresh.py: fresh context after 16 steps stuck on one level   (ran v1: neutral)
  memory     F21 agentfix_memory.py: the action model survives a level-up, tagged for re-testing
  chrono     F23 agentfix_chrono.py: the frame sheet covers the whole last step, chronologically
  img1       history keeps 1 board image instead of 2 (AGENTFIX_IMAGE_KEEP)
  seqs8      vLLM max_num_seqs 16 -> 8, everything else identical (predicted: no change, see README)
  stack      round 3, aimed at public-25 17: throttle (upstream F10 re-armed at 16 steps) + images (F24,
             distinct previous boards) + reentry (F25, yield re-entries continue the turn) + chrono
  stack-mem  stack + memory (only if the memory arm clears its gate)
  stack-lite throttle + images + chrono (the fallback without the two model-visible text levers)
  mem-noop   memory + F26 (agentfix_noop.py): one factual line naming actions that changed nothing
  mem-idle   memory + F27 (agentfix_idle.py): after 3 non-acting turns in one step, one line: act now
  mem-tools  memory + F28 (agentfix_tools.py): changes/tiles/search/path preloaded in every python call

Instrumentation in every arm (model-invisible): stdout tee, F22 trim events, per-game timing tags,
the 32K context pin. FP8 KV is NOT a lever: `sheetu12b-kvfp8` v1 died at model init with
`NotImplementedError: Qwen3.8-Flash-Next QSA requires a BF16 main KV cache` (qsa.py:187).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
UPSTREAM_NB = HERE / "_upstream" / "taaf-flashnext-sheetu12b-0922.ipynb"
UPSTREAM_NB_SHA256 = "1c93a19c8c59ed6f0f0b13d3c1e65d95a5316235b0b31c4971a3abae0997b8cd"
UPSTREAM_META = HERE / "_upstream" / "kernel-metadata.json"
UPSTREAM_REF = "scottlegrand/taaf-flashnext-sheetu12b-0922"
# Byte-identical to the serving_setup.py inside keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1,
# the bundle this notebook attaches (hash-compared 2026-09-27), so its env-var names are the truth.
SERVING_SETUP = REPO_ROOT / "notebooks" / "nvfp4-serving-stock" / "serving_setup.py"
OWNER = "nancyadhiambo"
NOTEBOOK_NAME = "notebook.ipynb"

# Every lever: env defaults (set before the agentfix sources execute), an inlined module + its install
# call + the report flag that proves it is live, and serving-profile edits. `instrument` is in every arm.
LEVER_SPECS: dict[str, dict] = {
    "instrument": {"env": {"AGENTFIX_INSTRUMENT": "1"}, "module": "agentfix_instrument.py",
                   "install": "install_instrument", "flag": "F22_instrument"},
    "refresh": {"env": {"AGENTFIX_REFRESH": "1", "AGENTFIX_REFRESH_STEPS": "16"}, "module": "agentfix_refresh.py",
                "install": "install_refresh", "flag": "F20_refresh"},
    "memory": {"env": {"AGENTFIX_MEMORY_CARRY": "1"}, "module": "agentfix_memory.py",
               "install": "install_memory", "flag": "F21_memory"},
    "chrono": {"env": {"AGENTFIX_CHRONO": "1", "AGENTFIX_CHRONO_MAX_PANELS": "8", "AGENTFIX_ANIM_KEEP": "8"},
               "module": "agentfix_chrono.py", "install": "install_chrono", "flag": "F23_chrono"},
    "img1": {"env": {"AGENTFIX_IMAGE_KEEP": "1"}},
    "seqs8": {"profile": {"TAAF_VLLM_MAX_NUM_SEQS": "8"}},
    # upstream F10, re-armed: it triggers at 40 steps on one level, which no game ever reaches (max 44 steps
    # per GAME). At 16 steps (94% of clears happen before) a stuck game naps 2x its last step, <= 600 s, so
    # its queue share goes to games on young levels (7%/step clear rate vs 2.2%/step past step 16).
    "throttle": {"override": {"AGENTFIX_STALL": ("0", "1")},
                 "env": {"AGENTFIX_STALL_STEPS": "16", "AGENTFIX_STALL_FRAC": "2.0", "AGENTFIX_STALL_MAX_SLEEP": "600"}},
    "images": {"env": {"AGENTFIX_IMAGE_KEEP": "4", "AGENTFIX_IMAGES_DISTINCT": "1", "AGENTFIX_IMAGES_HISTORY": "2"},
               "module": "agentfix_images.py", "install": "install_images", "flag": "F24_images"},
    "reentry": {"env": {"AGENTFIX_REENTRY": "1"}, "module": "agentfix_reentry.py",
                "install": "install_reentry", "flag": "F25_reentry"},
    # Phase 3 (from the level atlas): F26 answers the NOOP cause, F27 the CLOCK cause
    "noop": {"env": {"AGENTFIX_NOOP": "1", "AGENTFIX_NOOP_BORDER": "2"}, "module": "agentfix_noop.py",
             "install": "install_noop", "flag": "F26_noop"},
    "idle": {"env": {"AGENTFIX_IDLE": "1", "AGENTFIX_IDLE_CALLS": "3"}, "module": "agentfix_idle.py",
             "install": "install_idle", "flag": "F27_idle"},
    # Phase 4: the four things the model's tool code rewrites every call (diff, tile table, BFS, grid path)
    "tools": {"env": {"AGENTFIX_TOOLS": "1"}, "module": "agentfix_tools.py",
              "install": "install_tools", "flag": "F28_tools"},
}
# order matters for the module/install blocks: memory wraps F3's update, refresh wraps analyze, chrono
# rebinds F19's builder, images wraps the outgoing request after F19's strip-old, reentry wraps analyze
# and the prompt outermost, instrument wraps trimming last
MODULE_ORDER = ("memory", "refresh", "chrono", "images", "reentry", "noop", "idle", "tools", "instrument")
ARMS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    "refresh": ("refresh",),
    "memory": ("memory",),
    "chrono": ("chrono",),
    "img1": ("img1",),
    "seqs8": ("seqs8",),
    # round 3 (2026-09-27): the stacked submission aimed at public-25 17 -- see the run archive README
    "stack": ("throttle", "images", "reentry", "chrono"),
    "stack-mem": ("throttle", "images", "reentry", "chrono", "memory"),
    "stack-lite": ("throttle", "images", "chrono"),
    # Phase 3 (2026-09-28): one lever each on top of the memory control -- see the README, "Phase 1"
    "mem-noop": ("memory", "noop"),
    "mem-idle": ("memory", "idle"),
    # Phase 4 (2026-09-28): sandbox helpers on the memory control -- see the README, "Phase 4"
    "mem-tools": ("memory", "tools"),
}
UPSTREAM_PROFILE = {"TAAF_VLLM_MAX_NUM_SEQS": "16", "TAAF_VLLM_KV_CACHE_DTYPE": "auto",
                    "TAAF_VLLM_KV_CACHE_MEMORY_BYTES": "5368709120"}   # KV bytes pinned: v4's autotuner OOM had 42 MB spare
RUN_CONTRACT = (
    "bm.solver.max_runtime_s_per_game = 7920.0\n",
    "bm.solver.analyzer_timeout = 900.0\n",
    "bm.solver.concurrency = 28\n",
    "bm.solver.max_actions_per_game = None\n",
)


def levers_of(arm: str) -> tuple[str, ...]:
    return ("instrument", *ARMS[arm])


# ----------------------------------------------------------------------------------------- patches
# Each patch is (name, anchor, replacement). The anchor must occur in exactly one code cell, exactly
# once; anything else is a build failure rather than a silent no-op.

def banner_patch(arm: str) -> tuple[str, str, str]:
    banner = f"SHEET_ARM name={arm} levers={','.join(ARMS[arm]) or 'none'} upstream={UPSTREAM_REF}"
    return (
        "lever-banner",
        # no trailing newline: this is the last line of upstream's cell 3
        'print(f"taaf.kaggle: TRUE_SUBMISSION={TRUE_SUBMISSION}")',
        'print(f"taaf.kaggle: TRUE_SUBMISSION={TRUE_SUBMISSION}")\n'
        f"_SHEET_ARM_BANNER = {banner!r}\n"
        "print(_SHEET_ARM_BANNER, flush=True)",
    )


INSTRUMENTATION: list[tuple[str, str, str]] = [
    (
        # Upstream sets 16384 here, but serving_setup.py:2935 persists LOCAL_ANALYZER_CONTEXT_WINDOW=32768
        # into taaf_setup_env.json, and cell 9 copies that file over os.environ before
        # inference.agent.tool_agent reads the variable at import (tool_agent.py:138) in cell 10. Both
        # upstream runs we have (09-22 and 09-26) logged 32768 and ~26.7k KV tokens per running request.
        # The line is dead, and must stay dead: nvfp4_v5 really ran 16K and lost 43% of its levels
        # (confounded with three other changes, but its dead-up/novel-down signature is a memory failure).
        "context-pin",
        "# Honest serving-only test (09-06): 2x vLLM slots for the 28 concurrent games inside the SAME 5 GiB KV\n"
        "# budget (weights hold 81.8 GiB of the card) by halving the analyzer context window. Prompts/tools unchanged.\n"
        'os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "16384"\n',
        "# The analyzer context window is deliberately NOT set here. Upstream set 16384 on this line, but the\n"
        "# serving setup persists 32768 into taaf_setup_env.json and the next cell copies that over os.environ\n"
        "# before inference.agent.tool_agent reads it at import, so every upstream run played at 32K. Keep it:\n"
        "# an arm that really ran 16K (nvfp4_v5, confounded) lost 43% of its levels. Asserted in cell 10.\n",
    ),
    (
        "context-assert",
        "print('AGENTFIX LIVE:', _rep, flush=True)\n",
        "print('AGENTFIX LIVE:', _rep, flush=True)\n"
        "assert _ta._LOCAL_ANALYZER_CONTEXT_WINDOW == 32768, (\n"
        "    f'analyzer context window {_ta._LOCAL_ANALYZER_CONTEXT_WINDOW}: expected the 32K every upstream run played at')\n"
        "_CONTEXT_PIN = (f'CONTEXT_PIN window={_ta._LOCAL_ANALYZER_CONTEXT_WINDOW} '\n"
        "                f'safety_margin={_ta._REQUEST_SAFETY_MARGIN_TOKENS} '\n"
        "                f'prompt_budget={_ta._LOCAL_ANALYZER_CONTEXT_WINDOW - 512 - _ta._REQUEST_SAFETY_MARGIN_TOKENS}')\n"
        "print(_CONTEXT_PIN, flush=True)\n",
    ),
    (
        # Every game's runtime state is `artifacts/<game>_p<pass>_tool_runtime_state.json`, so upstream's
        # tag (the parent dir) read `artifacts` for all 25 games and no timing line could be attributed.
        # Log-only: the tag is printed on AGENTFIX_TIMING / EVENT lines and never reaches the model.
        "timing-game-tag",
        '        return parts[-2] if len(parts) >= 2 and "." in parts[-1] else (parts[-1] if parts else "?")\n',
        '        name = parts[-1] if parts else "?"\n'
        '        return name.split("_p", 1)[0] if "_p" in name else (parts[-2] if len(parts) >= 2 else name)\n',
    ),
    (
        # Our copy of upstream came back with a 0-byte kernel log, so every AGENTFIX_TIMING / EVENT line
        # was lost. Same patch as kaggle_submission_corvid_nvfp4/build_notebook.py ("tee-stdout"), plus a
        # re-print of what cells 3 and 10 printed before the tee existed.
        "tee-stdout",
        "# Play the benchmark; watchdog stop and teardown run even if it raises.\n",
        "# Mirror stdout/stderr into /kaggle/working so the run is readable afterwards (the kernel log of\n"
        "# the upstream copy came back empty, losing every AGENTFIX_TIMING / AGENTFIX_EVENT line).\n"
        "class _Tee:\n"
        "    def __init__(self, *streams):\n"
        "        self._streams = streams\n"
        "\n"
        "    def write(self, data):\n"
        "        count = 0\n"
        "        for stream in self._streams:\n"
        "            count = stream.write(data)\n"
        "        return count\n"
        "\n"
        "    def flush(self):\n"
        "        for stream in self._streams:\n"
        "            stream.flush()\n"
        "\n"
        "    def isatty(self):\n"
        "        return any(getattr(s, 'isatty', lambda: False)() for s in self._streams)\n"
        "\n"
        "\n"
        "_run_log = open(WORKING_DIR / 'stdout.log', 'w', buffering=1, encoding='utf-8')\n"
        "_stdout, _stderr = sys.stdout, sys.stderr\n"
        "sys.stdout, sys.stderr = _Tee(_stdout, _run_log), _Tee(_stderr, _run_log)\n"
        "print(_SHEET_ARM_BANNER, flush=True)\n"
        "print(_CONTEXT_PIN, flush=True)\n"
        "print('AGENTFIX LIVE:', _rep, flush=True)\n"
        "\n"
        "# Play the benchmark; watchdog stop and teardown run even if it raises.\n",
    ),
    (
        "tee-stdout-restore",
        "finally:\n"
        "    try:\n"
        "        vllm_watchdog.stop_background(timeout_seconds=15.0)\n",
        "finally:\n"
        "    sys.stdout, sys.stderr = _stdout, _stderr\n"
        "    _run_log.close()\n"
        "    try:\n"
        "        vllm_watchdog.stop_background(timeout_seconds=15.0)\n",
    ),
]


def lever_patches(arm: str) -> list[tuple[str, str, str]]:
    levers = levers_of(arm)
    env_lines = "".join(
        f"_os.environ.setdefault({k!r}, {v!r})   # kaggle_submission_sheet lever `{lever}`\n"
        for lever in levers for k, v in LEVER_SPECS[lever].get("env", {}).items())
    modules = [lv for lv in MODULE_ORDER if lv in levers]
    sources = "".join(
        f"\n# ===== begin {LEVER_SPECS[lv]['module']} (verbatim, kaggle_submission_sheet/{LEVER_SPECS[lv]['module']}) =====\n"
        + (HERE / LEVER_SPECS[lv]["module"]).read_text(encoding="utf-8").rstrip("\n") + "\n"
        f"# ===== end {LEVER_SPECS[lv]['module']} =====\n"
        for lv in modules)
    installs = "".join(
        f"_rep.update({LEVER_SPECS[lv]['install']}(_ta, _an, _solv, _rep) or {{}})\n"
        f"assert _rep.get({LEVER_SPECS[lv]['flag']!r}) is True, _rep\n"
        for lv in modules)
    out = [
        ("lever-env",
         "_os.environ.setdefault('AGENTFIX_ANIM_SUMMARY', '0')\n",
         "_os.environ.setdefault('AGENTFIX_ANIM_SUMMARY', '0')\n" + env_lines),
        ("lever-modules",
         "# ===== end agentfix_sheet.py =====\n",
         "# ===== end agentfix_sheet.py =====\n" + sources),
        ("lever-installs",
         "_rep.update(install_sheet(_ta, _an, _solv, _rep) or {}) if callable(globals().get('install_sheet')) else None\n",
         "_rep.update(install_sheet(_ta, _an, _solv, _rep) or {}) if callable(globals().get('install_sheet')) else None\n"
         + installs),
    ]
    for lever in levers:
        for key, value in LEVER_SPECS[lever].get("profile", {}).items():
            out.append((f"profile-{key}", f'    "{key}": "{UPSTREAM_PROFILE[key]}",\n', f'    "{key}": "{value}",\n'))
        # an upstream `setdefault(K, old)` cannot be flipped by appending another setdefault: replace it
        for key, (old, new) in LEVER_SPECS[lever].get("override", {}).items():
            out.append((f"override-{key}", f"_os.environ.setdefault({key!r}, {old!r})\n",
                        f"_os.environ.setdefault({key!r}, {new!r})   # kaggle_submission_sheet lever `{lever}` (upstream {old!r})\n"))
    return out


def patches_for(arm: str) -> list[tuple[str, str, str]]:
    return [banner_patch(arm), *INSTRUMENTATION, *lever_patches(arm)]


# ----------------------------------------------------------------------------------------- helpers

def cell_text(cell: dict) -> str:
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def set_cell(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True) if isinstance(cell["source"], list) else text


def module_string_constants(path: Path) -> dict[str, str]:
    """Module-level string constants, read without importing (serving_setup touches os.environ)."""
    out: dict[str, str] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if isinstance(value, str):
                out[node.targets[0].id] = value
    return out


def literal_assignment(cells: list[str], name: str):
    """`name = <literal>` out of notebook source, without executing it (cells use top-level await)."""
    for src in cells:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise SystemExit(f"could not find `{name} = <literal>` in the notebook")


def load_upstream() -> dict:
    if not UPSTREAM_NB.exists():
        raise SystemExit(f"missing {UPSTREAM_NB}; pull it: kaggle kernels pull {UPSTREAM_REF} -p {UPSTREAM_NB.parent} -m")
    raw = UPSTREAM_NB.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != UPSTREAM_NB_SHA256:
        raise SystemExit(f"upstream notebook changed: {actual} != {UPSTREAM_NB_SHA256}; re-read the diff before bumping the pin")
    return json.loads(raw.decode("utf-8"))


def apply_patches(nb: dict, patches: list[tuple[str, str, str]], *, verbose: bool = True) -> None:
    for name, anchor, replacement in patches:
        hits = [c for c in nb["cells"] if c.get("cell_type") == "code" and anchor in cell_text(c)]
        if len(hits) != 1 or cell_text(hits[0]).count(anchor) != 1:
            raise SystemExit(f"patch {name!r}: anchor must occur exactly once in exactly one code cell")
        set_cell(hits[0], cell_text(hits[0]).replace(anchor, replacement))
        if verbose:
            print(f"  patch {name}: applied")


def build(arm: str, *, verbose: bool = True) -> tuple[dict, dict]:
    """(notebook, kernel-metadata) for one arm. Pure: writes nothing."""
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
    nb = load_upstream()
    apply_patches(nb, patches_for(arm), verbose=verbose)
    for cell in nb["cells"]:                       # a built notebook carries no stale outputs
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    upstream_meta = json.loads(UPSTREAM_META.read_text(encoding="utf-8"))
    slug = f"sheetu12b-{arm}"
    meta = {
        "id": f"{OWNER}/{slug}",
        "title": slug,
        "code_file": NOTEBOOK_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": list(upstream_meta["dataset_sources"]),
        "kernel_sources": [],
        "competition_sources": list(upstream_meta["competition_sources"]),
        "model_sources": list(upstream_meta["model_sources"]),
        "docker_image": upstream_meta["docker_image"],
        "machine_shape": upstream_meta["machine_shape"],
    }
    check(nb, meta, arm)
    return nb, meta


def check(nb: dict, meta: dict, arm: str) -> None:
    levers = levers_of(arm)
    cells = [cell_text(c) for c in nb["cells"] if c.get("cell_type") == "code"]
    code = "\n".join(cells)
    live = "\n".join(ln for ln in code.splitlines() if not ln.lstrip().startswith("#"))

    # metadata <-> notebook
    declared = literal_assignment(cells, "DATASET_SOURCES")
    if declared != meta["dataset_sources"]:
        raise SystemExit(f"kernel-metadata dataset_sources {meta['dataset_sources']} != notebook {declared}")
    if meta["machine_shape"] != "NvidiaRtxPro6000":
        raise SystemExit("machine_shape must be NvidiaRtxPro6000")
    if meta["enable_internet"] is not False:
        raise SystemExit("enable_internet must be false: the scored rerun has no network")
    if meta["competition_sources"] != ["arc-prize-2026-arc-agi-3"]:
        raise SystemExit("competition_sources must be exactly the competition")
    if len(meta["model_sources"]) != 1 or "qwen3-8-flash-next-nvfp4" not in meta["model_sources"][0]:
        raise SystemExit(f"unexpected model_sources {meta['model_sources']}")

    # the run contract is upstream's, untouched
    for line in RUN_CONTRACT:
        if line not in code:
            raise SystemExit(f"run contract changed: expected {line.strip()!r}")

    # the serving profile: every key read by the serving layer; only a lever may change a value
    const = module_string_constants(SERVING_SETUP)
    known = {v for k, v in const.items() if k.endswith("_ENV")}
    profile = literal_assignment(cells, "PUBLIC25_VLLM_PROFILE_ENV")
    unknown = sorted(set(profile) - known)
    if unknown:
        raise SystemExit(f"profile sets env vars serving_setup.py never reads (server would use defaults): {unknown}")
    expected = dict(UPSTREAM_PROFILE)
    for lever in levers:
        expected.update(LEVER_SPECS[lever].get("profile", {}))
    for key, value in expected.items():
        if profile.get(key) != value:
            raise SystemExit(f"profile {key}={profile.get(key)!r}, arm {arm} expects {value!r}"
                             + ("  (fp8 KV kills this model at init)" if key == "TAAF_VLLM_KV_CACHE_DTYPE" else ""))

    # the 16K line stays dead; each lever's install is present iff the arm has the lever
    if re.search(r'os\.environ\["LOCAL_ANALYZER_CONTEXT_WINDOW"\]\s*=', live):
        raise SystemExit("LOCAL_ANALYZER_CONTEXT_WINDOW is being set again; see the context-pin note")
    for lever, spec in LEVER_SPECS.items():
        if "install" in spec:
            present = f"{spec['install']}(_ta, _an, _solv, _rep)" in live
            if present != (lever in levers):
                raise SystemExit(f"{spec['install']} present={present} but arm {arm} levers={levers}")
        for key, value in spec.get("env", {}).items():
            present = f"_os.environ.setdefault({key!r}, {value!r})" in live
            if present != (lever in levers):
                raise SystemExit(f"env {key} present={present} but arm {arm} levers={levers}")
        for key, (old, new) in spec.get("override", {}).items():
            want = new if lever in levers else old
            if f"_os.environ.setdefault({key!r}, {want!r})" not in live:
                raise SystemExit(f"override {key}: expected the default {want!r} for arm {arm}")
    if "stdout.log" not in live:
        raise SystemExit("tee-stdout missing")


def write(arm: str, nb: dict, meta: dict) -> Path:
    out_dir = HERE / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    # ensure_ascii=True: the Kaggle CLI reads the notebook with the machine's ANSI codepage, and
    # upstream's markdown carries curly quotes and em dashes (see the corvid_nvfp4 build).
    (out_dir / NOTEBOOK_NAME).write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=sorted(ARMS))
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    for arm in (sorted(ARMS) if args.all else [args.arm]):
        print(f"arm {arm} (levers: {', '.join(ARMS[arm]) or 'none'})")
        nb, meta = build(arm)
        out_dir = write(arm, nb, meta)
        print(f"  wrote {out_dir.relative_to(REPO_ROOT)}/{NOTEBOOK_NAME} + kernel-metadata.json  id={meta['id']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
