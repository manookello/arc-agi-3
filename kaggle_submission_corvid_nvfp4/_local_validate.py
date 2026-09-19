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
import re
import sys
import types
from pathlib import Path

# This validator imports modules out of the bundle to unpickle through the alias shim, and CPython
# writes a __pycache__ next to every one it touches. Those .pyc files then trip this same file's
# "no __pycache__ / .pyc shipped in the bundle" check on the NEXT run, and `bundle_source.py`
# refuses to stage on that failure -- so validating twice in a row used to fail the second time
# for a reason the first run created. Suppress bytecode before any bundle import happens.
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from rebrand_corvid import ACTIVE_ARMS, PATCHES as POLICY_PATCHES, rebrand_text  # noqa: E402
from build_nvfp4_bundle import PATCHES as NVFP4_PATCHES  # noqa: E402

sys.path.insert(0, str(HERE))
from build_notebook import LANES_OVERSUBSCRIBED, SERVING_CONCURRENCY  # noqa: E402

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


def module_int_constant(path: Path, name: str) -> int:
    """module_string_constants only keeps str values; ANALYZER_CONTEXT is an int."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError):
                    continue
                if isinstance(value, int):
                    return value
    raise SystemExit(f"{name} not found as an int constant in {path.name}")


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


def check_schedule(joined: str) -> list[tuple[str, bool, str]]:
    """Execute the notebook's own budget arithmetic against every queue shape.

    Same guard as kaggle_submission_corvid/_local_validate.py:60-139, and it matters more
    here: this arm has four steps that have never executed on Kaggle, so the FIRST run must
    be cheap, and a version is only submittable once its Save & Run completes. The block is
    extracted from the built notebook and run for real rather than grepped, because
    `motionchannel_inert_v18` proved that patch text being present is not the same as the
    code doing anything.
    """
    import datetime as _dt
    import os as _os
    import time as _time
    import types as _types

    # Runs to the end of the wave-fitting print, not to the first column-0 `)` -- that one
    # closes the soft_end timedelta and would cut the fitting block out of the test entirely,
    # which is how the 110-game overrun stayed invisible in the first place.
    block = re.search(r"^SOFT_END_MARGIN_S = .*?^    flush=True,\n\)\n", joined, re.M | re.S)
    if block is None:
        return [("wall-clock guard block is extractable", False, "pattern did not match")]
    source = block.group(0)

    # Corvid models setup at 450 s (vLLM ready at t=378 s). This arm cannot: serving_setup.py's
    # SETUP_TOTAL_TIMEOUT is 1800 s because it extracts 7.9 GB of container layers, patches vLLM
    # and loads a 135 GB NVFP4 checkpoint. Validating 450 s arithmetic here would validate a run
    # that never happens.
    SETUP_S = 1800.0

    def run(true_submission: bool, games: int, cap_env: str | None, setup_s: float = SETUP_S):
        solver = _types.SimpleNamespace(concurrency=28, max_runtime_s_per_game=7920.0)
        bm = _types.SimpleNamespace(solver=solver, games=[None] * games)
        target = _types.SimpleNamespace(max_runtime_s=32400.0)
        # A fake os whose environ carries the cap, so the real environment cannot change
        # the verdict and CI does not depend on shell state.
        fake_os = _types.SimpleNamespace(
            environ=dict(_os.environ, **({"CORVID_INTERACTIVE_BUDGET_S": cap_env} if cap_env else {}))
        )
        if not cap_env:
            fake_os.environ.pop("CORVID_INTERACTIVE_BUDGET_S", None)
        env = {
            "bm": bm, "target": target,
            "NOTEBOOK_START_EPOCH": _time.time() - setup_s,
            "time": _time, "os": fake_os, "TRUE_SUBMISSION": true_submission,
            "datetime": _dt.datetime, "timedelta": _dt.timedelta,
            "print": lambda *a, **k: None,
        }
        exec(source, env)  # noqa: S102 -- executing our own generated cell is the point
        return env, solver

    # Read the shipped cap out of the built notebook rather than restating it, so the assertions
    # cannot drift from the value that actually ships.
    cap_match = re.search(
        r'INTERACTIVE_BUDGET_S = float\(os\.environ\.get\(\s*'
        r'"CORVID_INTERACTIVE_BUDGET_S",\s*([0-9.]+)\)\)',
        source,
    )
    shipped_cap = float(cap_match.group(1)) if cap_match else -1.0

    results = [(
        "the shipped cap is either off or large enough to leave play time",
        shipped_cap == 0.0 or shipped_cap >= 2700.0,
        f"INTERACTIVE_BUDGET_DEFAULT={shipped_cap:.0f}",
    )]

    # (label, true_submission, games, cap, expect per-game clamped, expect final budget)
    for label, sub, games, cap, clamped, expect_budget in [
        # The shipped setting. 7920 s/game x 1 wave + ~611 s setup = ~2h22m, which puts this
        # run in the same regime as corvid_rebrand_control and the two NVFP4 draws.
        # Back to clamped=False on both 25-game rows: at 28 lanes 25 games is a single wave, so
        # 7920 s/game fits and the guard has nothing to fit. (These were briefly True while
        # SERVING_CONCURRENCY was 6 and 25 games meant 5 waves.)
        ("uncapped interactive run keeps the full budget", False, 25, "0", False, 32400.0),
        ("a 3600s cap engages on an interactive run", False, 25, "3600", True, 3600.0),
        ("scored 25-game rerun ignores the cap", True, 25, "3600", False, 32400.0),
        # Budget ignores the cap (32400) but per-game IS fitted to the 4-wave queue. Two
        # different mechanisms: the cap is interactive-only, the fitting applies always.
        ("scored 110-game rerun ignores the cap but fits its queue", True, 110, "3600", True, 32400.0),
    ]:
        try:
            env, solver = run(sub, games, cap)
        except Exception as exc:  # noqa: BLE001
            results.append((label, False, f"{type(exc).__name__}: {exc}"))
            continue
        was_clamped = solver.max_runtime_s_per_game < 7920.0
        ok = was_clamped == clamped and abs(env["budget"] - expect_budget) < 1.0
        results.append((label, ok,
                        f"budget {env['budget']:.0f}s, per-game "
                        f"{solver.max_runtime_s_per_game:.0f}s, clamped={was_clamped}"))

    # Every shape must finish its LAST wave inside the soft end. The 110-game case is the
    # regression test for the bug this patch fixes: upstream pinned 7920 s per game, which only
    # ever ran as a single 25-game wave. 1800 + 4 x 7920 = 33480 s against a 31800 s soft end
    # cuts the fourth wave ~1700 s short, and nothing offline would have caught it.
    for label, sub, games, cap in [
        ("capped interactive run finishes inside its soft end", False, 25, "3600"),
        ("scored 25-game rerun finishes inside its soft end", True, 25, "0"),
        ("scored 110-game rerun finishes inside its soft end", True, 110, "0"),
    ]:
        try:
            env, solver = run(sub, games, cap)
            # Lanes AFTER the notebook's clamp, not the pickle's 28. Hardcoding 28 here made
            # the wave count a fiction the moment concurrency moved.
            waves = -(-games // max(1, int(solver.concurrency)))
            finish = SETUP_S + waves * solver.max_runtime_s_per_game
            deadline = env["budget"] - min(600.0, env["budget"] / 2)
            results.append((label, finish <= deadline + 1.0,
                            f"{waves} wave(s) x {solver.max_runtime_s_per_game:.0f}s ends "
                            f"{finish:.0f}s vs soft end {deadline:.0f}s"))
        except Exception as exc:  # noqa: BLE001
            results.append((label, False, repr(exc)))

    # The strongest form of the load-bearing claim: even with an absurd cap forced into the
    # environment, a scored rerun keeps the full budget. This proves the guard is
    # TRUE_SUBMISSION and not merely a small shipped default.
    try:
        env, _ = run(True, 110, "60")
        results.append(("a forced 60s cap still cannot touch a scored rerun",
                        env["budget"] == 32400.0, f"budget {env['budget']:.0f}s"))
    except Exception as exc:  # noqa: BLE001
        results.append(("a forced 60s cap still cannot touch a scored rerun", False, repr(exc)))

    # A future edit must never be able to RAISE the per-game budget in a scored rerun -- that
    # would be a config change wearing a safety guard's clothes.
    results.append((
        "the per-game budget is only ever clamped downward",
        "if 0 < fitted < previous or previous <= 0:" in source,
        "",
    ))

    # The run must be full-length, so it sits in the same regime as corvid_rebrand_control and
    # the two NVFP4 draws. Bracketed by the two setup times that actually bound it: 611 s
    # measured on v1, and serving_setup.py's own 1800 s ceiling. A future cap change cannot
    # silently turn the measurement run back into a 41-minute probe without failing here.
    try:
        env, solver = run(False, 25, None)
        per_game = solver.max_runtime_s_per_game
        waves = -(-25 // max(1, int(solver.concurrency)))
        fast = 611.0 + waves * per_game
        slow = 1800.0 + waves * per_game
        deadline = env["budget"] - min(600.0, env["budget"] / 2)

        def hm(seconds):
            h, m = divmod(int(seconds) // 60, 60)
            return f"{h}h{m:02d}m"

        # The property that matters is COMPLETION: a Save & Run that is killed part-way leaves
        # no finished version, and only a finished version is submittable. The old form of this
        # check asserted per_game == 7920 and a single wave, which silently encoded upstream's
        # 28 lanes; it could not survive a concurrency change even though the run still fits.
        results.append((
            "the shipped default completes inside the notebook budget",
            slow <= deadline + 1.0 and per_game >= 1800.0,
            f"{waves} wave(s) x {per_game:.0f}s/game = {hm(fast)} at measured 611s setup, "
            f"{hm(slow)} at the 1800s ceiling, soft end {hm(deadline)}",
        ))
    except Exception as exc:  # noqa: BLE001
        results.append(("the shipped default completes inside the notebook budget",
                        False, repr(exc)))
    return results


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
    # Replay the generator's OWN patch table rather than restating it here. Restating it is what
    # let `vision-8x` drift: this file hardcoded the 4->8 replacement, so the check stayed green
    # after the arm left ACTIVE_ARMS and a third of it kept shipping undeclared.
    drift = []
    for rel in SERVING_REBRANDED:
        expected = rebrand_text((STOCK / rel).read_bytes().decode("utf-8"))
        for _name, anchor, replacement in NVFP4_PATCHES:
            if anchor in expected:
                expected = expected.replace(anchor, replacement)
        if expected.encode("utf-8") != (BUNDLE / rel).read_bytes():
            drift.append(rel)
    check("serving layer is exactly rebrand(stock) + the named patches", not drift, str(drift))

    # Every ACTIVE_ARMS policy patch must actually be PRESENT in the shipped bundle. Without
    # this the arm can be silently absent: the policy tree is copied verbatim from
    # notebooks/corvid-source/, so if rebrand_corvid.py was edited but never re-run, both trees
    # agree and the byte-equality check below passes on a bundle carrying none of the arm.
    # That happened on the first build of `context-truth`.
    missing = []
    for _name, relpath, _anchor, replacement in POLICY_PATCHES:
        target = BUNDLE / relpath
        if not target.exists() or replacement not in target.read_text(encoding="utf-8"):
            missing.append(_name)
    check(f"all {len(POLICY_PATCHES)} ACTIVE_ARMS policy patches present in the bundle",
          not missing, f"missing: {missing}" if missing else f"arms {sorted(ACTIVE_ARMS)}")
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
          const["SOURCE_DATASET"] == "nancyadhiambo/corvid-nvfp4-source")

    print("\nserving coupling (silent-failure guards)")
    setup_text = setup.read_text(encoding="utf-8")
    known = {v for k, v in const.items() if k.endswith("_ENV")}
    profile = dict_literal(joined, "PUBLIC25_VLLM_PROFILE_ENV") or {}
    unknown = sorted(set(profile) - known)
    check("every tuning var in the profile is read by serving_setup.py",
          not unknown, str(unknown))
    # Prefix caching went on in v6 on the theory that a smoke-test profile under-served a 25-game
    # replay, and the run falsified it: 0.0% -> 10.3% hit rate, throughput flat 246.6 -> 248.2
    # tok/s, running/waiting unmoved at 3.1 / 21.5. 81.8 GiB of weights leave 105,202 tokens of KV
    # and 22 requests already queue for it, so there is no room to cache into. It is back OFF,
    # which is also what the fork description this bundle ships under says. The KV budget stays
    # pinned because there is no GPU memory to give it either way.
    check("profile serves the measured NVFP4 shape (mtp3 / prefix cache off / KV budget pinned)",
          profile.get("CORVID_VLLM_MTP_TOKENS") == "3"
          and profile.get("CORVID_VLLM_ENABLE_PREFIX_CACHING") == "0"
          and profile.get("CORVID_VLLM_KV_CACHE_MEMORY_BYTES") == "5368709120",
          f"{len(profile)} vars")
    # Lanes must not exceed what the KV cache can actually hold, or the harness re-creates v4's
    # queue. The constant is measured, not guessed: with kv_cache_memory_bytes=5368709120 the
    # v4 server logged `GPU KV cache size: 105,202 tokens`, and vLLM derives servable
    # concurrency as that divided by max_model_len (it printed 3.21x at 32,768). This is the
    # guard v4 did not have -- nothing anywhere related lane count to context length, so a
    # smoke-test profile and a 28-lane solver could disagree by 8x in silence.
    kv_tokens = 105_202
    ctx = module_int_constant(setup, "ANALYZER_CONTEXT")
    servable = kv_tokens / ctx if ctx else 0
    over = SERVING_CONCURRENCY > servable
    # Over-subscription is allowed but never SILENT. v5 proved the queue is not the thing to
    # optimise -- removing it cost 43% of the levels because it was paid for with context -- so
    # 28 lanes on 3.2 servable is now a deliberate choice, and it has to be declared.
    check(f"lane count vs KV cache ({kv_tokens:,} tok / {ctx:,} ctx = {servable:.1f} servable)",
          SERVING_CONCURRENCY > 0 and (not over or LANES_OVERSUBSCRIBED),
          f"concurrency={SERVING_CONCURRENCY}"
          + (f", oversubscribed {SERVING_CONCURRENCY/servable:.1f}x (declared)" if over else ""))

    for name in ("CORVID_KAGGLE_BUNDLE_DIR", "CORVID_KAGGLE_WORKING_DIR",
                 "CORVID_KAGGLE_SETUP_ENV", "CORVID_KAGGLE_INPUT_PATHS"):
        check(f"notebook exports {name}", name in joined)
    # Assert the upscale AGREES WITH ACTIVE_ARMS, not that it is 8. Pinning the value meant the
    # guard went on passing after `vision-8x` left ACTIVE_ARMS, which is how a third of that arm
    # kept shipping undeclared.
    want_upscale = "8" if "vision-8x" in ACTIVE_ARMS else "4"
    check(f"MULTIMODAL_UPSCALE agrees with ACTIVE_ARMS (vision-8x {'on' if want_upscale == '8' else 'off'})",
          f'"MULTIMODAL_UPSCALE": "{want_upscale}"' in setup_text, f"expected {want_upscale}x")
    check("PLE CPU offload still enabled", '"VLLM_PLE_CPU_OFFLOAD": "1"' in setup_text)
    check("analyzer output cap left at the server default",
          '"LOCAL_ANALYZER_MAX_OUTPUT": "0"' in setup_text)

    print("\nharness ported from the `luck` notebook")
    # Hardcoding minimal_diagnostics=True is why version 1 published no
    # intermediate_states.pkl and could never be scored by tools/dead_action_rate.py.
    check("diagnostics follow the run mode, not a hardcoded True",
          "minimal_diagnostics=TRUE_SUBMISSION" in joined
          and "minimal_diagnostics=True" not in joined)
    check("CORVID_MINIMAL_DIAGNOSTICS is conditional too",
          'os.environ["CORVID_MINIMAL_DIAGNOSTICS"] = "1" if TRUE_SUBMISSION else "0"' in joined)
    # Version 1's kernel log came back 0 KB and the probe had to be reconstructed from
    # benchmark.json. stdout.log is written into /kaggle/working, which survives.
    check("stdout is teed to a file that survives the run",
          "_Tee(" in joined and "stdout.log" in joined)
    check("the tee is installed before bm.run and restored in finally",
          0 < joined.index("sys.stdout, sys.stderr = _Tee(") < joined.index("await bm.run(")
          < joined.index("sys.stdout, sys.stderr = _stdout, _stderr"))
    check("the log handle is closed on the teardown path",
          "_run_log.close()" in joined)
    # The roll-up that answers "how many of the 25 are we getting". The per-game table itself
    # comes free from corvid.diagnostics.run_summary_text, which prints unconditionally.
    check("a PUBLIC25_DIAGNOSTICS roll-up is emitted",
          "PUBLIC25_DIAGNOSTICS" in joined
          and "games fully won" in joined and "games that scored anything" in joined)
    check("the roll-up is persisted to a file, not just stdout",
          "public25_diagnostics.txt" in joined)
    check("render_evaluation is imported where it is used",
          "render_evaluation" in joined
          and joined.index("render_evaluation,") < joined.index("print(render_evaluation("))
    # Cell 17 claimed minimal diagnostics were on and skipped the render. Since f21e847 an
    # interactive run does write diagnostics.html, so that cell was throwing it away.
    check("the stale 'skip post-run HTML rendering' cell is gone",
          "skip post-run HTML rendering" not in joined)
    check("diagnostics.html is rendered when present",
          'diagnostics_html = WORKING_DIR / "diagnostics.html"' in joined
          and "iframe srcdoc" in joined)

    print("\nwall-clock budget (the cap must never reach a scored rerun)")
    for label, ok_, detail in check_schedule(joined):
        check(label, ok_, detail)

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
