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

# Seconds an interactive Save & Run may spend, or 0 for "no cap, use the deploy target's
# own budget". Same knob and same default as kaggle_submission_corvid/build_notebook.py:51.
#
# It matters more here than there. Four steps in this arm have never executed on Kaggle --
# container-layer extraction, the PLE patch, the NVFP4 load, and MTP -- and `serving_setup.py`
# has a 1800 s ceiling of its own. A run killed part-way leaves NO completed version, and a
# version is only submittable once its Save & Run completes. So the first attempt should buy
# execution evidence cheaply rather than gamble a full-length run on four unknowns.
#
# Capping is interactive-only. A scored rerun keeps `target.max_runtime_s` untouched and is
# what actually gets graded, so this cannot move the score -- asserted in _local_validate.py.
#
# THIS CONSTANT IS THE KNOB, not the env var. Kaggle gives you no way to inject an env var
# into a Save & Run; `CORVID_INTERACTIVE_BUDGET_S` exists only so _local_validate.py can read
# the shipped value back out and so a local run can override it. Changing the cap means
# editing this line and rebuilding.
#
# 0 = no cap: the run uses the deploy target's own 7920 s per game. With setup measured at
# 611 s on v1 and 25 games in a single 28-slot wave, that is a ~2h22m interactive run.
#
# Back to 0 now that lanes are 28 again: 25 games is a single wave, so an uncapped run is
# 7920 s/game and lands at ~2h22m, the same shape as v4 and as corvid_rebrand_control. The 4 h
# cap only existed because 6 lanes made 5 waves, which would have run 8h49m against an 8h50m
# soft end. Comparability to v4 matters more than anything the cap was buying.
INTERACTIVE_BUDGET_DEFAULT = 0

# Below setup + margin the run caps before a single action and the probe is worthless.
_MIN_USEFUL_INTERACTIVE_BUDGET_S = 2700

# Games in flight at once. Upstream's 28 is the frozen Duck solver's lane count, and on the FP8
# stack it is fine. On THIS stack it is not, and v4 measured why:
#
#   Model loading took 81.8 GiB memory          (of a 94.43 GiB card)
#   reserved 5.0 GiB memory for KV Cache as specified by kv_cache_memory_bytes
#   GPU KV cache size: 105,202 tokens,
#     Maximum concurrency for 32,768 tokens per request: 3.21x
#
# So the server could serve 3 requests and the harness queued 25. For essentially the whole
# 2h12m run the log reads `Running: 3 reqs, Waiting: 22 reqs`, with `Prefix cache hit rate:
# 0.0%`. `max_num_seqs: 8` never bound anything -- the KV cache did.
#
# That is not merely slow, it destroys turns. A turn is time-boxed at LOCAL_ANALYZER_YIELD_
# SECONDS=60; a request sitting behind 22 others blows that budget before the model answers,
# so the agent yields having made one call instead of running its tool loop. v4's symptoms
# follow directly: actions per game spanned 35..428 and tokens per action spanned 174..2248.
#
# v5 clamped this to 6 to stop the queueing, and it worked -- and cost 43% of the levels,
# because at 16 K context the agent kept only 3 assistant turns of history instead of 8.
# Memory beats service rate on this workload, so the lanes go back to upstream's 28 and the
# queue is accepted DELIBERATELY. That is not a silent mismatch: LANES_OVERSUBSCRIBED below
# makes it an explicit, asserted choice, and v4 -- 28 lanes, 32 K, fully queued -- is the
# configuration whose lineage drew our best leaderboard score (2.70).
SERVING_CONCURRENCY = 28

# Set when SERVING_CONCURRENCY deliberately exceeds what the KV cache can serve concurrently.
# _local_validate.py refuses an over-subscribed lane count unless this is True, so the
# 8x mismatch that produced `Running: 3 / Waiting: 22` can never happen by accident again.
LANES_OVERSUBSCRIBED = True

SOURCE_NB = HERE / "_upstream" / "duck-qwen3-8-flash-next-nvfp4-mtp.ipynb"
# Pinned so an accidental re-pull of a newer kernel version cannot silently change the baseline.
# Kernel version 14, run 2026-09-01, the offline public-25 draw this arm is derived from.
SOURCE_NB_SHA256 = "72d6f35147b5d1c422a2959cc378727df6b688c4f478c2aa9ad3580b4a247122"

OUT = HERE / "corvid-nvfp4-arc3-solver.ipynb"
METADATA = HERE / "kernel-metadata.json"
BUNDLE = REPO_ROOT / "notebooks" / "corvid-nvfp4-source"

THEIR_BUNDLE = "keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1"
# Must equal tools/build_nvfp4_bundle.py's OUR_DATASET -- it is patched into serving_setup.py as
# SOURCE_DATASET and asserted by _local_validate.py, so the two cannot drift. Teammate-owned; see
# the note on that constant for why it is not under amosokello451.
OUR_BUNDLE = "nancyadhiambo/corvid-nvfp4-source"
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
    (
        # From `analyticaobscura/i-guess-it-s-just-luck-thanks-foysal`, which passes
        # `minimal_diagnostics=run_as_submission` rather than hardcoding True. That one word is
        # why that run publishes `intermediate_states.pkl` and ours does not -- and without
        # that file `tools/dead_action_rate.py`, the only offline metric that has ever ranked
        # configs correctly (r = -0.797), can never be run against this arm at all. A scored
        # rerun still gets minimal diagnostics, so this costs nothing where it matters.
        "diagnostics-follow-submission",
        'os.environ["CORVID_MINIMAL_DIAGNOSTICS"] = "1"\n',
        '# Diagnostics follow the run mode, they are not hardcoded. An interactive run keeps\n'
        '# full diagnostics so it writes intermediate_states.pkl and can be scored by\n'
        '# tools/dead_action_rate.py; a scored rerun keeps them minimal, as upstream had it.\n'
        'os.environ["CORVID_MINIMAL_DIAGNOSTICS"] = "1" if TRUE_SUBMISSION else "0"\n',
    ),
    (
        "diagnostics-follow-submission-run",
        "    await bm.run(soft_end_time=soft_end, runtime_environment=target, minimal_diagnostics=True)\n",
        "    await bm.run(\n"
        "        soft_end_time=soft_end,\n"
        "        runtime_environment=target,\n"
        "        minimal_diagnostics=TRUE_SUBMISSION,\n"
        "    )\n",
    ),
    (
        # Also from the `luck` notebook: it tees stdout/stderr to a file that survives the run.
        # Ours did not, and version 1's kernel log came back 0 KB -- the whole probe had to be
        # reconstructed from benchmark.json after the fact. A run you cannot read is a run you
        # cannot debug, and this arm has four steps whose failure modes we have never seen.
        "tee-stdout",
        "# Play the benchmark; watchdog stop and teardown run even if it raises.\n",
        "# Mirror stdout/stderr into /kaggle/working so the run is readable afterwards. Kaggle's\n"
        "# own kernel log came back empty for version 1 of this notebook; this file does not.\n"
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
    (
        # The roll-up that the per-game table does not give you: how many of the 25 we are
        # actually getting. `run_summary_text` (corvid/diagnostics.py:2267) already prints the
        # per-game score/levels/actions/tokens table unconditionally, and its header already
        # carries `runs (won: N)` -- so the only genuinely missing numbers are how many games
        # scored anything at all, and the levels total. `render_evaluation` already exists in
        # inference.tools.eval and this cell already imports from that module, so the per-game
        # breakdown with levels and per-trial state costs one line rather than a new printer.
        "public25-diagnostics",
        "        from inference.tools.eval import evaluate_runs, save_score_file\n",
        "        from inference.tools.eval import (\n"
        "            evaluate_runs,\n"
        "            render_evaluation,\n"
        "            save_score_file,\n"
        "        )\n",
    ),
    (
        "public25-diagnostics-print",
        "        print(\n"
        "            f'PUBLIC25_AUDIT runs=25 actions={total_actions} score_path={score_path}',\n"
        "            flush=True,\n"
        "        )\n",
        "        print(render_evaluation(score_summary), flush=True)\n"
        "\n"
        "        won = [r for r in public_runs if r.state == 'won']\n"
        "        scored = [r for r in public_runs if float(r.final_score or 0.0) > 0.0]\n"
        "        zero = [r for r in public_runs if float(r.final_score or 0.0) <= 0.0]\n"
        "        levels = sum(int(getattr(r, 'levels_completed', 0) or 0) for r in public_runs)\n"
        "        total_levels = sum(int(getattr(r, 'number_of_levels', 0) or 0) for r in public_runs)\n"
        "        diagnostics_lines = [\n"
        "            'PUBLIC25_DIAGNOSTICS',\n"
        "            f'  games fully won (all levels) : {len(won)}/{len(public_runs)}',\n"
        "            f'  games that scored anything   : {len(scored)}/{len(public_runs)}',\n"
        "            f'  levels cleared               : {levels}/{total_levels}',\n"
        "            f'  actions                      : {total_actions}',\n"
        "            '  level-ups per 100 actions    : '\n"
        "            + (f'{100.0 * levels / total_actions:.2f}' if total_actions else 'n/a'),\n"
        "            '  scored: ' + ', '.join(sorted(r.game_id for r in scored)),\n"
        "            '  zero  : ' + ', '.join(sorted(r.game_id for r in zero)),\n"
        "        ]\n"
        "        diagnostics_text = '\\n'.join(diagnostics_lines)\n"
        "        print(diagnostics_text, flush=True)\n"
        "        (WORKING_DIR / 'public25_diagnostics.txt').write_text(\n"
        "            diagnostics_text + '\\n', encoding='utf-8'\n"
        "        )\n"
        "        print(\n"
        "            f'PUBLIC25_AUDIT runs=25 actions={total_actions} score_path={score_path}',\n"
        "            flush=True,\n"
        "        )\n",
    ),
    (
        # Cell 17 is now stale. It says minimal diagnostics are enabled and skips the render,
        # but `minimal_diagnostics` follows TRUE_SUBMISSION since f21e847, so an interactive run
        # DOES write diagnostics.html (benchmark.py:230-235) and this cell throws it away. The
        # markdown above it has always promised the render. Copied verbatim from the corvid
        # arm's last cell, which inherited a working version from stock Duck.
        "render-diagnostics",
        "# Minimal diagnostics are enabled; skip post-run HTML rendering.",
        "from html import escape\n"
        "\n"
        "from IPython.display import HTML, display\n"
        "\n"
        "diagnostics_html = WORKING_DIR / \"diagnostics.html\"\n"
        "if diagnostics_html.is_file():\n"
        "    # Isolate the full document in an iframe so its styles don't leak into the notebook.\n"
        "    display(\n"
        "        HTML(\n"
        "            f'<iframe srcdoc=\"{escape(diagnostics_html.read_text(), quote=True)}\" '\n"
        "            'width=\"100%\" height=\"900\" style=\"border:0\"></iframe>'\n"
        "        )\n"
        "    )\n"
        "else:\n"
        "    print(\"No diagnostics.html -- minimal diagnostics (real submission) suppresses it.\")",
    ),
    # REMOVED 2026-09-19: `prefix-cache-on` (CORVID_VLLM_ENABLE_PREFIX_CACHING 0 -> 1).
    #
    # The argument for it was good and it is worth keeping on the record: a game's prompt prefix
    # is stable from turn to turn, prefill is the dominant token cost, and keithtyser tuned his
    # profile on a smoke test where nothing repeats while we replay 25 games for 2h12m, where
    # almost everything does. It predicted the cache would approach the FP8 stack's ~37%.
    #
    # It was then tested in nvfp4_v6 and the prediction failed. The cache did engage -- 0.0% ->
    # 10.3% -- and bought nothing: generation throughput flat at 246.6 -> 248.2 tok/s, running and
    # waiting requests unmoved at 3.1 / 21.5. The reason is arithmetic, not tuning: 81.8 GiB of
    # resident weights leave 105,202 tokens of KV cache, the cache competes for that same budget,
    # and 22 requests are already queued. "On this stack prefix caching is not a lever; there is
    # no room to cache into." (data/run_archive/README.md, nvfp4_v6.)
    #
    # So the patch goes, and the profile keeps his "0". That also makes the bundle match the fork
    # description it ships under, which lists prefix caching as disabled.
    #
    # CORVID_VLLM_KV_CACHE_MEMORY_BYTES stays pinned for the same arithmetic: v4 logged
    # `OOM ... free: 42336256` during MoE autotuning -- 42 MB spare on a 102 GB card. There is no
    # headroom to buy.
    (
        # Upstream derives soft_end straight from the deploy target, so an interactive run
        # always costs the full ~2.2 h. Corvid solved this at build_notebook.py:253-284; this
        # is the same arithmetic, wave-fitted the same way and clamped downward only.
        "interactive-budget",
        "# Outside a real submission, stop ~10 min before the wall-clock budget for a graceful exit.\n"
        'budget = float(getattr(target, "max_runtime_s", 0.0) or 0.0)\n'
        "if budget <= 600.0:\n"
        "    raise RuntimeError(f'Notebook budget is too small for the teardown reserve: {budget}.')\n"
        "soft_end = datetime.fromtimestamp(NOTEBOOK_START_EPOCH) + timedelta(\n"
        "    seconds=budget - 600.0\n"
        ")\n",
        "# Outside a real submission, stop ~10 min before the wall-clock budget for a graceful exit.\n"
        "SOFT_END_MARGIN_S = 600.0\n"
        'budget = float(getattr(target, "max_runtime_s", 0.0) or 0.0)\n'
        "if budget <= SOFT_END_MARGIN_S:\n"
        "    raise RuntimeError(f'Notebook budget is too small for the teardown reserve: {budget}.')\n"
        "\n"
        "# Cap an interactive Save & Run so it completes and the version becomes submittable.\n"
        "# `not TRUE_SUBMISSION` is load-bearing: a scored rerun keeps the target's own budget\n"
        "# and is what gets graded, so this can never move the score.\n"
        f'INTERACTIVE_BUDGET_S = float(os.environ.get("CORVID_INTERACTIVE_BUDGET_S", '
        f"{INTERACTIVE_BUDGET_DEFAULT}))\n"
        "if not TRUE_SUBMISSION and INTERACTIVE_BUDGET_S > 0:\n"
        "    budget = min(budget, INTERACTIVE_BUDGET_S) if budget > 0 else INTERACTIVE_BUDGET_S\n"
        "    print(f'corvid-nvfp4: interactive run capped to {budget:.0f}s '\n"
        "          f'(scored rerun is unaffected)', flush=True)\n"
        "margin = min(SOFT_END_MARGIN_S, budget / 2)\n"
        "soft_end = datetime.fromtimestamp(NOTEBOOK_START_EPOCH) + timedelta(\n"
        "    seconds=budget - margin\n"
        ")\n"
        "\n"
        "# Fit the per-game budget to the queue, in BOTH modes. Upstream pinned 7920 s, which was\n"
        "# only ever exercised on a 25-game offline draw -- one wave. A scored rerun plays 110\n"
        "# games in 4 waves of 28, so 1800 s of setup plus 4 x 7920 s needs 33480 s against a\n"
        "# 31800 s soft end and the last wave is cut ~1700 s short. Clamped DOWNWARD only, so\n"
        "# this can never make the config more aggressive than what was validated.\n"
        "# Match the lane count to what the KV cache can actually serve. At 16K context the\n"
        "# 105,202-token cache holds 6.4 concurrent requests; upstream's 28 lanes queued 22 of\n"
        "# them behind 3 and blew the 60s turn box waiting. Clamped DOWNWARD only.\n"
        f"bm.solver.concurrency = min(int(bm.solver.concurrency), {SERVING_CONCURRENCY})\n"
        "slots = max(1, int(bm.solver.concurrency))\n"
        "waves = -(-len(bm.games) // slots)\n"
        "remaining = budget - (time.time() - NOTEBOOK_START_EPOCH) - margin\n"
        "previous = float(bm.solver.max_runtime_s_per_game or 0.0)\n"
        "fitted = remaining / waves\n"
        "if 0 < fitted < previous or previous <= 0:\n"
        "    bm.solver.max_runtime_s_per_game = fitted\n"
        "print(\n"
        "    f'corvid-nvfp4: {len(bm.games)} games / {slots} slots = {waves} wave(s); '\n"
        "    f'per-game budget {previous:.0f}s -> {bm.solver.max_runtime_s_per_game:.0f}s; '\n"
        "    f'soft end {soft_end:%H:%M:%S} (margin {margin:.0f}s)',\n"
        "    flush=True,\n"
        ")\n",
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
    if 0 < INTERACTIVE_BUDGET_DEFAULT < _MIN_USEFUL_INTERACTIVE_BUDGET_S:
        raise SystemExit(
            f"INTERACTIVE_BUDGET_DEFAULT={INTERACTIVE_BUDGET_DEFAULT} is below the 1800 s "
            "setup ceiling plus a 600 s margin; the Save & Run would cap before a single "
            "action is played and the probe would prove nothing"
        )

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

    # ensure_ascii=True is not cosmetic. The Kaggle CLI reads the notebook with the machine's
    # ANSI codepage, so a non-ASCII byte (an em dash in our own header, for instance) aborts the
    # push with `'charmap' codec can't decode byte 0x9d`. Escaping to \uXXXX keeps the file pure
    # ASCII, renders identically on Kaggle, and makes the push independent of the local locale.
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(REPO_ROOT)} ({len(nb['cells'])} cells)")
    print(f"bundle: {OUR_BUNDLE}   runtime: {RUNTIME_DATASET}")
    print(f"active arms: {sorted(ACTIVE_ARMS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
