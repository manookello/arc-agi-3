"""Build `corvid-arc3-solver.ipynb` from the upstream 2.18 notebook.

Chain of custody, deliberately in this order so each step is separately reviewable:

    _upstream/duck-qwen3-8-27b-fp8.ipynb   (keithtyser's notebook, exactly as pulled)
      -> rebrand_text()                     (same rules as the source tree; one implementation)
      -> our dataset slug
      -> PATCHES                            (the behavioural changes, one named patch each)
      -> corvid-arc3-solver.ipynb

The notebook carries its OWN `DATASET_SOURCES` list, independent of kernel-metadata.json. When those
two disagreed once before, Kaggle mounted one dataset while the notebook declared another and the run
died in setup, so both are rewritten here and then asserted to agree.

Run: python kaggle_submission_corvid/build_notebook.py
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from rebrand_corvid import ACTIVE_ARMS, rebrand_text  # noqa: E402  (needs the path insert above)

# `no-thinking` is an env var rather than a source patch, so it used to sit here hardcoded and
# outside the arm system entirely -- which meant enabling any source-patch arm silently ran two
# levers at once. That is exactly what made l5l6_run unattributable. Read it from ACTIVE_ARMS like
# every other lever, so the experiment is defined in one place.
_ENABLE_THINKING = "false" if "no-thinking" in ACTIVE_ARMS else "true"

# Arm `reasoning-effort`. Qwen3.8-27B defaults to `xhigh` and our stack has never set this, so
# every run so far inherited it. Empty string means "send nothing", which keeps the request
# byte-identical to previous runs -- so the arm is off at the env level as well as the patch level.
_REASONING_EFFORT = "low" if "reasoning-effort" in ACTIVE_ARMS else ""

# Seconds an interactive Save & Run may spend, or 0 for "no cap, use the deploy target's own
# budget". A cap exists because an interactive run spends the weekly GPU quota and a run killed
# part-way leaves no completed version to submit -- but a capped run is ALSO not comparable to
# `corvid_rebrand_control`, because per-game budget drives actions per game and actions per game
# drives everything else. `noveltygate_probe_v11` ran at 1500 and produced 7.8 actions/game
# against the control's 90.8, which was enough to validate the pipeline and nothing else.
#
# 0 = the full 7920 s per game, ~2.6 h of quota, and the only setting whose RHAE and dead-action
# rate can be read against the control's 4.03 and 40.7%.
INTERACTIVE_BUDGET_DEFAULT = 0

# Passes over the game list. Upstream ships 1, and every archived run used it -- which is
# why almost no arm has ever been resolvable. PLAN.md measured the cost: per-game score
# delta has sd 3.73, so a single 25x1 run resolves only ~+-1.2 in mean per-game score, and
# the offline verdict was wrong on 3 of 3 comparisons at the 0.90 bar. Tufa do not work
# this way: configs/significance.json points at run dirs named `official-2gpu-20seed-12h`,
# i.e. 20 seeds compared with a paired bootstrap.
#
# We were also leaving the room to fix it unused. compaction_v23 ran 2 h 13 m against a 9 h
# `target.max_runtime_s` -- 24.6% of the budget Kaggle hands us. At 3 passes, 25 games x 3
# = 75 runs through 28 slots is 3 waves, and `wall-clock-guard` re-fits the per-game budget
# to remaining/waves automatically, so this stays inside the same 9 h with one setup cost
# instead of three.
#
# Set to 1 only when a run's purpose is a smoke test rather than a measurement.
N_PASSES = int(os.environ.get("CORVID_N_PASSES", "3"))

SOURCE_NB = REPO_ROOT / "kaggle_submission_llm_stock" / "_upstream" / "duck-qwen3-8-27b-fp8.ipynb"
OUT = HERE / "corvid-arc3-solver.ipynb"
METADATA = HERE / "kernel-metadata.json"

THEIR_DATASET = "keithtyser/taaf-duck-qwen38-serving-v1"
OUR_DATASET = "amosokello451/corvid-source"

# The serving runtime. `vllm-0271` REPLACES it rather than adding to it -- you install one vLLM,
# and the old wheelhouse would only cost 5.2 GB of mount time, which comes out of the GPU session.
# The slug here, setup_commands.json's WHEELHOUSE_OWNER/SLUG (patched in rebrand_corvid.py) and
# kernel-metadata.json must all name the same dataset, or Kaggle mounts one thing while the setup
# script looks for another and the run dies before a game is played.
STOCK_WHEELHOUSE = "driessmit1/arc3-vllm-h100-wheelhouse-v3"
NEW_WHEELHOUSE = "saltb0x/arc3-vllm-wheelhouse-v0271-cu129"
WHEELHOUSE = NEW_WHEELHOUSE if "vllm-0271" in ACTIVE_ARMS else STOCK_WHEELHOUSE
# rebrand_text() leaves foreign owner/slug refs alone, so THEIR_DATASET survives it intact and this
# single swap is the only place our own slug enters the notebook.

HEADER = """# Corvid — ARC-AGI-3 solver

An LLM agent that plays the ARC-AGI-3 competition arcade. A Qwen3.8-27B-FP8 policy is served locally
by vLLM on a single RTX Pro 6000; the agent sees each frame as both an ascii grid and an upscaled
image, reasons in a Python sandbox, and emits environment actions through a tool call.

This notebook is infrastructure only. It installs the ARC runtime from the competition wheelhouse,
mounts the Corvid source bundle, runs the solver's setup commands (serving wheels, vLLM startup),
loads the pickled benchmark, plays the games, and writes results to `/kaggle/working`. The solver
itself lives in the attached `corvid-source` dataset.

Diagnostics are minimised during a real competition rerun (`KAGGLE_IS_COMPETITION_RERUN`) and kept
full otherwise, where the notebook plays the competition's bundled environment files offline instead
of the live gateway.

**Note**: if you copy this notebook you must select the RTX Pro 6000 GPU manually.

*Provenance: the solver derives from the ARC-AGI-3 harness published by the Tufa Labs team
(Harold Bessis, Jeroen Cottaar, Isaiah Pressman, Andries Smit, Michal Tesnar, Stefano Viel), shared
publicly on the competition forum. The scheduling, budgeting and action-filtering changes on top of
it are ours.*
"""

# Each patch is (name, anchor, replacement). The anchor must appear exactly once across all code
# cells; a patch that matches zero or several places is a build failure rather than a silent no-op.
PATCHES: list[tuple[str, str, str]] = [
    (
        "pickle-alias",
        "# Restore the deployment target and record the real submission state on it.\n",
        # The bundle's own modules are `corvid.*` now, but `deploy_target.pkl` and
        # `benchmark_initial.pkl` were pickled against `taaf.*` and name those modules internally.
        # Alias them before either load, or cell 10 dies before a single action is played.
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
        "    if _module_name == \"corvid\" or _module_name.startswith(\"corvid.\"):\n"
        "        sys.modules[\"taaf\" + _module_name[len(\"corvid\"):]] = _module\n"
        "\n"
        "# Restore the deployment target and record the real submission state on it.\n",
    ),
    (
        "thinking-cap",
        "# Honour any PYTHONPATH a setup command exported.\n"
        "for entry in reversed([e for e in os.environ.get(\"PYTHONPATH\", \"\").split(os.pathsep) if e]):\n"
        "    if entry not in sys.path:\n"
        "        sys.path.insert(0, entry)",
        # Placement is load-bearing and the failure is silent. tool_agent.py:137 reads this at MODULE
        # level, and the next cell's unpickle imports inference.framework.solver, which imports
        # tool_agent at solver.py:37. Set it earlier and the setup loop above overwrites it from
        # setup_commands.json; set it later and the module has already been imported with 0.
        #
        # Held at 0 (server default) on purpose, which is what `corvid_rebrand_control` ran.
        #
        # The tempting value is 2500: the median acting turn generates ~3k tokens but p99 is 32-40k
        # and the worst single turn hit 71,316 -- about 91 minutes of a 132-minute game, on one turn.
        # That was tried, and it backfired. tool_agent.py:955 does
        # `reply_reserve_tokens = max_output_tokens or 512`, so capping output also shrinks
        # context_budget_tokens 31,744 -> 29,756, which forces history trimming, which changes the
        # prompt prefix, which collapses the vLLM prefix cache 36.1% -> 21.7%. Measured end to end in
        # data/run_archive/README.md ("The thinking cap backfires"): turns/game 22.1 -> 9.4 and levels
        # 26 -> 13. The GPU was saturated in both runs; it was misspent compute, not idleness.
        #
        # Capping output is still worth doing -- but only after decoupling reply_reserve from it, and
        # as its own gated experiment. Setting it here confounds anything else the run is measuring.
        #
        # The placement below stays load-bearing even at 0: it documents the ordering the validator
        # asserts, so a future value change lands somewhere that actually takes effect.
        "# Honour any PYTHONPATH a setup command exported.\n"
        "for entry in reversed([e for e in os.environ.get(\"PYTHONPATH\", \"\").split(os.pathsep) if e]):\n"
        "    if entry not in sys.path:\n"
        "        sys.path.insert(0, entry)\n"
        "\n"
        "# Thinking budget per completion. 0 = server default, matching the corvid_rebrand_control\n"
        "# baseline. Do NOT raise this without also decoupling reply_reserve_tokens from it in\n"
        "# tool_agent.py: the two are wired together, and capping output silently shrinks the context\n"
        "# budget and collapses the prefix cache. See data/run_archive/README.md.\n"
        "#\n"
        "# MUST be set here: after the setup loop (which exports LOCAL_ANALYZER_MAX_OUTPUT=0) and\n"
        "# before the next cell unpickles, because that unpickle imports\n"
        "# inference.framework.solver -> inference.agent.tool_agent, which reads this at module level\n"
        "# and never re-reads it.\n"
        "os.environ[\"LOCAL_ANALYZER_MAX_OUTPUT\"] = \"0\"\n"
        "# Arm `context-window`. The analyzer limits itself to 32,768 tokens while the\n"
        "# server runs --max-model-len 262144, so it uses an eighth of what it could.\n"
        "# Measured consequence: context_budget_tokens is 31,744, which holds a median\n"
        "# of 18 history messages -- about six turns -- while the code asks for thirty\n"
        "# (_PERSISTENT_HISTORY_ASSISTANT_TURNS). The budget is therefore exceeded on\n"
        "# essentially every turn, and _drop_oldest_history_block evicts from the FRONT,\n"
        "# which shifts every token after it and invalidates the vLLM prefix cache. That\n"
        "# is why the hit rate sits at 36.1% across every run: only the system prompt\n"
        "# still hits. 64% of every prompt is re-prefilled, and prefill competes with\n"
        "# generation for the same saturated GPU.\n"
        "#\n"
        "# Tripling the window holds ~18 turns instead of ~6, so eviction becomes\n"
        "# occasional rather than constant. Bigger prompts to make the run faster:\n"
        "# cached prefill is nearly free, and today we pay full prefill every turn\n"
        "# precisely because we invalidate the cache every turn. KV cache usage was\n"
        "# only 44%, so there is headroom. 98,304 + an unbounded reply still sits far\n"
        "# inside the server's 262,144.\n"
        "#\n"
        "# Note this is the OPPOSITE direction to the change the archive records as\n"
        "# catastrophic: shrinking the effective budget collapsed the cache 36.1% ->\n"
        "# 21.7% and halved turns/game. Read `Prefix cache hit rate` in\n"
        "# vllm-openai-server.log first -- it moves before, and more legibly than, the score.\n"
        "# Arm `no-thinking`. Thinking is the dominant token sink: the median acting turn\n"
        "# generates 3,092 tokens, p99 is 39,930 and the worst single turn hit 71,316 --\n"
        "# about 91 minutes of a 132-minute game, on one turn. The run is token-bound at\n"
        "# ~2.8M generated tokens, so actions = 2.8M / tokens-per-action, and every arm so\n"
        "# far has only moved tokens around rather than reducing the divisor: batching\n"
        "# between turns (-6% actions), output-cap between calls (0%), context-window\n"
        "# trading memory for context (-42%). Removing the reasoning trace reduces it.\n"
        "#\n"
        "# Distinct from output-cap, which failed: that capped a single completion and the\n"
        "# model answered by taking more calls per action (2.10 -> 2.24). This removes the\n"
        "# trace itself rather than truncating it.\n"
        "#\n"
        "# Evidence it is affordable: arXiv 2607.06764 reached 67.25% pass@2 at $0.62/task\n"
        "# with an open-weight model in NON-THINKING mode, beating heavy test-time compute,\n"
        "# and concluded the pipeline is generation-bound rather than selection-bound.\n"
        "#\n"
        "# Same load-bearing placement as max_output: tool_agent.py:144 reads this at MODULE\n"
        "# level, and the next cell's unpickle imports tool_agent. Set it earlier and the\n"
        "# setup loop overwrites it from setup_commands.json; set it later and the module\n"
        "# has already been imported with the old value. Either way the run looks entirely\n"
        "# normal and the arm silently does nothing.\n"
        f"os.environ[\"LOCAL_ANALYZER_ENABLE_THINKING\"] = \"{_ENABLE_THINKING}\"\n"
        "# Arm `reasoning-effort`. Same load-bearing placement as the two above: this is read\n"
        "# per-request by openai_compat.build_chat_payload, but the analyzer module around it is\n"
        "# imported by the next cell's unpickle, so setting it later risks the module having\n"
        "# cached a config built without it. Empty string sends nothing and inherits Qwen's\n"
        "# `xhigh` default, which is what every run before this one did.\n"
        f"os.environ[\"LOCAL_ANALYZER_REASONING_EFFORT\"] = \"{_REASONING_EFFORT}\"\n"
        "print(f\"corvid: max_output -> {os.environ['LOCAL_ANALYZER_MAX_OUTPUT']} "
        "(server default, matches control); \"\n"
        "      f\"thinking -> {os.environ['LOCAL_ANALYZER_ENABLE_THINKING']}; \"\n"
        "      f\"reasoning_effort -> {os.environ['LOCAL_ANALYZER_REASONING_EFFORT'] or 'xhigh (model default)'}\", "
        "flush=True)",
    ),
    (
        "run-labels",
        "# Make one-off changes to `bm`, `bm.games`, or `bm.solver` here before the run starts.\n"
        "# Example:\n"
        "# bm.label = f\"{bm.label}-debug\"",
        # The labels are pickled string data, so the source rename cannot reach them.
        "# One-off changes to `bm`, `bm.games`, or `bm.solver` go here, before the run starts.\n"
        "# The labels below are pickled string data, so renaming the source cannot reach them.\n"
        "bm.label = \"corvid\"\n"
        "bm.solver.label = \"corvid\"\n"
        "\n"
        "# Phase 0: a fixed 13-game set. The pass count is set below, in the `n-passes` cell.\n"
        "#\n"
        "# Filter on `env_name`, NOT `game_id`. game_id is '' on every element of\n"
        "# benchmark_initial.pkl -- it is assigned in game_api.py's start_game() from the engine's\n"
        "# environment_info, i.e. only after a game starts. env_name is populated up front and is\n"
        "# 25 distinct 'xxxx-<hash>' strings, so it is the only id available at this point.\n"
        "#\n"
        "# The set: 7 tier-A stable games + 6 tier-B. The tier-B six are the ones whose scoring\n"
        "# FLIPS between passes in baseline3x_v23 (cn04 and tn36 scored in 1/3 passes, ka59/lf52/\n"
        "# wa30 in 2/3), plus ar25 as a high-level anchor at 10 levels. Extra passes buy resolution\n"
        "# exactly where a game is unstable, so the flip-prone games are what earns 5 passes; the\n"
        "# tier-B games that already score 3/3 would gain little.\n"
        "#\n"
        "# Tier C is excluded: g50t/m0r0/sk48/tr87 scored 0 in all three control passes, so they\n"
        "# consume a queue slot and a per-game budget to contribute a guaranteed zero.\n"
        "PHASE0_GAMES = {\n"
        "    \"lp85\", \"r11l\", \"re86\", \"sb26\", \"su15\", \"tu93\", \"vc33\",\n"
        "    \"ar25\", \"cn04\", \"ka59\", \"lf52\", \"tn36\", \"wa30\",\n"
        "}\n"
        "if not TRUE_SUBMISSION:\n"
        "    _before = len(bm.games)\n"
        "    bm.games = [g for g in bm.games\n"
        "                if str(getattr(g, \"env_name\", \"\")).split(\"-\")[0] in PHASE0_GAMES]\n"
        "    _kept = {str(getattr(g, \"env_name\", \"\")).split(\"-\")[0] for g in bm.games}\n"
        "    # Fail loudly. A filter that silently matches nothing leaves an empty queue, and one\n"
        "    # that silently matches everything measures a different game set than it reports --\n"
        "    # either way the run looks fine and the numbers mean something else.\n"
        "    missing = sorted(PHASE0_GAMES - _kept)\n"
        "    if len(bm.games) != len(PHASE0_GAMES) or missing:\n"
        "        raise SystemExit(\n"
        "            f\"phase 0 game filter matched {len(bm.games)} of {len(PHASE0_GAMES)} \"\n"
        "            f\"(from {_before}); missing={missing}\")\n"
        "    print(f\"corvid: phase 0 set -> {len(bm.games)} games {sorted(_kept)}\", flush=True)\n"
        "\n"
        "# analyzer_timeout is deliberately left at the upstream 900s. Cutting it to 300s was tried in\n"
        "# l5l6_run and backfired hard: timeouts went 32 -> 264 and time lost to them went 14.5% ->\n"
        "# 40.0% of all game time, because the cut converts slow-but-successful requests into\n"
        "# failures rather than killing hung ones. Acting turns/game fell 22.1 -> 15.8 and levels\n"
        "# 26 -> 18. See data/run_archive/README.md, \"The timeout cut backfires too\".",
    ),
    (
        "n-passes",
        "bm.n_passes = 1\nbm.game_weights = None\n",
        # More passes is not more compute -- the wall-clock guard divides the same budget by
        # the wave count, so 3 passes means each game plays for a third as long. That is the
        # trade being made deliberately: three shorter paired samples per game beat one long
        # unresolvable one, because the thing that has blocked every arm is variance, not
        # per-game depth. Watch actions/game against the 1-pass baseline when reading the
        # first run under this.
        # INTERACTIVE ONLY. A scored rerun plays 110 games from the gateway; at 3 passes that
        # is 330 runs through 28 slots = 12 waves, and the wall-clock guard would size the
        # per-game budget at 31800/12 = 2650s against the 7860s a single pass gets. Extra
        # passes buy statistical resolution offline and would gut the submission, so
        # TRUE_SUBMISSION keeps upstream's 1. Same shape as the interactive budget cap above,
        # and asserted in _local_validate.py for the same reason.
        f"bm.n_passes = 1 if TRUE_SUBMISSION else {N_PASSES}\n"
        "bm.game_weights = None\n"
        "print(f\"corvid: n_passes -> {bm.n_passes} "
        "({len(bm.games)} games x {bm.n_passes} = {len(bm.games) * bm.n_passes} runs; "
        "submission={TRUE_SUBMISSION})\", "
        "flush=True)\n",
    ),
    (
        "wall-clock-guard",
        "# Outside a real submission, stop ~10 min before the wall-clock budget for a graceful exit.\n"
        "soft_end = None\n"
        "if not TRUE_SUBMISSION:\n"
        "    budget = float(getattr(target, \"max_runtime_s\", 0.0) or 0.0)\n"
        "    if budget > 0:\n"
        "        soft_end = datetime.fromtimestamp(NOTEBOOK_START_EPOCH) + timedelta("
        "seconds=budget - min(600.0, budget / 2))\n",
        # Upstream leaves soft_end None in submission mode, so nothing enforces the wall. The
        # per-game budget is a constant (7920 s) that upstream tuned to fill 4 waves of a 110-game
        # queue exactly; if the rerun exposes a different game count, or setup runs long, the last
        # wave overruns the notebook. Derive the budget from the queue we actually got instead.
        "# Fit the schedule to the wall clock instead of trusting a constant. The queue runs\n"
        "# len(bm.games) games through solver.concurrency slots, so it takes ceil(n / slots) waves\n"
        "# and each wave costs one per-game budget. Sizing the budget as (remaining / waves) makes\n"
        "# the final wave land exactly on soft_end, whatever game count the gateway exposes.\n"
        "#\n"
        "# The budget is only ever clamped downward: raising it is a real change to how long each\n"
        "# game gets to play, which belongs in its own gated experiment, not in a safety guard.\n"
        "SOFT_END_MARGIN_S = 600.0\n"
        "# An interactive Save & Run spends the weekly GPU quota, and the full schedule needs\n"
        "# ~2.5 h (25 games / 28 slots = 1 wave of 7920 s, plus the vLLM install and a 36 GB\n"
        "# weight load). A run that gets killed part-way leaves no completed version to submit.\n"
        "# Cap the budget for interactive runs only, so Save & Run finishes and the version is\n"
        "# submittable. A real rerun (TRUE_SUBMISSION) keeps target.max_runtime_s untouched and\n"
        "# is what actually gets scored, so this cannot affect the score.\n"
        f"INTERACTIVE_BUDGET_S = float(os.environ.get(\"CORVID_INTERACTIVE_BUDGET_S\", "
        f"{INTERACTIVE_BUDGET_DEFAULT}))\n"
        "soft_end = None\n"
        "budget = float(getattr(target, \"max_runtime_s\", 0.0) or 0.0)\n"
        "if not TRUE_SUBMISSION and INTERACTIVE_BUDGET_S > 0:\n"
        "    budget = min(budget, INTERACTIVE_BUDGET_S) if budget > 0 else INTERACTIVE_BUDGET_S\n"
        "    print(f\"corvid: interactive run, budget capped to {budget:.0f}s \"\n"
        "          f\"(scored rerun is unaffected)\", flush=True)\n"
        "if budget > 0:\n"
        "    margin = min(SOFT_END_MARGIN_S, budget / 2)\n"
        "    soft_end = datetime.fromtimestamp(NOTEBOOK_START_EPOCH) + timedelta("
        "seconds=budget - margin)\n"
        "    slots = max(1, int(bm.solver.concurrency))\n"
        # The queue is one task per GAME-RUN, not per game: solver._run_games creates
        # n_games * n_passes tasks and admits `concurrency` of them at a time. Counting
        # games alone undercounts the waves by exactly n_passes, so the guard sized a
        # 3-pass run as 1 wave and left the per-game budget at 7920s. That run fit only
        # because the 9 h budget had headroom -- at 4 passes the last wave would have been
        # cut off by soft_end with no warning.
        "    passes = max(1, int(getattr(bm, 'n_passes', 1)))\n"
        "    runs_queued = len(bm.games) * passes\n"
        "    waves = -(-runs_queued // slots)\n"
        "    remaining = budget - (time.time() - NOTEBOOK_START_EPOCH) - margin\n"
        "    previous = float(bm.solver.max_runtime_s_per_game or 0.0)\n"
        "    fitted = remaining / waves\n"
        "    if 0 < fitted < previous or previous <= 0:\n"
        "        bm.solver.max_runtime_s_per_game = fitted\n"
        "    print(\n"
        "        f\"corvid: {len(bm.games)} games x {passes} passes = {runs_queued} runs"
        " / {slots} slots = {waves} wave(s); \"\n"
        "        f\"per-game budget {previous:.0f}s -> {bm.solver.max_runtime_s_per_game:.0f}s; \"\n"
        "        f\"soft end {soft_end:%H:%M:%S} (margin {margin:.0f}s)\",\n"
        "        flush=True,\n"
        "    )\n",
    ),
]


def cell_sources(nb: dict) -> list[str]:
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]


def set_cell(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True) if isinstance(cell["source"], list) else text


def apply_everywhere(nb: dict, transform, *, cell_type: str = "code") -> None:
    for cell in nb["cells"]:
        if cell.get("cell_type") == cell_type:
            set_cell(cell, transform("".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]))


def main() -> int:
    if not SOURCE_NB.exists():
        raise SystemExit(
            f"missing {SOURCE_NB}.\nPull the 2.18 artifact first:\n"
            f"  kaggle kernels pull amosokello451/duck-qwen3-8-27b-fp8 -p {SOURCE_NB.parent} -m"
        )

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    nb = json.loads(SOURCE_NB.read_text(encoding="utf-8"))

    if not any(THEIR_DATASET in src for src in cell_sources(nb)):
        raise SystemExit(f"expected {THEIR_DATASET!r} in the upstream notebook, found none")

    apply_everywhere(nb, rebrand_text)
    apply_everywhere(nb, lambda s: s.replace(THEIR_DATASET, OUR_DATASET))
    if WHEELHOUSE != STOCK_WHEELHOUSE:
        if not any(STOCK_WHEELHOUSE in src for src in cell_sources(nb)):
            raise SystemExit(f"expected {STOCK_WHEELHOUSE!r} in the notebook to swap, found none")
        apply_everywhere(nb, lambda s: s.replace(STOCK_WHEELHOUSE, WHEELHOUSE))
        # kernel-metadata.json is hand-maintained and only validated below, never rewritten here.
        # Patching it in memory instead would silence exactly the check that matters: Kaggle mounts
        # what the FILE declares, so a file still naming the old wheelhouse means the setup script
        # looks for a directory that was never mounted.
        if WHEELHOUSE not in metadata.get("dataset_sources", []):
            raise SystemExit(
                f"kernel-metadata.json still declares {STOCK_WHEELHOUSE!r}; "
                f"set dataset_sources to {WHEELHOUSE!r} to match arm `vllm-0271`"
            )

    apply_everywhere(nb, rebrand_text, cell_type="markdown")

    # Last, so the rebrand rules cannot touch it: HEADER names the upstream authors and their lab by
    # name on purpose, and running `Tufa -> Corvid` over that would credit their solver to us.
    first_markdown = next(c for c in nb["cells"] if c.get("cell_type") == "markdown")
    set_cell(first_markdown, HEADER)
    first_markdown.pop("attachments", None)

    for name, anchor, replacement in PATCHES:
        hits = [c for c in nb["cells"] if c.get("cell_type") == "code" and anchor in "".join(c["source"])]
        if len(hits) != 1:
            raise SystemExit(f"patch {name!r}: anchor matched {len(hits)} cells, expected exactly 1")
        cell = hits[0]
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        set_cell(cell, source.replace(anchor, replacement))

    body = "\n".join(cell_sources(nb))
    code_only = "\n".join(
        line
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
        for line in ("".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]).splitlines()
        if not line.lstrip().startswith("#")
    )

    if THEIR_DATASET in code_only:
        raise SystemExit("upstream's dataset ref is still live in code after the swap")
    for source in metadata["dataset_sources"]:
        if source not in body:
            raise SystemExit(f"kernel-metadata declares {source} but the notebook does not")

    # The three things that make this the 2.18 serving configuration rather than one of the old ones.
    if not metadata.get("model_sources"):
        raise SystemExit("model_sources missing: the repacked model is a Kaggle MODEL, not a dataset")
    if "57e612b4" not in (metadata.get("docker_image") or ""):
        raise SystemExit("docker_image must be the 57e612b4 image the 2.18 ran on")
    if metadata.get("machine_shape") != "NvidiaRtxPro6000":
        # Omitting this once got us a Tesla P100 and an instant assertion failure.
        raise SystemExit("kernel-metadata must pin machine_shape=NvidiaRtxPro6000")

    # Corvid-arm guards. The stock arm banned every local override because our edits plus ARM-A once
    # turned 2.18 into 1.18; this arm makes specific changes, so the guard names them instead. Anything
    # not on this list is still forbidden.
    for banned in ("_ARM_A_ENV", "cut_loss_min_level_actions"):
        if banned in code_only:
            raise SystemExit(f"{banned!r} present -- not an intended Corvid-arm change")
    # The stock arm banned every LOCAL_ANALYZER_ override outright. This arm sets exactly one, so the
    # ban becomes an allowlist: any other analyzer knob appearing here is still a build failure.
    allowed_analyzer_overrides = {"LOCAL_ANALYZER_MAX_OUTPUT", "LOCAL_ANALYZER_ENABLE_THINKING",
                                  "LOCAL_ANALYZER_REASONING_EFFORT"}
    found = set(re.findall(r"LOCAL_ANALYZER_[A-Z_]+", code_only))
    if found - allowed_analyzer_overrides:
        raise SystemExit(f"unexpected analyzer override(s): {sorted(found - allowed_analyzer_overrides)}")
    for required in ('sys.modules["taaf"', 'bm.label = "corvid"', "SOFT_END_MARGIN_S",
                     # Back to "0" (server default, the control's value): `output-cap` was null,
                     # and leaving it set would confound the context-window draw.
                     'os.environ["LOCAL_ANALYZER_MAX_OUTPUT"] = "0"',
                     # Asserted rather than left free so a build cannot quietly ship the control
                     # while claiming to test the arm -- or the reverse. The value tracks
                     # ACTIVE_ARMS, so this pins whichever of the two the arm selection implies.
                     f'os.environ["LOCAL_ANALYZER_ENABLE_THINKING"] = "{_ENABLE_THINKING}"',
                     f'os.environ["LOCAL_ANALYZER_REASONING_EFFORT"] = "{_REASONING_EFFORT}"'):
        if required not in code_only:
            raise SystemExit(f"expected Corvid-arm change {required!r} is missing")
    # Both of the levers that shrink a budget to "save" it have now regressed a run: the thinking cap
    # (prefix cache) and the timeout cut (dead analyzer time). Ban them outright rather than trusting
    # the next author to re-read the archive.
    if "analyzer_timeout" in code_only:
        raise SystemExit(
            "analyzer_timeout override present -- it cost 40% of game time in l5l6_run; "
            "see data/run_archive/README.md before re-introducing it"
        )
    for stale in ("taaf-source-stock", "TAAF_KAGGLE", "taaf.kaggle:"):
        if stale in body:
            raise SystemExit(f"{stale!r} survived the rebrand")

    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            compile(source, f"cell{i}", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    # ensure_ascii=True on purpose: the upstream notebook contains non-ASCII characters, and the
    # Kaggle CLI reads the file with the Windows ANSI codepage, which dies with
    # "'charmap' codec can't decode byte 0x9d". Escaping them keeps the JSON semantically identical
    # while making the file pure ASCII and readable by any codec.
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"  dataset -> {OUR_DATASET}")
    print(f"  patches applied: {', '.join(name for name, _, _ in PATCHES)}")
    print("  model_sources + docker 57e612b4 + machine_shape pinned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
