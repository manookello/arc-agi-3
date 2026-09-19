"""Produce `notebooks/corvid-source/` from the stock upstream tree.

The 2.18/2.16 artifact runs `notebooks/taaf-source-stock/`, a byte-identical copy of keithtyser's
serving source. We keep that tree untouched forever -- it is the only thing we can diff against when a
run regresses, and `SOURCE_IDENTITY.json` inside it is a hash manifest that would become a lie the
moment we edited a file in place. So this builds a *separate* renamed tree rather than renaming the
original.

What gets renamed and why it is not a blind sed:

  * `taaf.kaggle:` is a log prefix, but `taaf.kaggle_random` is a real module. The prefix is rewritten
    first, so the general rule cannot turn the prefix into `corvid.kaggle:`.
  * `taaf-kaggle-bundle.json` and `taaf_kaggle_sources.pth` get short names (`corvid-bundle.json`,
    `corvid_sources.pth`), not the mechanical `corvid-kaggle-*` the general rule would give.
  * Other people's Kaggle slugs (`driessmit1/taaf-...`, `keithtyser/taaf-duck-...`) are references to
    artifacts that exist under those names. Renaming them would make the docs point at nothing, so
    every `<owner>/<slug>` pair is masked out before the general rules run and restored after.
  * `SOURCE_IDENTITY.json`, `serving_reference/`, and the two `.pkl` files are provenance or binary and
    are copied verbatim. The pickles still name `taaf.*` modules; the notebook installs a
    `sys.modules` alias before loading them.

Run: python tools/rebrand_corvid.py [--force]
"""
from __future__ import annotations

import argparse
import re
import shutil
import time
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STOCK = REPO_ROOT / "notebooks" / "taaf-source-stock"
CORVID = REPO_ROOT / "notebooks" / "corvid-source"

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".venv"}
SKIP_SUFFIXES = {".pyc", ".pyo"}

# Copied byte-for-byte: provenance records and binaries. Paths are relative to the tree root.
VERBATIM = {
    "SOURCE_IDENTITY.json",
    "deploy_target.pkl",
    "benchmark_initial.pkl",
    "serving_reference/model.safetensors.index.json",
    "serving_reference/official-file-hashes.json",
}

# Rewritten wholesale rather than pattern-replaced -- both are stale deploy-time snapshots of a
# machine we do not own, and cell 12 sets the live labels anyway.
# `passes` is deliberately not stated here. It is set by the notebook
# (kaggle_submission_corvid/build_notebook.py, arm `n-passes`) and printed by the run, so
# hardcoding it in the bundle preamble only creates a second number that can go stale --
# which it did, reading 1 while the notebook ran 3.
PREAMBLE = """benchmark.label : corvid
benchmark.solver: corvid harness (Qwen3.8-27B-FP8, vLLM, single RTX Pro 6000)
"""

GIT_STATUS = "corvid-source: built by tools/rebrand_corvid.py from the stock serving bundle.\n"

# Owner/slug pairs belong to other people's Kaggle artifacts; mask them so the rules below skip them.
FOREIGN_REF = re.compile(r"\b(?:driessmit1|jeroencottaar|keithtyser|foysalemonshanto)/[A-Za-z0-9._-]+")

# Order matters: the specific rewrites must run before the general identifier rules, or the general
# rules will have already mangled their inputs.
SPECIFIC = [
    ("taaf-kaggle-bundle.json", "corvid-bundle.json"),
    ("taaf_kaggle_sources.pth", "corvid_sources.pth"),
    ("taaf_setup_env.json", "corvid_setup_env.json"),
    ("taaf.kaggle:", "corvid:"),
    ("tufa-arc-agi-framework", "corvid-framework"),
    ("taaf_kaggle_run_share.ipynb", "corvid_kaggle_run_share.ipynb"),
    ("taaf_kaggle_run.ipynb", "corvid_kaggle_run.ipynb"),
]

GENERAL = [
    ("TAAF", "CORVID"),
    ("taaf", "corvid"),
    ("Taaf", "Corvid"),
    ("TUFA", "CORVID"),
    ("Tufalabs", "Corvid"),
    ("tufalabs", "corvid"),
    ("Tufa", "Corvid"),
    ("tufa", "corvid"),
    ("DUCK", "CORVID"),
    ("Duck", "Corvid"),
    ("duck", "corvid"),
]

# Directory renames, applied deepest-last so parents move before children are looked up.
DIR_RENAMES = [
    ("src/tufa-arc-agi-framework", "src/corvid-framework"),
    ("src/corvid-framework/src/taaf", "src/corvid-framework/src/corvid"),
]

FILE_RENAMES = [
    ("taaf-kaggle-bundle.json", "corvid-bundle.json"),
    ("src/corvid-framework/src/corvid/kaggle/taaf_kaggle_run.ipynb",
     "src/corvid-framework/src/corvid/kaggle/corvid_kaggle_run.ipynb"),
    ("src/corvid-framework/src/corvid/kaggle/taaf_kaggle_run_share.ipynb",
     "src/corvid-framework/src/corvid/kaggle/corvid_kaggle_run_share.ipynb"),
]

PROMPTS = "src/ARC3-Inference/inference/agent/prompts.py"
TOOL_AGENT = "src/ARC3-Inference/inference/agent/tool_agent.py"
SOLVER = "src/ARC3-Inference/inference/framework/solver.py"
SERVING = "src/ARC3-Inference/inference/framework/kaggle.py"
SETUP = "setup_commands.json"
COMPAT = "src/ARC3-Inference/inference/utils/openai_compat.py"
VISION = "src/ARC3-Inference/inference/agent/vision_context.py"

# Behavioural edits, applied after the rename. They live here rather than as hand-edits in
# `notebooks/corvid-source/` because this script rebuilds that tree from scratch under --force, and a
# hand-edit would vanish silently. Same contract as build_notebook.py's PATCHES: an anchor that
# matches zero or several times is a build failure, never a quiet no-op.
#
# Why these exist: the harness gives a game ~21 model turns and ~80 actions, while a 7-level game
# needs 300-500 actions. Actions per game is the binding constraint on score, which is quadratic in
# levels reached. Half of all acting turns currently emit exactly one action, and the prompt is the
# reason -- it frames a turn as one observe-plan-act cycle and tells the model to minimise actions,
# which under `arc_agi.scorecard` earns nothing at all.
#
# Arms. `l5l6_run` (2026-08-22) burned a GPU day producing a result nobody could attribute, because
# every lever any previous arm had added was still active and only one had been neutralised. The
# levers therefore carry an arm tag, and ACTIVE_ARMS below decides which of them the tree gets.
#
# Editing ACTIVE_ARMS *is* the experiment definition. bundle_source.py imports the filtered PATCHES,
# so its policy check replays exactly the selection built here and a disabled lever cannot leak into
# the bundle.
#
#   memory-supervisor  L5 durable memory (GUIDE/WORKING split) + L6 stagnation supervisor.
#   batching           L3/L4 prompt: turn-is-a-sequence, the scoring law, batch aggressively.
#                      Never yet tested unconfounded -- it rode with L1+L2 in corvid_bundle_v1 and
#                      with L1 in l5l6_run. Deserves its own draw.
#   time-budget        Surfaces the per-game clock in the user turn. Also never tested alone.
#
# `corvid_rebrand_control` (26 levels, 40.7% dead) is the baseline, and it had NO arms active. So
# ACTIVE_ARMS = {"memory-supervisor"} means "control plus exactly the thing we are testing".
#
# 2026-08-24: switched to `batching` alone, on evidence from the control run itself.
# All 25 games in `corvid_rebrand_control/benchmark.json` ended at exactly 132.0 minutes with
# state `gave_up`. Not one ended by solving the game or by exhausting its action budget, and
# ar25 was on level 4 and still climbing when the clock stopped. The run is entirely
# wall-clock-bound: turns per game are pinned at ~17-33, and the only thing that varies 10x
# between games is how many actions each turn commits.
#
# Across those 24 games: batch% vs actions r = +0.724, batch% vs final score r = +0.346 --
# the best score correlate available. Generated tokens per action runs the other way
# (r = -0.786 vs actions, -0.227 vs score), though difficulty confounds that one and the
# thinking-cap post-mortem already showed capping output directly is a trap.
#
# At dc22's 89% batch rate and today's turn counts, actions/game goes ~95 -> ~225. The
# counterfactual on the same run: +1 level on every game is offline mean 11.67 vs 4.03 today.
#
# 2026-08-25: `batching` ran and is dead. Result in data/run_archive/batching_v1.
#
# The mechanism moved exactly as designed -- mean batch% 65.6 -> 75.5, actions/acting-turn
# 4.10 -> 4.45 -- and the outcome did not: mean score 4.03 -> 4.02, levels 26 -> 22, actions
# 2270 -> 2126, dead-action rate 40.7% -> 42.0% (FAIL on the r=-0.797 gate), paired_compare
# NOT PROVEN at P=0.73.
#
# Why it could not have worked: the vLLM log shows the GPU pinned at 25 concurrent requests,
# 0 waiting, ~450 tok/s, 0% idle samples, for the whole 132 minutes of BOTH runs. The run
# does not buy turns, it buys a fixed ~2.8M generated tokens. So
#     actions = 2.8M / tokens-per-action
# and batching never touched tokens-per-action (1252 -> 1294). It bought +8.5% actions per
# turn and paid -13.6% turns for it, because planning a longer sequence costs more thinking
# per turn. Net -6% actions. Redistributing a fixed budget cannot add to it.
#
# So the only levers that raise actions are the ones that lower tokens-per-action or raise
# throughput. `output-cap` is the first: the archive's turn-cost distribution has a median of
# 3,092 tokens but a p99 of 39,930 and a max of 71,316, and the slowest 10% of turns burn 40%
# of all generated tokens. Capping at 8,000 truncates 17% of turns, all tail, leaves the
# median untouched, and predicts 2,270 -> ~3,087 actions (1.36x).
#
# This is the experiment kaggle_submission_corvid/build_notebook.py's `thinking-cap` comment
# already sanctions: "worth doing -- but only after decoupling reply_reserve from it, and as
# its own gated experiment". The decoupling is the patch below; the value is set there.
# 2026-08-25: `output-cap` ran and was null. Result in data/run_archive/outputcap_v1.
#
# The decoupling worked exactly as intended -- max_output 8000 with
# reply_reserve pinned at 512, context_budget unchanged at 31,744, prefix cache
# 36.0% vs the control's 36.1% -- and the outcome did not move: actions
# 2270 -> 2284, tokens/action 1252 -> 1269, levels 26 -> 25, dead-action
# 40.7% -> 41.0%, paired_compare NOT PROVEN at P=0.42.
#
# Why it could not work: `max_tokens` caps a single completion, but a turn is a
# retry loop -- the analyzer is called repeatedly, yielding every 60s, until one
# call finally acts. Analyzer calls per action went 2.10 -> 2.24 and calls
# producing no tool call at all doubled, 46 -> 95. The model answered a smaller
# per-call budget by taking more calls. Squeezing a balloon.
#
# That makes three arms redistributing a fixed ~2.8M token budget (batching
# between turns, output-cap between calls) and none adding to it. The remaining
# lever raises the budget itself, and needs no source patch at all -- so the
# tree goes back to pure stock and the arm is one environment variable. See
# kaggle_submission_corvid/build_notebook.py.
#
# 2026-08-28: `novelty-gate`. The first arm that removes wasted actions instead of
# redistributing the fixed token budget. Calibrated offline against four archived runs before
# being written -- see the arm's own comment block below and
# `python tools/calibrate_prediction_gate.py`.
#
# 2026-08-29: `novelty-gate` PASSED and is archived as data/run_archive/noveltygate_v1
# (dead-action rate 40.7% -> 33.7%). It is therefore the BASELINE from here, not an arm under
# test, and `mtp-spec` is the single lever this draw adds on top of it.
#
# 2026-08-29: `vllm-0271` RAN AND DIED. The wheelhouse installed cleanly (199/199 wheels, exactly
# as tools/check_wheelhouse.py predicted) and the serving-overlay skip worked, but vLLM 0.27.1's
# engine never came up:
#     (EngineCore) RuntimeError: FlashInfer requires GPUs with sm75 or higher
# on a Blackwell RTX Pro 6000, which is sm_120. flashinfer 0.6.16.post3 built for cu129 cannot
# probe the device on this pinned docker image, so it misreads the capability and refuses. Nothing
# offline could have caught that -- the lock file was perfectly consistent. Reverted; the arm is
# kept in ALL_PATCHES so the finding is not lost, and re-enabling it needs a docker image whose
# CUDA matches the wheelhouse, or VLLM_ATTENTION_BACKEND set away from FlashInfer.
#
# 2026-08-29: `mtp-spec` RAN AND WAS NULL. It engaged (acceptance 3.0-3.4, decode 434.7 -> 550.1
# tok/s) and bought zero actions: tokens/action rose 1314 -> 1674, the same +27%. Archived as
# data/run_archive/mtpspec_v1. Turned OFF -- it costs KV headroom (44% -> 80%) and doubles prefill
# for nothing. The finding it produced is why `reasoning-effort` is now the arm: a turn is
# time-boxed, so throughput becomes thinking, and only the divisor is left to move.
#
# 2026-08-31: `serving-v31` RAN AND FAILED. Rung 0 (with --no-enable-chunked-prefill) timed out
# and it fell back to rung 1 = V22 (fp8 KV + MTP3 + async-scheduling), archived as
# data/run_archive/servingv22_v1: +20% actions, and dead-action 33.7% -> 45.1%, levels 27 -> 25,
# games scoring 18 -> 19. Breadth up, depth down -- the same trade reasoning_low_v1 made, milder.
# That is five arms that bought actions and lost levels. OFF.
#
# The tree is back to exactly what produced noveltygate_v1 (4.34 mean, 27 levels, 18/25,
# dead-action 33.7%), which is the only arm that ever passed the gate and has never been
# submitted. Every leaderboard number we hold predates it.
# 2026-09-01: `motion-channel` RAN AND FAILED. It was delivered and verified -- 152 motion strings
# reached the model, reproducing the sk48 ground-truth replay exactly -- and every correlated gate
# got worse: dead-action 33.7% -> 37.8%, level-ups/100 1.22 -> 1.12, non-zero 18/25 -> 16/25.
# Archived as motionchannel_v19. Turned OFF. Perceiving that objects moved is not the missing
# capability; knowing what to do about it is.
#
# `vision-8x` replaces it, and unlike every arm before it, its mechanism is already proven on other
# hardware of ours: AVO v17 drove prefill 84.1% -> 58.0% with a 512x512 board image. Prefill is 84%
# of Corvid's GPU work and no Corvid arm has ever attacked it.
# 2026-09-04: `history-compaction`. The first arm aimed at the thing that actually dominates the
# GPU bill, on external evidence rather than on our own guesswork. OpenAI measured 13.3% -> 38.3%
# on this exact benchmark from two changes -- retaining reasoning across moves, and replacing
# rolling truncation with compaction -- at ~6x fewer output tokens, and named the standard
# harness's "rolling truncation of history" as the defect. Corvid's `_drop_oldest_history_block`
# IS that defect.
#
# Why it should move the number. vLLM's prefix cache matches from token 0. Front-eviction changes
# where the history starts, so every token behind the cut is new and the common prefix collapses
# to the system message alone -- measured 36.1% against ~71% on a run that never trimmed. An
# append-only digest pinned right after the system message is a strict string *extension*: the
# whole of the previous turn's [system][digest] is still a prefix of this turn's, so it stays
# cached by construction. When the digest fills it freezes rather than truncating from the front,
# which would break the cache it exists to protect; from then on the arm degrades to exactly the
# control's behaviour, so it is never worse than eviction on information either.
#
# Isolated deliberately. `vision-8x` goes back OFF for this draw: its only run died on an
# ImageDraw import (corvid v20) so it has never produced data, and it attacks prefill too --
# shipping both would make the result unattributable, which is the `l5l6_run` mistake. The
# baseline is `noveltygate_v1` (dead 33.7%, prefix cache 34.1% final, 27 levels, 2216 actions).
#
# Gate this arm on prefix cache hit rate FIRST. If the cache does not move, the mechanism did not
# fire, whatever the score does -- the same rule `vision-8x` carries for MM cache.
# 2026-09-04: `history-compaction` RAN AND FAILED. The digest was delivered and verified live
# -- pinned right after the system prompt in 15 of 25 games' prompt snapshots, with real
# content -- and it bought nothing: prefix cache 42.9% -> 43.0%, the one number the arm exists
# to move. Dead-action rate 33.7% -> 38.6% (FAIL) and idle turns rose to 48.0%. Archived as
# data/run_traces/compaction_v23.
#
# The design error is worth keeping. Append-only preserves the DIGEST's own prefix, but the
# digest sits in front of the tail, so every time it grows the whole ~28k-token tail shifts and
# is invalidated anyway; [system][digest] is only ~10% of the prompt against eviction's ~5%.
# What the cache needs is a front that stays byte-identical for many consecutive turns, which
# is the rewrite-every-N design the commit explicitly rejected. Its digest also filled with
# transient plans -- 42 `Plan:` lines against 28 `World model:` -- so the model read a dozen
# abandoned probe plans every turn.
#
# OFF. The tree is back to the noveltygate_v1 baseline, which is the only arm that ever passed
# the gate, so the next draw is attributable against it.
#
# 2026-09-14: `level-memory` ON, `context-truth` OFF. The first arm to target what the harness
# THROWS AWAY at a level boundary rather than how much it keeps in the window.
#
# `_update_summarized_knowledge_from_step_summary` clears world/goal/action model, findings,
# questions and plan on every level-up AND every GAME_OVER. The one key it spares,
# `cross_level_notes`, is filled in 7 of the 214 carried-knowledge blocks in baseline3x_v23's
# prompt snapshots, against 146 for `World model`. So on each of that run's 136 terminal
# events (92 level-ups, 44 GAME_OVERs) the model restarted from nothing, and 54% of its actions
# (4,124 of 7,666) were played after a level-up. GAME_OVER is the starker case: it replays the
# SAME level, and stock erases what was learned about it at the moment it matters most.
#
# `context-truth` goes OFF, on evidence rather than preference: its causal claim was falsified
# on nvfp4_v6 (net true context went DOWN, 8 -> 7 turns) and it has never run on FP8. With it
# out the tree is exactly baseline3x_v23's novelty-gate-only config, so this draw is
# attributable against three measured passes of 33 / 30 / 29 levels.
#
# Gate: levels, n=3 passes. Mechanism check FIRST: tools/knowledge_carry.py must show the share
# of post-terminal prompts carrying a world model rising from the control's value. If it does
# not, the arm did not fire and the score is not evidence.
#
# 2026-09-14 (later): `level-memory` RAN AND FAILED, and is OFF. Mechanism perfect -- world-model
# survival 0% -> 100% (85/85), 1,363 carried tags -- and levels fell 30.7 -> 24.0 per pass
# (25/25/22). First-level clears were flat (52 -> 51) while levels beyond the first halved
# (40 -> 21): the previous level's world model misleads the model on a new layout, so the stock
# wipe is load-bearing. Archived as data/run_traces/levelmemory_v24. The tree is back to
# baseline3x_v23's novelty-gate-only config.
#
# 2026-09-16: `analyzer-temp-03` goes ON -- the Phase 3 sampling arm. Analyzer temperature
# 0.6 -> 0.3; top_p, top_k, max_output and the context window do not move. `novelty-gate` stays
# because the control ran with it: baseline3x_v23's own corvid_setup_env.json records
# LOCAL_ANALYZER_TEMPERATURE 0.6, and its artifacts carry 32 `revisited_state` halts. So this is
# one variable against three measured passes of 33 / 30 / 29 levels.
#
# The rest of Phase 3 stays OUT on evidence, not preference. `max_output` is 0 today, so a
# 2048-4096 cap is a NEW ceiling, and tool_agent's `_reply_reserve_tokens = self._max_output_tokens
# or 512` would cut the history budget 31,744 -> 28,160 in the same move. That is two variables,
# and both halves already ran: `output-cap` was null (a turn is a retry loop, so capping a
# completion bought more calls per action), and `context-truth` was falsified on exactly that
# paired reply-reserve shrink.
#
# Gate: levels, n=3 passes. Mechanism check FIRST: the run's corvid_setup_env.json must read
# LOCAL_ANALYZER_TEMPERATURE '0.3', and tools/response_format_stats.py must not show a worse
# markup-as-text or no-tool-call rate. Predicted +15% (~35.3 levels, ~2.7 SE at sd 2.08);
# kill at <= 30.7.
# 2026-09-16 (later): `analyzer-temp-03` goes OFF, unrun. The pushed run was cancelled before it
# produced anything, so the arm has no result -- it is not killed, just not yet measured. Phase 0
# comes first: a rigorous multi-pass baseline on a fixed game subset, which needs the tree at the
# control config (novelty-gate only) or it measures the arm instead of the control.
#
# 2026-09-19: EVERY arm goes off. This is not a verdict on novelty-gate -- it is a return to the
# only configuration that has ever been our best leaderboard draw.
#
# lb_submissions.csv:23, the best attributed score this project owns: "2026-08-18, stock,
# keithtyser-fork, 2.18, BEST EVER ... STOCK config (no ARM, no LOCAL_ANALYZER_* overrides) ...
# Same model as our q38 (1.18): the 1.0 gap is OUR config, not the model." Same weights, same
# hardware, a full LB point between his configuration and ours. Twelve arms have been built and
# measured since; one passed, and its effect was inside the noise.
#
# What turning novelty-gate off costs, measured: levels 27 -> 26 and dead-action rate
# 33.7% -> 40.7% (noveltygate_v1 vs corvid_rebrand_control). Both sit inside this config's own
# spread -- levels sd 2.08, dead-action sd 10.60 pp, and on the one 3-pass measurement the dead
# rate ran 34.5 / 35.4 / 53.3% by itself. So this is statistically free.
#
# With the set empty, `notebooks/corvid-source/src` is stock Duck plus the rename and nothing
# else, which is what makes the NVFP4 bundle honest about its own description: Duck's prompts,
# tool-use loop, game policy and scorer unchanged, serving swapped. bundle_source.py's
# check_policy_files_unchanged verifies that either way.
ACTIVE_ARMS: set = set()

ALL_PATCHES: list[tuple[str, str, str, str, str]] = [
    # -- history-compaction ------------------------------------------------------
    (
        "history-compaction",
        "compaction-constants",
        TOOL_AGENT,
        """_PERSISTENT_HISTORY_ASSISTANT_TURNS = 30
_RESPONSE_META_MAX_CHARS = 4000""",
        '''_PERSISTENT_HISTORY_ASSISTANT_TURNS = 30
_RESPONSE_META_MAX_CHARS = 4000

# history-compaction. Kept as env-readable knobs so a run can be reverted to the control
# path without rebuilding the bundle, but the defaults are the arm.
_COMPACTION_ENABLED = _get_env_bool("LOCAL_ANALYZER_COMPACTION", True)
# Once the digest reaches this many characters it FREEZES. Truncating it from the front
# would shift every token behind it -- the exact failure this arm exists to remove.
_COMPACTION_MAX_CHARS = _get_env_int("LOCAL_ANALYZER_COMPACTION_MAX_CHARS", 6000)
_COMPACTION_LINE_CHARS = _get_env_int("LOCAL_ANALYZER_COMPACTION_LINE_CHARS", 320)
_COMPACTION_HEADER = "[compacted earlier context -- durable world-model notes]"
# The prompt asks the model to prefix exactly these; they are the only part of an evicted
# turn worth keeping. Everything else eviction already discarded, so the digest is strictly
# more information than the control, never less.
_COMPACTION_KEEP_PREFIXES = (
    "World model:",
    "Goal model:",
    "Action model:",
    "Recent findings:",
    "Open questions:",
    "Plan:",
    "Cross-level notes:",
)''',
    ),
    (
        "history-compaction",
        "compaction-init",
        TOOL_AGENT,
        """        self._last_action_result: dict[str, Any] | None = None
        self._summarized_knowledge = _empty_world_model()""",
        """        self._last_action_result: dict[str, Any] | None = None
        self._summarized_knowledge = _empty_world_model()
        self._compaction_lines: list[str] = []
        self._compaction_chars = 0
        self._compaction_frozen = False""",
    ),
    (
        "history-compaction",
        "compaction-session-reset",
        TOOL_AGENT,
        """            self._last_action_result = None
            self._summarized_knowledge = _empty_world_model()""",
        """            self._last_action_result = None
            self._summarized_knowledge = _empty_world_model()
            self._compaction_lines = []
            self._compaction_chars = 0
            self._compaction_frozen = False""",
    ),
    (
        "history-compaction",
        "compaction-trim",
        TOOL_AGENT,
        '''    def _trim_messages_for_context(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        preserve_recent: int = 1,
        extra_safety_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        if not messages:
            return []
        system_message = messages[0]
        history = list(messages[1:])
        preserve_recent = max(0, preserve_recent)
        budget_tokens = max(1, self._context_budget_tokens - max(0, extra_safety_tokens))
        while history and self._estimate_request_input_tokens([system_message, *history], tools=tools) > budget_tokens:
            if not self._drop_oldest_history_block(history, preserve_recent=preserve_recent):
                break
        history = self._drop_until_first_user_message(history)
        return [system_message, *history]''',
        '''    def _take_oldest_history_block(self, history: list[dict[str, Any]], *, preserve_recent: int) -> list[dict[str, Any]]:
        """`_drop_oldest_history_block`, but it hands back what it removed.

        Identical block boundaries on purpose: compaction then absorbs exactly what
        eviction would have discarded, so the two paths stay comparable and the arm
        cannot be credited with keeping a different amount of history.
        """
        removable = len(history) - preserve_recent
        if removable <= 0:
            return []
        taken = [history.pop(0)]
        first_role = str(taken[0].get("role", "")).strip()
        if first_role in {"assistant", "tool"}:
            while history and history[0].get("role") == "tool" and len(history) > preserve_recent:
                taken.append(history.pop(0))
            return taken
        while history and history[0].get("role") == "tool" and len(history) > preserve_recent:
            taken.append(history.pop(0))
        while history and history[0].get("role") != "user" and len(history) > preserve_recent:
            taken.append(history.pop(0))
        return taken

    def _absorb_into_compaction(self, block: list[dict[str, Any]]) -> None:
        """Fold one evicted block into the append-only digest.

        Append-only is the whole mechanism: the digest may only ever grow at its end, so
        the previous turn's rendered prefix stays a prefix of this turn's and the KV cache
        behind it survives. Freezing on overflow keeps that true forever after.
        """
        if self._compaction_frozen:
            return
        for message in block:
            if str(message.get("role", "")).strip() != "assistant":
                continue
            text = _normalize_message_content(message.get("content", ""))
            kept = [
                line.strip()
                for line in text.splitlines()
                if line.strip().startswith(_COMPACTION_KEEP_PREFIXES)
            ]
            if not kept:
                continue
            line = "- " + " ".join(kept)[:_COMPACTION_LINE_CHARS]
            if self._compaction_chars + len(line) + 1 > _COMPACTION_MAX_CHARS:
                self._compaction_frozen = True
                return
            self._compaction_lines.append(line)
            self._compaction_chars += len(line) + 1

    def _compaction_pinned_message(self) -> dict[str, Any] | None:
        if not self._compaction_lines:
            return None
        return {
            "role": "user",
            "content": _COMPACTION_HEADER + "\\n" + "\\n".join(self._compaction_lines),
        }

    def _without_pinned_digest(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop a digest that survived into persistent history, so it is never doubled."""
        return [
            message
            for message in history
            if not _normalize_message_content(message.get("content", "")).startswith(_COMPACTION_HEADER)
        ]

    def _trim_messages_for_context(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        preserve_recent: int = 1,
        extra_safety_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        if not messages:
            return []
        system_message = messages[0]
        history = list(messages[1:])
        preserve_recent = max(0, preserve_recent)
        budget_tokens = max(1, self._context_budget_tokens - max(0, extra_safety_tokens))
        if not _COMPACTION_ENABLED:
            while history and self._estimate_request_input_tokens([system_message, *history], tools=tools) > budget_tokens:
                if not self._drop_oldest_history_block(history, preserve_recent=preserve_recent):
                    break
            history = self._drop_until_first_user_message(history)
            return [system_message, *history]
        history = self._without_pinned_digest(history)
        pinned = self._compaction_pinned_message()
        while history:
            candidate = [system_message, *([pinned] if pinned else []), *history]
            if self._estimate_request_input_tokens(candidate, tools=tools) <= budget_tokens:
                break
            block = self._take_oldest_history_block(history, preserve_recent=preserve_recent)
            if not block:
                break
            self._absorb_into_compaction(block)
            pinned = self._compaction_pinned_message()
        history = self._drop_until_first_user_message(history)
        if pinned:
            return [system_message, pinned, *history]
        return [system_message, *history]''',
    ),
    # -- vision-8x ---------------------------------------------------------------
    #
    # The one thing the VISTA arm actually proved. AVO v17 ran a 512x512 board image
    # and drove **prefill 84.1% -> 58.0%** -- the first time any arm has moved the
    # number that dominates our GPU cost. Six arms before it attacked decode, window
    # size, thinking budget or scheduling; none touched the 84%.
    #
    # The reason it works is a cache asymmetry measured in our own logs: a board sent
    # as an image lands in a cache hitting 93-95%, the same board as text lands in a
    # prefix cache hitting 33.7%, because the text prompt shifts every turn and
    # invalidates the prefix behind it.
    #
    # Corvid already sends an image -- this is not a new channel, it is the existing
    # one at VISTA's resolution. 4x (256x256) means one visual token spans ~8x8 cells
    # through Qwen3.8's 2x2 merger; 8x (512x512) halves that. Cost is ~256 real tokens
    # against ~64, which is nothing beside an 84% prefill bill.
    (
        "vision-8x",
        "upscale-8x",
        SETUP,
        "'MULTIMODAL_UPSCALE': '4',",
        "'MULTIMODAL_UPSCALE': '8',",
    ),
    (
        "vision-8x",
        "grid-lines",
        VISION,
        "    if scale > 1:\n"
        "        image = image.resize((cols * scale, rows * scale), Image.Resampling.NEAREST)\n",
        "    if scale > 1:\n"
        "        image = image.resize((cols * scale, rows * scale), Image.Resampling.NEAREST)\n"
        "        # One-pixel grid lines between cells, as VISTA specifies. Drawn INTO\n"
        "        # the upscaled image so the result stays exactly (cols*scale, rows*scale).\n"
        "        #\n"
        "        # By pasting solid strips -- NOT ImageDraw. v20 used ImageDraw and died\n"
        "        # on `cannot import name '_Ink' from 'PIL._typing'`, once per game: the\n"
        "        # analyzer runs with the vLLM site-packages overlay on PYTHONPATH and the\n"
        "        # Pillow it finds there cannot satisfy that import. Every render raised,\n"
        "        # every game took 0 actions, and the run was over in 12.6 seconds. `Image`\n"
        "        # alone has always worked here; nothing else may be imported.\n"
        "        #\n"
        "        # Wrapped, because an image without grid lines beats no image at all.\n"
        "        if scale >= 3:\n"
        "            try:\n"
        "                _w, _h = image.size\n"
        "                _v = Image.new('RGB', (1, _h), (128, 128, 128))\n"
        "                _hz = Image.new('RGB', (_w, 1), (128, 128, 128))\n"
        "                for _x in range(scale - 1, _w, scale):\n"
        "                    image.paste(_v, (_x, 0))\n"
        "                for _y in range(scale - 1, _h, scale):\n"
        "                    image.paste(_hz, (0, _y))\n"
        "            except Exception:\n"
        "                pass\n",
    ),
    # The vc33 failure, as an instruction. Watching that game get solved: the model
    # derived the shear mechanic in ~7 actions with a clean reversibility experiment,
    # then wrote "I'm speculating too much", noticed both of its leading goal
    # hypotheses needed exactly 3 clicks, picked one, and happened to be right. It
    # never discriminated them. goals.py records the same shape independently --
    # transition models 97.4% accurate that defined no outcome() at all.
    (
        "vision-8x",
        "goal-discrimination",
        PROMPTS,
        "    \"- Optimize for the shortest reliable sequence that advances the current goal as "
        "described by your world model. If confidence is low, program a discriminating probe and "
        "revise the world model from the result.\\n\"\n",
        "    \"- Optimize for the shortest reliable sequence that advances the current goal as "
        "described by your world model. If confidence is low, program a discriminating probe and "
        "revise the world model from the result.\\n\"\n"
        "    \"- When more than one goal would explain what you have seen, write the competing "
        "versions down with what each one predicts, then choose the action whose outcome would "
        "tell them apart. Guessing between two untested goals costs the same actions as testing "
        "them and teaches you nothing.\\n\"\n",
    ),
    (
        "batching",
        "turn-is-a-sequence",
        PROMPTS,
        "- You are called repeatedly over the course of a run. Treat each turn as one "
        "observe-plan-act cycle: re-understand the current state from the newest frame, update your "
        "working world model in Python, choose the next best action or short sequence against the "
        "goal as currently understood, execute it, and expect to re-evaluate on the next turn from "
        "the updated state.\\n",
        "- You are called repeatedly, but far fewer times than you might expect: a typical game "
        "affords only about twenty turns before its clock runs out. Treat each turn as observe, "
        "plan, then COMMIT A SEQUENCE: re-understand the state from the newest frame, update your "
        "world model in Python, then execute the longest run of actions your world model actually "
        "supports rather than only the next one. A turn that emits a single action has spent a whole "
        "turn to advance one step, and you do not have enough turns to play that way.\\n",
    ),
    (
        "batching",
        "scoring-law",
        PROMPTS,
        "- Optimize for as few in-game actions as possible while still being reliable.\\n",
        # Replaces the single most counterproductive line in the prompt. Under
        # arc_agi/scorecard.py:185-206 a level's score is capped at its weight share, so finishing
        # under the human baseline earns literally nothing extra.
        "- How you are scored: each level you complete contributes its own level number as weight, so "
        "reaching one level deeper is worth far more than finishing any earlier level quickly. "
        "Completing a level in fewer actions than a competent human would take earns you NOTHING "
        "extra -- that level's score is capped. Do not hoard actions; spend them reaching the next "
        "level.\\n"
        "- Actions spent on a level you never complete cost you nothing at all. The only actions that "
        "count against you are those on levels you do finish. So when you are deep in a level, push "
        "to complete it rather than restarting to be tidy.\\n",
    ),
    (
        "batching",
        "longest-justified-sequence",
        PROMPTS,
        "- Optimize for the shortest reliable sequence that advances the current goal as described by "
        "your world model. If confidence is low, program a discriminating probe and revise the world "
        "model from the result.\\n",
        "- Execute the longest sequence your world model actually justifies. If confidence is low, "
        "program a discriminating probe and revise the world model from the result -- but once a "
        "mechanic is understood, batch the whole plan instead of re-deriving it one action per "
        "turn.\\n",
    ),
    (
        "batching",
        "batch-aggressively",
        PROMPTS,
        "- `action(...)` accepts an ordered list of one or more actions. Once your code has selected a "
        "reliable sequence, it is often useful to batch it.\\n",
        # The safety claim is real: solver.py's step_env breaks out of the batch on run_complete,
        # game_over and level_completed, so a long batch cannot overrun a level boundary.
        "- `action(...)` accepts an ordered list. Batch aggressively: a ten-action plan costs one "
        "turn, exactly what a one-action plan costs. A long batch is not a gamble -- execution stops "
        "immediately and safely if any action reports `level_completed`, `game_over` or "
        "`run_complete`, so the remaining actions in the batch are never run past a level "
        "boundary.\\n",
    ),
    (
        "output-cap",
        "decouple-reply-reserve",
        TOOL_AGENT,
        "        self._reply_reserve_tokens = self._max_output_tokens or 512\n",
        # The one line that made capping output backfire. `_reply_reserve_tokens` feeds
        # `_context_budget_tokens` (tool_agent.py:945-947), so setting a cap of N also removed N
        # tokens from the context budget: at 2500 that was 31,744 -> 29,756, which forced history
        # trimming, changed the prompt prefix, and collapsed the vLLM prefix cache 36.1% -> 21.7%.
        # Turns/game went 22.1 -> 9.4 and levels 26 -> 13. The cap itself was never the problem.
        #
        # Pinning the reserve at 512 keeps the context budget at exactly the control's 31,744 while
        # `max_tokens` still reaches the request at tool_agent.py:1293. The reserve guards a
        # *self-imposed* 32,768 analyzer window, not the server's: vLLM runs --max-model-len 262144,
        # so a 31,744-token prompt plus an 8,000-token reply is 39,744 and nowhere near the ceiling.
        "        # Held at 512 regardless of the output cap. See tools/rebrand_corvid.py\n"
        "        # (arm `output-cap`): coupling these two is what collapsed the prefix cache.\n"
        "        self._reply_reserve_tokens = 512\n",
    ),
    (
        "time-budget",
        "time-budget-line",
        TOOL_AGENT,
        '        state_line = f"Current state: step {current_step}, level {current_level}"\n',
        # timing_payload() (solver.py:219-225) already reaches previous_step_summary via the
        # passthrough at tool_agent.py:1446-1448; it was simply never surfaced anywhere the model
        # reads. Without it the model has no idea it is on a clock.
        "        remaining_s = None\n"
        "        elapsed_s = None\n"
        "        if previous_step_summary:\n"
        "            try:\n"
        '                remaining_s = float(previous_step_summary.get("time_remaining_seconds"))\n'
        '                elapsed_s = float(previous_step_summary.get("run_elapsed_seconds"))\n'
        "            except (TypeError, ValueError):\n"
        "                remaining_s = elapsed_s = None\n"
        "        if remaining_s is not None and elapsed_s is not None and remaining_s + elapsed_s > 0:\n"
        "            share = 100.0 * remaining_s / (remaining_s + elapsed_s)\n"
        "            lines.append(\n"
        '                f"Time budget: about {remaining_s / 60:.0f} minutes left on this game\'s '
        'clock ({share:.0f}% of it remaining). "\n'
        '                "Every turn costs several minutes, so you have far fewer turns left than '
        'actions you could usefully spend. Batch accordingly."\n'
        "            )\n"
        '        state_line = f"Current state: step {current_step}, level {current_level}"\n',
    ),
    # --- L5/L6: durable memory and a stagnation supervisor -------------------------------------
    #
    # Ported from the two mechanisms NVIDIA's AVO write-up and its cited VISTA harness actually
    # describe, not from their headline. Their headline is action efficiency (6,624 vs 7,542), which
    # is worth nothing here: docs.arcprize.org/methodology caps a completed level at 1.15x the human
    # baseline and we finish ~26 levels, so that term is already saturated at zero gain.
    #
    # L5 (VISTA): GUIDE.md holds durable game rules across levels, WORKING.md is a per-level
    # scratchpad. Stock collapses both into one bag and wipes six of seven keys on game_over -- and
    # game_over auto-resets to level 1 (see _terminal_action_stop_detail), so every death makes the
    # agent re-learn what each action does from scratch.
    #
    # L6 (AVO): "a supervisor monitors the broader trajectory for stagnation or repeated
    # unproductive cycles and can redirect the main agent toward alternative strategies". We have
    # none, and our one LB-correlated metric is a 40.7% dead-action rate.
    #
    # Both are deliberately zero-cost at inference: no extra model call (turns are the binding
    # constraint and the GPU already runs 0% idle) and no context knob touched (MAX_OUTPUT feeds
    # reply_reserve_tokens feeds context_budget_tokens feeds the prefix cache -- the exact chain
    # that turned corvid_bundle_v1 into a regression). The supervisor only appends bounded text to
    # the per-turn user message, never to the system prompt.
    (
        "memory-supervisor",
        "memory-lifetime-overview",
        PROMPTS,
        "- In this environment, boards are presented as 64 x 64 color grids rendered with ARC color "
        "symbols.\\n",
        "- Memory across turns: `Action model`, `Goal model` and `Cross-level notes` are DURABLE -- "
        "they survive both a level change and a death, so put the game's RULES there: what each "
        "action does, what completes a level, what carries over between levels. `World model`, "
        "`Recent findings`, `Open questions` and `Plan` are VOLATILE -- they are cleared when the "
        "level changes or you die, so put THIS level's layout, positions and immediate intent "
        "there.\\n"
        "- Dying does not change the rules. After a death you restart at level 1 with the durable "
        "notes intact; replay what you already know instead of rediscovering it, and spend the "
        "turns you save on getting further than last time.\\n"
        "- In this environment, boards are presented as 64 x 64 color grids rendered with ARC color "
        "symbols.\\n",
    ),
    (
        "memory-supervisor",
        "supervisor-constants",
        TOOL_AGENT,
        "_RESPONSE_META_MAX_CHARS = 4000\n",
        "_RESPONSE_META_MAX_CHARS = 4000\n"
        "# Stagnation supervisor. A turn is STALE when it ends on a board this level has already been\n"
        "# in -- the same interior-masked revisit that tools/dead_action_rate.py gates on (r=-0.797 vs\n"
        "# the leaderboard). Not `board_changed`: that only catches a wall-bump (5.9% of actions in the\n"
        "# control run) and misses the loop we actually lose turns to (30.2% of turns).\n"
        "#\n"
        "# WARN/STOP were calibrated by replaying all 25 control-run trajectories: 2/4 speaks on 11.4%\n"
        "# of turns and escalates on 1.8%, concentrated on the stuck games (dc22 and sp80, both 0\n"
        "# levels, ~55% stale turns) and silent on the healthy ones (re86, 3 levels, 5% stale). Looser\n"
        "# thresholds nag constantly, and an escalation that fires every turn is worse than none.\n"
        "#\n"
        "# _MAX_CHARS bounds what gets appended to the user turn: the block is rebuilt every turn, so\n"
        "# an unbounded one could push _trim_messages_for_context into dropping history, and every trim\n"
        "# changes the prompt prefix and invalidates the vLLM prefix cache.\n"
        "_SUPERVISOR_STALE_WARN = 2\n"
        "_SUPERVISOR_STALE_STOP = 4\n"
        "_SUPERVISOR_BORDER = 3\n"
        "_SUPERVISOR_MAX_DEAD_KEYS = 8\n"
        "_SUPERVISOR_MAX_CHARS = 400\n",
    ),
    (
        "memory-supervisor",
        "durable-vs-volatile-memory",
        TOOL_AGENT,
        "    def _update_summarized_knowledge_from_step_summary(self) -> None:\n"
        "        summary = self._last_step_summary\n"
        "        if not summary:\n"
        "            return\n"
        '        if summary.get("level_transition") or summary.get("run_complete") or summary.get("game_over"):\n'
        "            for key in (\n"
        '                "world_model",\n'
        '                "goal_model",\n'
        '                "action_model",\n'
        '                "recent_findings",\n'
        '                "open_questions",\n'
        '                "current_plan",\n'
        "            ):\n"
        '                self._summarized_knowledge[key] = ""\n',
        "    # Volatile keys describe THIS level's board and are cleared when the board is replaced.\n"
        "    # Durable keys describe the game's rules, which a level change or a death does not alter,\n"
        "    # so they persist -- VISTA's GUIDE.md/WORKING.md split. Stock cleared `goal_model` and\n"
        "    # `action_model` too, which meant every death threw away what the actions do and restarted\n"
        "    # level 1 blind.\n"
        "    _VOLATILE_KNOWLEDGE_KEYS = (\n"
        '        "world_model",\n'
        '        "recent_findings",\n'
        '        "open_questions",\n'
        '        "current_plan",\n'
        "    )\n"
        "\n"
        "    def _update_summarized_knowledge_from_step_summary(self) -> None:\n"
        "        summary = self._last_step_summary\n"
        "        if not summary:\n"
        "            return\n"
        '        if summary.get("level_transition") or summary.get("run_complete") or summary.get("game_over"):\n'
        "            for key in self._VOLATILE_KNOWLEDGE_KEYS:\n"
        '                self._summarized_knowledge[key] = ""\n',
    ),
    (
        "memory-supervisor",
        "supervisor-methods",
        TOOL_AGENT,
        "    def _summarized_knowledge_lines(self) -> list[str]:\n",
        "    @staticmethod\n"
        "    def _interior_board_key(frame: Frame | None) -> int | None:\n"
        '        """Identify a board by its gameplay interior, masking the HUD/timer band.\n'
        "\n"
        "        Mirrors the border mask in tools/dead_action_rate.py so the in-run signal and the\n"
        "        offline gate are measuring the same thing. Without the mask a ticking timer bar makes\n"
        "        every board look novel and the supervisor never fires.\n"
        '        """\n'
        '        grid = getattr(frame, "grid", None)\n'
        "        if grid is None:\n"
        "            return None\n"
        "        # Built row by row rather than truth-testing `grid`, so an array-like board (which\n"
        "        # raises on `if not grid`) is handled the same as the list-of-lists Frame supplies.\n"
        "        rows = [tuple(row) for row in grid]\n"
        "        if not rows or not rows[0]:\n"
        "            return None\n"
        "        border = _SUPERVISOR_BORDER\n"
        "        if len(rows) > 2 * border and len(rows[0]) > 2 * border:\n"
        "            rows = [row[border:-border] for row in rows[border:-border]]\n"
        "        return hash(tuple(rows))\n"
        "\n"
        "    def _note_supervisor_step(\n"
        "        self, action_results: list[dict[str, Any]], frame: Frame | None\n"
        "    ) -> None:\n"
        '        """Track stagnation at turn granularity: did this turn reach anywhere new?\n'
        "\n"
        "        A level change or a death replaces the board outright, so everything we knew about\n"
        "        where we had already been stops applying and the state resets.\n"
        '        """\n'
        "        summary = self._last_step_summary\n"
        "        if summary is not None and (\n"
        '            summary.get("level_transition")\n'
        '            or summary.get("game_over")\n'
        '            or summary.get("run_complete")\n'
        "        ):\n"
        "            self._seen_board_keys = set()\n"
        "            self._stale_turns = 0\n"
        "            self._dead_action_keys = []\n"
        "            return\n"
        "\n"
        "        key = self._interior_board_key(frame)\n"
        "        if key is None:\n"
        "            return\n"
        "        if key in self._seen_board_keys:\n"
        "            self._stale_turns += 1\n"
        "            for item in action_results:\n"
        '                raw_names = item.get("executed_actions")\n'
        "                if not isinstance(raw_names, list):\n"
        "                    continue\n"
        "                for name in raw_names:\n"
        "                    text = str(name).strip()\n"
        "                    if text and text not in self._dead_action_keys:\n"
        "                        self._dead_action_keys.append(text)\n"
        "            self._dead_action_keys = self._dead_action_keys[-_SUPERVISOR_MAX_DEAD_KEYS:]\n"
        "        else:\n"
        "            self._stale_turns = 0\n"
        "            self._dead_action_keys = []\n"
        "        self._seen_board_keys.add(key)\n"
        "\n"
        "    def _supervisor_lines(self) -> list[str]:\n"
        '        """Redirect the agent out of unproductive cycles, AVO-style, with no extra model call."""\n'
        "        if self._stale_turns < _SUPERVISOR_STALE_WARN:\n"
        "            return []\n"
        "\n"
        "        lines = [\n"
        '            "SUPERVISOR:",\n'
        '            f"- The last {self._stale_turns} turns ended on a board this level has already"\n'
        '            " been in, so they bought nothing. You are in a loop; break it.",\n'
        "        ]\n"
        "        if self._stale_turns >= _SUPERVISOR_STALE_STOP:\n"
        "            lines.append(\n"
        '                "- Your world model is probably wrong, not merely under-executed. Discard the"\n'
        '                " current Plan and probe a structurally different action class: a different"\n'
        '                " action type, or MOUSE on a different class of segmentation object."\n'
        "            )\n"
        "\n"
        "        # The instruction matters more than the evidence list, so the list is what gets\n"
        "        # trimmed to fit -- never the message. An earlier cut dropped whole lines instead and\n"
        "        # silenced the supervisor outright whenever the action names ran long.\n"
        '        prefix = "- Those turns played: "\n'
        "        # The wrapper and its trailing period come out of the budget too, or the block can\n"
        "        # overrun the cap by the width of the prefix.\n"
        "        budget = _SUPERVISOR_MAX_CHARS - sum(len(line) for line in lines) - len(prefix) - 1\n"
        "        names: list[str] = []\n"
        "        for name in self._dead_action_keys:\n"
        "            if len(name) + 2 > budget:\n"
        "                break\n"
        "            names.append(name)\n"
        "            budget -= len(name) + 2\n"
        "        if names:\n"
        "            # Joined outside the f-string: a backslash inside an f-string expression only\n"
        "            # parses on Python 3.12+, and this has to run on whatever Kaggle ships.\n"
        '            played = ", ".join(names)\n'
        '            lines.append(f"{prefix}{played}.")\n'
        "        return lines\n"
        "\n"
        "    def _summarized_knowledge_lines(self) -> list[str]:\n",
    ),
    (
        "memory-supervisor",
        "supervisor-state-init",
        TOOL_AGENT,
        "        self._last_action_result: dict[str, Any] | None = None\n"
        "        self._summarized_knowledge = _empty_world_model()\n",
        "        self._last_action_result: dict[str, Any] | None = None\n"
        "        self._summarized_knowledge = _empty_world_model()\n"
        "        self._seen_board_keys: set[int] = set()\n"
        "        self._stale_turns = 0\n"
        "        self._dead_action_keys: list[str] = []\n",
    ),
    (
        "memory-supervisor",
        "supervisor-state-reset",
        TOOL_AGENT,
        "            self._last_action_result = None\n"
        "            self._summarized_knowledge = _empty_world_model()\n",
        "            self._last_action_result = None\n"
        "            self._summarized_knowledge = _empty_world_model()\n"
        "            self._seen_board_keys = set()\n"
        "            self._stale_turns = 0\n"
        "            self._dead_action_keys = []\n",
    ),
    (
        "memory-supervisor",
        "supervisor-bookkeeping",
        TOOL_AGENT,
        "            self._last_step_summary = self._summarize_step_sequence(action_results)\n"
        "            self._update_summarized_knowledge_from_step_summary()\n",
        "            self._last_step_summary = self._summarize_step_sequence(action_results)\n"
        "            self._update_summarized_knowledge_from_step_summary()\n"
        "            # Re-read the frame the turn actually ended on; the sandbox may have called\n"
        "            # action(...) several times and only the final board decides whether it was stale.\n"
        "            self._note_supervisor_step(action_results, load_runtime_state(state_path)[0])\n",
    ),
    (
        "memory-supervisor",
        "supervisor-prompt-line",
        TOOL_AGENT,
        "        lines.extend(self._summarized_knowledge_lines())\n",
        "        lines.extend(self._supervisor_lines())\n"
        "        lines.extend(self._summarized_knowledge_lines())\n",
    ),
    (
        "memory-supervisor",
        "death-reentry-line",
        TOOL_AGENT,
        '            if previous_step_summary.get("game_over"):\n'
        '                lines.append("The game is over.")\n',
        '            if previous_step_summary.get("game_over"):\n'
        "                lines.append(\n"
        '                    "The game is over and the runner is resetting you to level 1. Your Action "\n'
        '                    "model, Goal model and Cross-level notes were kept, because dying did not "\n'
        '                    "change the game\'s rules. Do not re-probe mechanics you have already "\n'
        '                    "recorded -- replay them and spend the turns you save on getting further "\n'
        '                    "than last time."\n'
        "                )\n",
    ),
    (
        "memory-supervisor",
        "memory-lifetime-labels",
        TOOL_AGENT,
        '                "If you include assistant text before a tool call, keep it short and use it to '
        "update the world model. Helpful optional prefixes are `World model:`, `Goal model:`, `Action "
        'model:`, `Recent findings:`, `Open questions:`, `Plan:`, and `Cross-level notes:`.",\n',
        '                "If you include assistant text before a tool call, keep it short and use it to '
        "update the world model. Helpful optional prefixes are `World model:`, `Goal model:`, `Action "
        'model:`, `Recent findings:`, `Open questions:`, `Plan:`, and `Cross-level notes:`.",\n'
        '                "`Action model`, `Goal model` and `Cross-level notes` survive a level change '
        "and a death, so record the game's rules there. `World model`, `Recent findings`, `Open "
        'questions` and `Plan` are cleared on both, so record this level\'s specifics there.",\n',
    ),
    # --- novelty-gate: stop a batch that has started going in circles --------------------------
    #
    # The first arm that removes WASTED actions rather than redistributing the token budget.
    # batching moved actions between turns (-6%), output-cap moved them between calls (0%), and
    # context-window traded memory for context (-42%); all three left `actions = 2.8M /
    # tokens-per-action` untouched. This leaves that identity alone too, and instead stops paying
    # for actions that buy nothing.
    #
    # Measured, not assumed -- `python tools/calibrate_prediction_gate.py` over four archived runs:
    #
    #   run                      actions   dead%   recoverable by halting
    #   corvid_rebrand_control      2270    40.7   31.1%
    #   ctxwindow_v1                1308    38.1   26.0%
    #   batching_v1                 2126    42.0   31.3%
    #   outputcap_v1                2284    41.0   32.6%
    #
    # Dead actions are not scattered singletons: they arrive in runs of mean 4.3, and the worst
    # single run in the control was 126 consecutive actions returning the board to interior states
    # it had already been in. Nothing in the harness noticed.
    #
    # Patience is 8, and the first draft had it at 3. The state machine below RESETS its streak
    # after firing, so a 126-action dead run trips it ~31 times, not once. Counting halts as "dead
    # runs longer than patience" under-reported the control by more than 2x (66 vs the 148 a replay
    # of the real frames produces), and the sweep now models the shipped semantics instead.
    #
    # With the true fire counts, at the control's 4.1 actions/turn:
    #
    #   patience   recovered   halts   net, if a halt costs a whole turn
    #          3         478     148   -129
    #          5         357      85     +8
    #          8         260      43    +84
    #         13         186      18   +112
    #
    # Whether a halt really costs a turn depends on the model: `_handle_action` returns into the
    # still-running sandbox program, exactly as the existing terminal-state `stopped_early` path
    # does, so code that loops can react with no extra LLM call -- but a turn that calls
    # `action([...])` once and prints the result just ends early. The second shape is the common
    # one, so the pessimistic column is the one to design against. 8 is positive under both
    # readings and still removes 11.5% of the action budget from only 43 interruptions, and the
    # value is concentrated in exactly the pathological streaks it keeps: the longest was 126.
    #
    # This costs ZERO model tokens either way: the interior key is computed from the grid the
    # solver already holds.
    (
        "novelty-gate",
        "novelty-gate-helpers",
        SOLVER,
        "def _grid_from_state(state: corvid.game.GameState | None)"
        " -> tuple[tuple[int, ...], ...]:\n",
        # 3 to match tools/dead_action_rate.py, which is the metric this is aimed at. HUD timers and
        # progress bars live in that band and tick on every action, so hashing through them makes
        # every board look novel and the signal vanishes.
        "_NOVELTY_BORDER = 3\n"
        "\n"
        "# Consecutive dead actions tolerated before a batch is cut short. From the sweep in\n"
        "# tools/calibrate_prediction_gate.py: the counter resets after firing, so low values\n"
        "# trip repeatedly inside one long dead run -- at 3 that is 148 interruptions on the\n"
        "# control, which costs more turns than the actions it saves. 8 stays net-positive even\n"
        "# if every halt ends its turn.\n"
        "_NOVELTY_PATIENCE = 8\n"
        "\n"
        "\n"
        "def _interior_state_key(grid: tuple[tuple[int, ...], ...]) -> tuple:\n"
        "    \"\"\"The board minus its HUD band. Two boards with the same key are the same\n"
        "    game position, however much the timer has moved on.\"\"\"\n"
        "    b = _NOVELTY_BORDER\n"
        "    if len(grid) > 2 * b and grid and len(grid[0]) > 2 * b:\n"
        "        return tuple(row[b:-b] for row in grid[b:-b])\n"
        "    return grid\n"
        "\n"
        "\n"
        "def _grid_from_state(state: corvid.game.GameState | None)"
        " -> tuple[tuple[int, ...], ...]:\n",
    ),
    (
        "novelty-gate",
        "novelty-gate-halt",
        SOLVER,
        "            executed_payloads.append(payload)\n"
        "            total_reward += float(payload.get(\"reward\", 0.0) or 0.0)\n",
        "            executed_payloads.append(payload)\n"
        "            total_reward += float(payload.get(\"reward\", 0.0) or 0.0)\n"
        "\n"
        "            # Arm `novelty-gate`. State is kept per level and lazily, so this needs no\n"
        "            # __init__ anchor and a level restart cannot inherit the previous level's set.\n"
        "            seen_by_level = getattr(self, \"_novelty_seen\", None)\n"
        "            if seen_by_level is None:\n"
        "                seen_by_level = self._novelty_seen = {}\n"
        "            seen = seen_by_level.setdefault(int(payload.get(\"level\") or 0), set())\n"
        "            key = _interior_state_key(_grid_from_state(self.game.current_state))\n"
        "            if key in seen:\n"
        "                self._novelty_dead_streak = getattr(self, \"_novelty_dead_streak\", 0) + 1\n"
        "            else:\n"
        "                self._novelty_dead_streak = 0\n"
        "            seen.add(key)\n"
        "            if self._novelty_dead_streak > _NOVELTY_PATIENCE:\n"
        "                self._novelty_dead_streak = 0\n"
        "                stop_reason = \"revisited_state\"\n"
        "                break\n",
    ),
    (
        "novelty-gate",
        "novelty-gate-explain",
        SOLVER,
        "        if stop_reason is not None:\n"
        "            final_payload[\"stop_reason\"] = stop_reason\n",
        # _compact_action_result (tool_agent.py:1442-1445) passes both keys through to the model,
        # and _describe_last_outcome (:1100-1102) puts stop_reason in the turn summary. Without the
        # detail the model just sees a batch that ended early and no reason to change plan.
        "        if stop_reason is not None:\n"
        "            final_payload[\"stop_reason\"] = stop_reason\n"
        "            if stop_reason == \"revisited_state\":\n"
        "                final_payload[\"stop_detail\"] = (\n"
        "                    \"The remaining actions were not executed: the last \"\n"
        "                    f\"{_NOVELTY_PATIENCE + 1} actions each returned the board to a \"\n"
        "                    \"position this level has already been in, ignoring HUD cells. \"\n"
        "                    \"That plan is going in circles. Re-read the board and try a \"\n"
        "                    \"different approach rather than re-issuing the same sequence.\"\n"
        "                )\n",
    ),
    # --- dead-signature: stop clicking a CLASS of object that does nothing ----------------------
    #
    # Ported from Reki, the milestone-1 2nd place (`ruichardliu/milestone1-2nd-solution`). Not
    # ported because it placed -- it did not beat us; Duck won that milestone at LB 1.21 and
    # measures 59.8% dead on our own gate against noveltygate_v1's 33.7%. Ported because it is
    # the only mechanism in the public field that attacks the same quantity `novelty-gate`
    # attacks, and attacks it from the other side.
    #
    # `novelty-gate` is REACTIVE and POSITIONAL: it counts consecutive actions that returned the
    # board to a state this level has already been in, and cuts the batch after 8. It learns
    # nothing that survives the batch, and it cannot tell you WHICH action was wasteful.
    #
    # This is PREVENTIVE and STRUCTURAL. Clicking a component yields a class signature
    # (colour, size, is_rect). If clicking that class is inert _DEADSIG_K times, every
    # component of that class is refused for the rest of the level -- so "blue 4-pixel squares do
    # nothing" is learned once and applied to all of them, including ones never clicked. That
    # generalisation is the whole point; a per-pixel memory would need 4096 probes to learn what
    # this learns in two.
    #
    # The protection rule is load-bearing and is Reki's, not an embellishment: a signature that
    # has EVER changed the board goes into the effective set and can never be suppressed
    # afterwards. Without it, a class that works only in the right game phase (a switch that is
    # inert until a door opens) gets banned permanently on two early misses. Reki's own comment
    # flags the residual risk -- identical tiles in maze/tile games can over-suppress -- which is
    # why the LLM-facing veto is separable there and why the arm is separable here.
    #
    # Costs zero model tokens: the signature comes from the grid the solver already holds. One
    # short line reaches the model per turn, and only when something is actually suppressed.
    #
    # MEASURED BEFORE SHIPPING, and the measurement says do not ship it yet. Replaying three
    # archived runs' real clicks through this exact state machine
    # (`python tools/test_dead_signature.py` reports the headline; the full sweep is in the
    # 2026-09-02 session notes):
    #
    #   run                      clicks   dead clicks   refused (K=2)   share of all actions
    #   corvid_rebrand_control      626           171              37                   1.6%
    #   motionchannel_v19           839           262              52                   2.2%
    #   batching_v1                 829           305              25                   1.2%
    #
    # Against `novelty-gate`'s 31% recoverable and its shipped 40.7% -> 33.7%. A 1-2% action
    # recovery cannot be read on a leaderboard whose noise floor is +/-0.6 (the same notebook
    # scored 2.16 and 1.57), so this would burn a GPU day to measure nothing.
    #
    # The reason is the diagnostic worth keeping: **77% of the control's dead actions are
    # movement, not clicks** (713 of 924; clicks are 626 of 2270 actions and only 33.7% of those
    # are dead). Every click-suppression mechanism, however good, is fishing in 23% of the pond.
    # Reki needs this because Reki's agent clicks badly; Corvid's does not have that failure.
    #
    # Kept, off, and correct, because the state machine is the reusable part -- point it at
    # movement and the numbers change. Do not enable it as a leaderboard play on its own.
    #
    # Composes with `novelty-gate` rather than replacing it: this prunes clicks before they are
    # spent, the gate still catches circling that has nothing to do with clicks. Run them apart
    # before running them together -- l5l6_run is the standing reminder of what a confounded arm
    # costs.
    (
        "dead-signature",
        "dead-signature-helpers",
        SOLVER,
        "def _grid_from_state(state: corvid.game.GameState | None)"
        " -> tuple[tuple[int, ...], ...]:\n",
        # Deliberately stdlib and self-contained rather than reusing
        # inference/utils/segmentation.py: that wants a colour-char map and returns contours and
        # adjacency this never looks at. Four thousand cells once per click is not worth an API
        # coupling.
        "# Inert observations of one structural class before it is refused. Reki's value.\n"
        "# 2 is deliberately twitchy: the protection rule below means a false positive is\n"
        "# undone the first time a member of the class ever does something, so the cost of\n"
        "# guessing low is one wasted click and the cost of guessing high is many.\n"
        "_DEADSIG_K = 2\n"
        "\n"
        "\n"
        "def _grid_components(\n"
        "    grid: tuple[tuple[int, ...], ...],\n"
        ") -> dict[tuple[int, int], tuple[int, int, int]]:\n"
        "    \"\"\"Map every non-background cell to its component's class signature\n"
        "    (colour, size, is_rect). Background is the most common colour, which is\n"
        "    what makes this cheap and what makes it wrong on a board with no clear ground --\n"
        "    such a board simply yields few signatures rather than bad ones.\"\"\"\n"
        "    if not grid or not grid[0]:\n"
        "        return {}\n"
        "    counts: dict[int, int] = {}\n"
        "    for row in grid:\n"
        "        for value in row:\n"
        "            counts[value] = counts.get(value, 0) + 1\n"
        "    background = max(counts, key=lambda value: counts[value])\n"
        "    height, width = len(grid), len(grid[0])\n"
        "    seen: set[tuple[int, int]] = set()\n"
        "    found: list[tuple[list[tuple[int, int]], tuple[int, int, int]]] = []\n"
        "    for row_index in range(height):\n"
        "        for col_index in range(width):\n"
        "            if grid[row_index][col_index] == background:\n"
        "                continue\n"
        "            if (row_index, col_index) in seen:\n"
        "                continue\n"
        "            colour = grid[row_index][col_index]\n"
        "            stack = [(row_index, col_index)]\n"
        "            seen.add((row_index, col_index))\n"
        "            cells: list[tuple[int, int]] = []\n"
        "            while stack:\n"
        "                cell_row, cell_col = stack.pop()\n"
        "                cells.append((cell_row, cell_col))\n"
        "                for next_row, next_col in (\n"
        "                    (cell_row + 1, cell_col),\n"
        "                    (cell_row - 1, cell_col),\n"
        "                    (cell_row, cell_col + 1),\n"
        "                    (cell_row, cell_col - 1),\n"
        "                ):\n"
        "                    if not (0 <= next_row < height and 0 <= next_col < width):\n"
        "                        continue\n"
        "                    if (next_row, next_col) in seen:\n"
        "                        continue\n"
        "                    if grid[next_row][next_col] != colour:\n"
        "                        continue\n"
        "                    seen.add((next_row, next_col))\n"
        "                    stack.append((next_row, next_col))\n"
        "            rows = [cell[0] for cell in cells]\n"
        "            cols = [cell[1] for cell in cells]\n"
        "            bbox = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)\n"
        "            found.append((cells, (colour, len(cells), int(len(cells) == bbox))))\n"
        # Reki's signature also carries a `twins` count -- how many identical components share
        # the board. Dropped, because it makes the class UNSTABLE: the twin count changes every
        # time any sibling appears or disappears, so the same object gets a different signature
        # from one frame to the next and nothing ever accumulates to K. Measured over three
        # archived runs at K=2 it costs 3-6x the refusals it should catch (control 6 vs 20,
        # motionchannel_v19 15 vs 15, batching_v1 5 vs 5 on the changed signal; 19 vs 37 on the
        # gate's own signal). Reki's own comment flags twins as the over-suppression risk; on our
        # trajectories it is an under-suppression bug instead.
        "    owners: dict[tuple[int, int], tuple[int, int, int]] = {}\n"
        "    for cells, shape in found:\n"
        "        for cell in cells:\n"
        "            owners[cell] = shape\n"
        "    return owners\n"
        "\n"
        "\n"
        "def _click_signature(\n"
        "    grid: tuple[tuple[int, ...], ...], row: int, col: int\n"
        ") -> tuple[int, int, int] | None:\n"
        "    \"\"\"Class of the component under a click, or None for background/out of bounds.\n"
        "    None means 'no opinion' everywhere below -- clicking empty ground is never\n"
        "    suppressed, because there is no class to generalise over.\"\"\"\n"
        "    if not grid or not grid[0]:\n"
        "        return None\n"
        "    if not (0 <= row < len(grid) and 0 <= col < len(grid[0])):\n"
        "        return None\n"
        "    return _grid_components(grid).get((row, col))\n"
        "\n"
        "\n"
        "def _grid_from_state(state: corvid.game.GameState | None)"
        " -> tuple[tuple[int, ...], ...]:\n",
    ),
    (
        "dead-signature",
        "dead-signature-veto",
        SOLVER,
        # Anchored on the availability check so the veto sits in the same place, and behaves the
        # same way, as the engine's own refusal: break if the batch has already done something,
        # refuse the turn if it has not. Deviating from that shape is how a batch ends up
        # returning "No action was executed." with no explanation.
        "                return self._error_payload(message)\n"
        "\n"
        "            try:\n",
        "                return self._error_payload(message)\n"
        "\n"
        "            # Arm `dead-signature`. Per level and lazy, like the novelty gate, so a\n"
        "            # level restart cannot inherit the previous level's verdicts.\n"
        "            deadsig_pre_grid = _grid_from_state(self.game.current_state)\n"
        "            deadsig_signature = None\n"
        "            if action.id == arcengine.GameAction.ACTION6:\n"
        "                deadsig_signature = _click_signature(\n"
        "                    deadsig_pre_grid,\n"
        "                    int(dict(action.data).get(\"y\", 0)),\n"
        "                    int(dict(action.data).get(\"x\", 0)),\n"
        "                )\n"
        "            deadsig_level = int(_level_number(self.game))\n"
        "            deadsig_dead = self._deadsig_state(deadsig_level)[\"dead\"]\n"
        "            if deadsig_signature is not None and deadsig_signature in deadsig_dead:\n"
        "                deadsig_suppressed.add(deadsig_signature)\n"
        "                if executed_payloads:\n"
        "                    stop_reason = \"dead_click_class\"\n"
        "                    break\n"
        "                continue\n"
        "\n"
        "            try:\n",
    ),
    (
        "dead-signature",
        "dead-signature-record",
        SOLVER,
        "            executed_payloads.append(payload)\n"
        "            total_reward += float(payload.get(\"reward\", 0.0) or 0.0)\n",
        # Placed immediately after the append and therefore BEFORE novelty-gate-halt's block,
        # which may break out of the loop. Recording the verdict for an action that was actually
        # executed must not depend on which gate fires afterwards.
        "            executed_payloads.append(payload)\n"
        "            total_reward += float(payload.get(\"reward\", 0.0) or 0.0)\n"
        "\n"
        "            # Arm `dead-signature`. A class that has ever done something is protected\n"
        "            # forever; a class that has been inert _DEADSIG_K times is refused.\n"
        "            if deadsig_signature is not None:\n"
        "                deadsig_state = self._deadsig_state(deadsig_level)\n"
        "                worked = bool(payload.get(\"board_changed\")) or bool(\n"
        "                    payload.get(\"level_completed\")\n"
        "                )\n"
        "                if worked:\n"
        "                    deadsig_state[\"effective\"].add(deadsig_signature)\n"
        "                    deadsig_state[\"counts\"].pop(deadsig_signature, None)\n"
        "                    deadsig_state[\"dead\"].discard(deadsig_signature)\n"
        "                elif deadsig_signature not in deadsig_state[\"effective\"]:\n"
        "                    seen_count = deadsig_state[\"counts\"].get(deadsig_signature, 0) + 1\n"
        "                    deadsig_state[\"counts\"][deadsig_signature] = seen_count\n"
        "                    if seen_count >= _DEADSIG_K:\n"
        "                        deadsig_state[\"dead\"].add(deadsig_signature)\n",
    ),
    (
        "dead-signature",
        "dead-signature-scaffold",
        SOLVER,
        # The per-level store and the per-batch suppression set. `executed_payloads` is the one
        # line guaranteed to sit at the top of this batch loop's scope in every arm combination,
        # which is why the initialisation hangs off it rather than off __init__.
        "        executed_payloads: list[dict[str, Any]] = []\n"
        "        total_reward = 0.0\n",
        "        executed_payloads: list[dict[str, Any]] = []\n"
        "        total_reward = 0.0\n"
        "        # Arm `dead-signature`: classes refused during THIS batch, for the model note.\n"
        "        deadsig_suppressed: set[tuple[int, int, int]] = set()\n",
    ),
    (
        "dead-signature",
        "dead-signature-store",
        SOLVER,
        "    def _execute_action(\n",
        "    def _deadsig_state(self, level: int) -> dict[str, Any]:\n"
        "        \"\"\"Arm `dead-signature`. Per-level structural click memory, created lazily so\n"
        "        this needs no __init__ anchor and cannot survive a level change.\"\"\"\n"
        "        store = getattr(self, \"_deadsig_by_level\", None)\n"
        "        if store is None:\n"
        "            store = self._deadsig_by_level = {}\n"
        "        return store.setdefault(\n"
        "            int(level), {\"counts\": {}, \"dead\": set(), \"effective\": set()}\n"
        "        )\n"
        "\n"
        "    def _execute_action(\n",
    ),
    (
        "dead-signature",
        "dead-signature-explain",
        SOLVER,
        # Same route the novelty gate uses: _compact_action_result passes stop_reason and
        # stop_detail through, and _describe_last_outcome puts them in the turn summary. A new
        # payload key would be DROPPED -- that function rebuilds from a fixed whitelist, which is
        # exactly what made motionchannel_inert_v18 a 2h12m no-op.
        "        if stop_reason is not None:\n"
        "            final_payload[\"stop_reason\"] = stop_reason\n",
        "        if deadsig_suppressed:\n"
        "            final_payload[\"dead_click_classes\"] = sorted(\n"
        "                f\"colour {signature[0]}, {signature[1]} cells\"\n"
        "                + (\", rectangular\" if signature[2] else \"\")\n"
        "                for signature in deadsig_suppressed\n"
        "            )\n"
        "        if stop_reason is not None:\n"
        "            final_payload[\"stop_reason\"] = stop_reason\n"
        "            if stop_reason == \"dead_click_class\":\n"
        "                final_payload[\"stop_detail\"] = (\n"
        "                    \"The remaining actions were not executed: the plan clicked a kind \"\n"
        "                    \"of object that has already been clicked \"\n"
        "                    f\"{_DEADSIG_K} times this level without changing the board. \"\n"
        "                    \"Clicking any object of that kind does nothing here. Try a \"\n"
        "                    \"different kind of object, or a different action entirely.\"\n"
        "                )\n",
    ),
    (
        "dead-signature",
        "dead-signature-surface",
        TOOL_AGENT,
        "        if payload.get(\"stop_reason\"):\n"
        "            compact[\"stop_reason\"] = payload.get(\"stop_reason\")\n",
        # Without this the model never sees it: the compact dict is built from a fixed key list,
        # so anything the solver adds and this does not name is silently discarded.
        "        if payload.get(\"dead_click_classes\"):\n"
        "            compact[\"dead_click_classes\"] = payload.get(\"dead_click_classes\")\n"
        "        if payload.get(\"stop_reason\"):\n"
        "            compact[\"stop_reason\"] = payload.get(\"stop_reason\")\n",
    ),
    # --- motion-channel: tell the model an object moved ----------------------------------------
    #
    # Five arms bought the model more actions and every one lost levels. This is the first that
    # tries to make an action worth more, and it comes from reading how the games are actually
    # solved (tools/replay_solution.py over the CC-BY ground-truth replays). sk48 level 1 is:
    #
    #     ACTION1   gx4 at (32,13) moved (+6,+0),  Gx8 at (22,13) moved (+12,+0)
    #     ACTION3   Rx16 at (19,42) moved (+0,-6)
    #     ACTION4   -> level 1 complete
    #
    # Different objects move different distances on the same key. That is the rule the game turns
    # on, and it is only visible if you can see objects MOVE.
    #
    # grep over this agent for moved|movement|displacement|offset returns zero hits. Worse,
    # prompts.py points the model at "cross-frame object hashes" for identity -- and _object_hash
    # is translation-invariant BY CONSTRUCTION, so a moved object has the identical hash in both
    # frames. The harness hands the model the one signal that cannot see motion, then asks it to
    # solve cross-frame object matching itself, in Python it writes each turn, inside a 60 s box.
    #
    # Ported from agent/board_view.py's track_objects (the same hash-matching bug, found and fixed
    # there, with 23 tests behind it). Costs ZERO model tokens to compute. The output is capped
    # hard: prefill is already 84% of this run's token work, and a verbose channel would fail the
    # way context-window did.
    #
    # segmentation.py is spliced verbatim into the sandbox bootstrap
    # (python_tool_sandbox.py:398), so this adds no imports beyond the hashlib already there.
    (
        "motion-channel",
        "motion-matcher",
        "src/ARC3-Inference/inference/utils/segmentation.py",
        '    return {"nodes": nodes, "adjacency_list": adjacency_list}\n',
        '    return {"nodes": nodes, "adjacency_list": adjacency_list}\n'
        "\n"
        "\n"
        "def _anchor(node):\n"
        '    """Top-left of the node\'s bounding box.\n'
        "\n"
        "    Under a pure translation every cell shifts by the same offset, so this anchor shifts\n"
        "    by exactly that offset. `boundary` holds the outer contour's corner points, whose\n"
        '    min row/col is the bounding box, so no `cells` field is needed."""\n'
        '    pts = node.get("cells") or node.get("boundary") or []\n'
        "    if not pts:\n"
        "        return (0, 0)\n"
        "    return (min(p[0] for p in pts), min(p[1] for p in pts))\n"
        "\n"
        "\n"
        "# Matching is O(prev*cur) inside one hash bucket; a board of alternating single cells\n"
        "# would put thousands of same-shape objects in one. Past this many pairs, fall back to\n"
        "# pairing in segmentation order, which is still a correct 1:1 assignment.\n"
        "_MAX_MATCH_PAIRS = 4096\n"
        "\n"
        "\n"
        "def track_objects(prev_nodes, cur_nodes):\n"
        '    """Match objects across two frames so a move is reported as a move.\n'
        "\n"
        "    Comparing SETS of shape hashes cannot work: _object_hash is translation-invariant, so\n"
        "    an object that merely moved is in both sets and reads as no change at all. Match\n"
        "    instances within a hash bucket, nearest anchor first, so an object is paired with the\n"
        '    instance of itself that moved least."""\n'
        "    prev_by, cur_by = {}, {}\n"
        "    for node in prev_nodes:\n"
        '        prev_by.setdefault(node["hash"], []).append(node)\n'
        "    for node in cur_nodes:\n"
        '        cur_by.setdefault(node["hash"], []).append(node)\n'
        "\n"
        "    moved, added, removed, still = [], [], [], 0\n"
        "    for shape, previous in prev_by.items():\n"
        "        current = cur_by.get(shape, [])\n"
        "        if not current:\n"
        "            removed.extend(previous)\n"
        "            continue\n"
        "        if len(previous) * len(current) > _MAX_MATCH_PAIRS:\n"
        "            pairs = [(i, i) for i in range(min(len(previous), len(current)))]\n"
        "        else:\n"
        "            cand = sorted(\n"
        "                (abs(_anchor(p)[0] - _anchor(c)[0]) + abs(_anchor(p)[1] - _anchor(c)[1]), i, j)\n"
        "                for i, p in enumerate(previous) for j, c in enumerate(current))\n"
        "            used_p, used_c, pairs = set(), set(), []\n"
        "            for _, i, j in cand:\n"
        "                if i in used_p or j in used_c:\n"
        "                    continue\n"
        "                used_p.add(i)\n"
        "                used_c.add(j)\n"
        "                pairs.append((i, j))\n"
        "        mp = set(i for i, _ in pairs)\n"
        "        mc = set(j for _, j in pairs)\n"
        "        for i, j in pairs:\n"
        "            (br, bc), (ar, ac) = _anchor(previous[i]), _anchor(current[j])\n"
        "            if (br, bc) == (ar, ac):\n"
        "                still += 1\n"
        "            else:\n"
        "                moved.append((previous[i], current[j], ar - br, ac - bc))\n"
        "        removed.extend(p for i, p in enumerate(previous) if i not in mp)\n"
        "        added.extend(c for j, c in enumerate(current) if j not in mc)\n"
        "    for shape, current in cur_by.items():\n"
        "        if shape not in prev_by:\n"
        "            added.extend(current)\n"
        '    return {"moved": moved, "added": added, "removed": removed, "still": still}\n'
        "\n"
        "\n"
        "def motion_text(prev_seg, cur_seg, color_chars=None, limit=6):\n"
        '    """One compact line naming what moved, appeared and vanished.\n'
        "\n"
        "    Deliberately short. Prefill is already ~84% of this run\'s token work, so a channel\n"
        "    that dumps the whole board would cost more than the reasoning it saves. The largest\n"
        "    object is dropped as background: its hash changes on any single-cell change elsewhere,\n"
        '    which would report a spurious move every turn."""\n'
        "    def _fg(seg):\n"
        '        nodes = (seg or {}).get("nodes") or []\n'
        "        if not nodes:\n"
        "            return []\n"
        '        bg = max(nodes, key=lambda n: n["pixels"])["hash"]\n'
        '        return [n for n in nodes if n["hash"] != bg]\n'
        "\n"
        "    t = track_objects(_fg(prev_seg), _fg(cur_seg))\n"
        "    parts = []\n"
        '    for before, _after, dr, dc in t["moved"][:limit]:\n'
        "        r, c = _anchor(before)\n"
        "        parts.append(\"%sx%d (%d,%d) [%+d,%+d]\"\n"
        '                     % (before["color"], before["pixels"], r, c, dr, dc))\n'
        '    if len(t["moved"]) > limit:\n'
        '        parts.append("+%d more moved" % (len(t["moved"]) - limit))\n'
        '    for label, group in (("appeared", t["added"]), ("vanished", t["removed"])):\n'
        "        if group:\n"
        '            parts.append("%s %d" % (label, len(group)))\n'
        '    return "; ".join(parts)\n',
    ),
    (
        "motion-channel",
        "motion-in-action-result",
        SOLVER,
        '            "board_changed": board_changed,\n',
        '            "board_changed": board_changed,\n'
        "            # Arm `motion-channel`: WHICH objects moved and by how much, not just whether\n"
        "            # anything changed. Both grids are already in hand here, so this costs no\n"
        "            # model tokens -- it replaces cross-frame matching the model otherwise has to\n"
        "            # write and run itself before it can start reasoning.\n"
        '            "moved": _motion_between(previous_grid, _grid_from_state(new_state)),\n',
    ),
    # Anchored on artifact_stem, NOT on _grid_from_state, because `novelty-gate-helpers` already
    # prepends its block to that same line. Two patches sharing an anchor both apply, but the
    # second one inserts between the first's inserted block and the anchor, so the first's
    # replacement text is no longer contiguous and bundle_source's exact-substring policy check
    # reports it missing from a tree that in fact contains it. Distinct anchors, distinct patches.
    (
        "motion-channel",
        "motion-helper",
        SOLVER,
        'def artifact_stem(value: str) -> str:\n'
        '    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)\n',
        'def artifact_stem(value: str) -> str:\n'
        '    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)\n'
        "\n"
        "\n"
        "def _motion_between(before, after) -> str:\n"
        '    """Compact per-object motion between two grids, or "" if nothing is comparable."""\n'
        "    try:\n"
        "        from inference.utils.segmentation import motion_text, segment_layer\n"
        "        from inference.utils.grid_utils import ARC_COLOR_CHARS as _CC\n"
        "    except Exception:\n"
        '        return ""\n'
        "    try:\n"
        "        if not before or not after or len(before) != len(after):\n"
        '            return ""\n'
        "        return motion_text(segment_layer([list(r) for r in before], _CC),\n"
        "                           segment_layer([list(r) for r in after], _CC))\n"
        "    except Exception:\n"
        '        return ""\n',
    ),
    # WITHOUT THIS PATCH THE WHOLE ARM IS INERT. `_compact_action_result` builds a NEW dict from
    # a fixed whitelist -- it is not a passthrough. `stop_reason` and `stop_detail` survive only
    # because they are listed explicitly. v18 ran 2h12m with `moved` computed in the solver and
    # silently dropped here, and came back a null repeat of the baseline (dead 34.4% vs 33.7%,
    # 26 levels vs 27) because the model never saw a single motion line.
    (
        "motion-channel",
        "motion-into-model-payload",
        TOOL_AGENT,
        '            "board_changed": bool(payload.get("board_changed")),\n'
        '            "done": bool(payload.get("done")),\n',
        '            "board_changed": bool(payload.get("board_changed")),\n'
        '            "moved": payload.get("moved") or "",\n'
        '            "done": bool(payload.get("done")),\n',
    ),
    # A batch executes several actions and `final_payload` copies only the LAST one, so without
    # this the model sees one motion line per turn no matter how many actions it committed --
    # and cannot pair an action with its effect, which is the entire point. Pair them explicitly,
    # capped, because prefill is already ~84% of token work.
    (
        "motion-channel",
        "motion-per-action-in-batch",
        SOLVER,
        '        final_payload["board_changed"] = any(\n'
        '            bool(item.get("board_changed")) for item in executed_payloads\n'
        "        )\n",
        '        final_payload["board_changed"] = any(\n'
        '            bool(item.get("board_changed")) for item in executed_payloads\n'
        "        )\n"
        "        _moves = [\n"
        '            "%s: %s" % (item.get("action_display") or item.get("action_name") or "?",\n'
        '                        item.get("moved"))\n'
        '            for item in executed_payloads if item.get("moved")\n'
        "        ]\n"
        "        if _moves:\n"
        '            final_payload["moved"] = "  |  ".join(_moves[:4]) + (\n'
        '                "  |  +%d more actions moved things" % (len(_moves) - 4)\n'
        "                if len(_moves) > 4 else \"\")\n",
    ),
    (
        "motion-channel",
        "motion-prompt-line",
        PROMPTS,
        '    "- Use `current_frame.segmentation` as your primary view of the board -- objects, '
        'colors, containment, adjacency, and cross-frame object hashes.\\n"\n',
        '    "- Use `current_frame.segmentation` as your primary view of the board -- objects, '
        'colors, containment, adjacency, and cross-frame object hashes.\\n"\n'
        '    "- `last_action_result[\'moved\']` names WHICH objects moved and by how much, as '
        '`colorXsize (row,col) [dr,dc]`. Read it before re-deriving motion yourself: object '
        'hashes are translation-invariant, so a moved object has the SAME hash in both frames '
        'and hash comparison alone cannot see movement. Different objects often move different '
        'distances on the same action -- that difference is usually the mechanic.\\n"\n',
    ),
    # --- serving-v31: the four serving flags as one package ------------------------------------
    #
    # `mtpspec_v1` ran MTP on its own and was null: decode +27%, actions -1%, and prefill nearly
    # doubled (2289 -> 4282 tok/s) with KV going 44% -> 80%. That looked like MTP simply not
    # paying. The likelier reading, now, is that it was run WITHOUT the config it needs.
    #
    # romantamrazov/arc-real-agi-solution runs the identical stack -- same
    # driessmit1/arc3-vllm-h100-wheelhouse-v3 (so vLLM 0.19.0, which settles that these flags are
    # accepted there), same Qwen3.8-27B-FP8 repack, same docker digest, same RtxPro6000 -- and
    # serves with four flags, not one. Its own version history names the increments:
    #
    #   base : --kv-cache-dtype fp8
    #   V22  : + --speculative-config mtp:3  + --async-scheduling
    #   V31  : + --no-enable-chunked-prefill      ("score delta vs V22: --no-enable-chunked-prefill only")
    #
    # We had none of the four. Chunked prefill interleaves prefill with decode, which is exactly
    # the contention our MTP run measured, and an fp8 KV cache is what buys back the headroom MTP
    # spends on draft tokens. So these are one configuration, not four independent levers, and
    # splitting them across four runs would waste three of them.
    #
    # The ladder mirrors their watchdog: V31, then V22, then bare. The bare rung is byte-identical
    # to what noveltygate_v1 served, so the floor of this arm is that draw repeated.
    # --- serving-v31 (was mtp-spec, which is the bare middle of this ladder) --------------------
    #
    # The first arm aimed at THROUGHPUT rather than at how the token budget is spent. From
    # `python tools/gpu_time_split.py`, reading vLLM's own scheduler log:
    #
    #   run                    decode tok/s   prompt tok/s   prefill% of tokens   KV%   idle
    #   noveltygate_v1                434.7         2288.9                 84.0  44.0   0.3%
    #   ctxwindow_v1                  196.6         3316.0                 94.4  85.8   0.1%
    #
    # We re-read 5.3 tokens for every one we generate, and the GPU is never idle. The published
    # figure for this exact card (RTX Pro 6000 Blackwell, Qwen3.6-27B FP8, vLLM 0.23.1, MTP=3,
    # fp8 KV cache) is 963 tok/s aggregate decode at 16 concurrent. We manage 435 at 25.
    #
    # This needs no new dataset and no second model: Qwen3.8-27B carries an in-checkpoint MTP
    # draft head. serving_reference/model.safetensors.index.json lists 22 `mtp.*` tensors, and
    # the loader already asserts the tensor key set matches it exactly, so the head is present
    # in the weights we load despite the checkpoint being a "repacked" FP8.
    #
    # Attempted, not assumed. recipes.vllm.ai gives the flag as vLLM 0.17.0+ and we pin 0.19.0,
    # but the accepted --speculative-config keys move between versions and cannot be checked
    # without the GPU. An unknown flag makes vLLM exit during argparse, so wait_for_vllm_server
    # sees a dead PID within about 5 s and the fallback is cheap -- and the fallback config is
    # byte-identical to the one noveltygate_v1 ran, so the worst case is that draw repeated.
    #
    # `--kv-cache-dtype fp8` is in the reference config too and is deliberately NOT here: KV
    # usage is 44%, so capacity is not the constraint, and it is a separate lever.
    # TARGET: setup_commands.json, NOT kaggle.py. This patch first went into kaggle.py and had
    # ZERO effect on the run -- setup_commands.json is a frozen, pre-generated copy of that
    # module's source and is what Kaggle actually executes; kaggle.py is only what generated it,
    # months ago, and is never imported there. v14's log printed the unpatched launcher and the
    # string "speculative" appeared nowhere in it. Any arm that must change RUNTIME behaviour on
    # Kaggle has to patch this file; patching kaggle.py changes only the repo copy.
    (
        "serving-v31",
        "serving-v31-flags",
        SETUP,
        "print('Starting vLLM OpenAI server:', ' '.join(cmd), flush=True)\\n"
        "    process = subprocess.Popen(cmd, env=vllm_env(), stdout=log_handle, "
        "stderr=subprocess.STDOUT, text=True)\\n"
        "    VLLM_SERVER_PID.write_text(str(process.pid), encoding='utf-8')\\n"
        "    wait_for_vllm_server()\\n",
        "serving_v31 = ['--kv-cache-dtype', 'fp8',\\n"
        "                   '--speculative-config', '{\\\"method\\\":\\\"mtp\\\","
        "\\\"num_speculative_tokens\\\":3}',\\n"
        "                   '--async-scheduling',\\n"
        "                   '--no-enable-chunked-prefill']\\n"
        "    # Ladder, mirroring romantamrazov/arc-real-agi-solution's own watchdog: their V31 is\\n"
        "    # V22 plus --no-enable-chunked-prefill, so V22 is the natural second rung and the\\n"
        "    # bare config (what noveltygate_v1 ran) is the floor.\\n"
        "    serving_v22 = serving_v31[:-1]\\n"
        "    for index, extra in enumerate((serving_v31, serving_v22, [])):\\n"
        "        if index:\\n"
        "            log_handle = VLLM_SERVER_LOG.open('w', encoding='utf-8')\\n"
        "        VLLM_SERVER_PID.unlink(missing_ok=True)\\n"
        "        full_cmd = [*cmd, *extra]\\n"
        "        print('Starting vLLM OpenAI server:', ' '.join(full_cmd), flush=True)\\n"
        "        process = subprocess.Popen(full_cmd, env=vllm_env(), stdout=log_handle, "
        "stderr=subprocess.STDOUT, text=True)\\n"
        "        VLLM_SERVER_PID.write_text(str(process.pid), encoding='utf-8')\\n"
        "        try:\\n"
        "            wait_for_vllm_server()\\n"
        "        except (RuntimeError, TimeoutError) as exc:\\n"
        "            if not extra:\\n"
        "                raise\\n"
        "            print('corvid: vLLM rejected serving rung ' + str(index) + ': ' + "
        "str(exc)[:200] + '; dropping to the next rung', flush=True)\\n"
        "            try:\\n"
        "                process.kill()\\n"
        "            except Exception:\\n"
        "                pass\\n"
        "            continue\\n"
        "        print('corvid: serving rung ' + str(index) + ' active: ' + "
        "(' '.join(extra) if extra else 'bare (noveltygate_v1 config)'), flush=True)\\n"
        "        break\\n",
    ),
    # --- reasoning-effort: stop the model thinking at `xhigh` -----------------------------------
    #
    # Qwen3.8-27B defaults to reasoning_effort `xhigh`, documented as "for complex tasks demanding
    # thorough analysis". Our stack has never set it, so every run so far has been at that default.
    # The model's own reviewers measured 22,276 reasoning tokens to produce 3,223 output tokens on
    # a trivial prompt; with reasoning off, 3,715 tokens total.
    #
    # This is now a measured conclusion, not a recipe-page one. `mtpspec_v1` raised decode 27% and
    # actions did not move -- tokens/action rose by the same 27% (1314 -> 1674). A turn is
    # time-boxed by LOCAL_ANALYZER_YIELD_SECONDS=60, so extra throughput becomes extra thinking
    # rather than earlier action. The divisor is the only thing left to move.
    #
    # It also targets the one guaranteed zero we have: wa30 finished actions=0 with a note reading
    # tokens=214312. 214k tokens, not one action -- the same analysis paralysis this archive
    # records for tr87 at 136k tokens. Less deliberation per call is the direct fix.
    #
    # vLLM takes it inside chat_template_kwargs (recipes.vllm.ai), which is the dict this function
    # already builds -- so it is one key, not a new request shape. Empty string leaves the payload
    # byte-identical to every previous run, so the arm is off by default at the env level too.
    (
        "reasoning-effort",
        "reasoning-effort-import",
        COMPAT,
        '"""Helpers for provider-specific OpenAI-compatible requests."""\n'
        "from __future__ import annotations\n"
        "\n"
        "from typing import Any\n",
        '"""Helpers for provider-specific OpenAI-compatible requests."""\n'
        "from __future__ import annotations\n"
        "\n"
        "import os\n"
        "from typing import Any\n",
    ),
    (
        "reasoning-effort",
        "reasoning-effort-payload",
        COMPAT,
        '        payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}\n',
        '        template_kwargs: dict[str, Any] = {"enable_thinking": bool(thinking)}\n'
        "        # Arm `reasoning-effort`. Qwen3.8-27B defaults to `xhigh`; unset means we inherit\n"
        "        # it. Valid values are xhigh / medium / low. Empty or unset keeps the payload\n"
        "        # exactly as every previous run sent it.\n"
        '        _effort = os.environ.get("LOCAL_ANALYZER_REASONING_EFFORT", "").strip()\n'
        "        if _effort:\n"
        '            template_kwargs["reasoning_effort"] = _effort\n'
        '        payload["chat_template_kwargs"] = template_kwargs\n',
    ),
    # --- vllm-0271: replace the serving runtime -------------------------------------------------
    #
    # NOT an added dataset -- a replaced runtime. saltb0x/arc3-vllm-wheelhouse-v0271-cu129 brings
    # vllm 0.27.1, torch 2.13.0, flashinfer 0.6.16.post3 and transformers 5.15.0, against our
    # 0.19.0 / 2.10.0 / 0.6.6 / 5.8.0. Five simultaneous jumps, none testable without the GPU.
    #
    # Why do it: the 963 tok/s decode figure for this card was measured on vLLM 0.23.1, newer than
    # ours, and `mtp-spec` depends on --speculative-config being accepted, which 0.19.0 may not do.
    #
    # Pre-flight that IS possible offline, and passed:
    #   python tools/check_wheelhouse.py <lock> saltb0x/arc3-vllm-wheelhouse-v0271-cu129
    #   199 pins, 199 wheels, 0 missing, 0 version mismatches, all cp312/abi3 + linux.
    # `--no-index` means a single unresolved pin kills the install, so that check is the difference
    # between finding out here and finding out 20 minutes into a run.
    #
    # The coupled change is `install_serving_overlay`. It DELETES whatever transformers and
    # huggingface_hub the wheelhouse installed and force-installs 5.8.0 / 1.5.0, because 5.8.0 was
    # the first release that could load Qwen3.8. The new wheelhouse already ships 5.15.0 and
    # hub 1.28.0, both newer, so the overlay would now be a downgrade under a vLLM that expects
    # the newer ones. Skipping it is required, not optional -- this is the same "check what else
    # the knob feeds" chain that made the thinking cap backfire.
    (
        "vllm-0271",
        "wheelhouse-owner",
        SETUP,
        "WHEELHOUSE_OWNER = 'driessmit1'",
        "WHEELHOUSE_OWNER = 'saltb0x'",
    ),
    (
        "vllm-0271",
        "wheelhouse-slug",
        SETUP,
        "WHEELHOUSE_SLUG = 'arc3-vllm-h100-wheelhouse-v3'",
        "WHEELHOUSE_SLUG = 'arc3-vllm-wheelhouse-v0271-cu129'",
    ),
    (
        "vllm-0271",
        "wheelhouse-stamp",
        SETUP,
        "'vllm==0.19.0 torch==2.10.0 flashinfer==0.6.6 transformers==5.8.0 "
        "huggingface-hub==1.5.0 qwen38==017b9c7",
        "'vllm==0.27.1 torch==2.13.0 flashinfer==0.6.16.post3 transformers==5.15.0 "
        "huggingface-hub==1.28.0 qwen38==017b9c7",
    ),
    (
        "vllm-0271",
        "skip-serving-overlay",
        SETUP,
        "def install_serving_overlay() -> None:\\n",
        "def install_serving_overlay() -> None:\\n"
        "    # Arm `vllm-0271`: the wheelhouse already ships transformers 5.15.0 and\\n"
        "    # huggingface_hub 1.28.0. This overlay exists to force 5.8.0 / 1.5.0 onto an older\\n"
        "    # wheelhouse for Qwen3.8 support, and running it now would DOWNGRADE both under a\\n"
        "    # vLLM that expects the newer pair. Both shipped versions are >= what it installs.\\n"
        "    print('corvid: serving overlay skipped; wheelhouse ships transformers 5.15.0', flush=True)\\n"
        "    return\\n",
    ),
    # ------------------------------------------------------------------------------------
    # `context-truth` -- stop evicting history the window has already paid for.
    #
    # Measured 2026-09-12 (tools/context_budget.py + each run's vllm-metrics-final.prom):
    #
    #     run   analyzer budget   true avg prompt   utilisation   estimate/actual
    #     v4         31,744           20,051           63.2%          1.58x
    #     v5         15,360            9,409           61.3%          1.63x
    #
    # Two different context sizes landing on the same ~62% is a multiplicative bias, not noise.
    # The cause is `_estimate_tokens`: `len(json.dumps(payload)) // 3` over the WHOLE request,
    # so every base64 image data URL is charged at ~1 token per 3 characters. A 4x-upscaled
    # 64x64 board is 256x256 px = 256 patches, ~64 tokens after 2x2 merging; its data URL is
    # kilobytes. There is one on every user turn, so the error compounds with history depth --
    # the harness trims hardest exactly when memory is worth most.
    #
    # Why this matters: it is the only variable we have a controlled measurement on. v4 -> v5
    # took surviving history from 8 assistant turns to 3 and dead-action rate went 38.9% ->
    # 60.1% with levels 35 -> 20.
    #
    # TWO patches, and they are one intervention rather than two hypotheses. Correcting the
    # estimate alone is unsafe: `_reply_reserve_tokens` defaults to 512 while the archive
    # measures a MEDIAN 3,092 generated tokens per turn, so an accurate estimator would fill
    # the prompt to 31,744 of a 32,768 `max_model_len` and leave 1,024 for generation. The
    # 1.58x overcount is currently the only thing holding the reply reserve up. Raising the
    # reserve on its own would only shrink the budget; it is the safety that makes the estimator
    # fix legal, not an independent lever.
    #
    # Net at reply_reserve=4096: prompt budget 28,160 true tokens against 20,051 today, +40%
    # history, with 4,608 tokens of generation headroom over a 3,092 median.
    (
        "context-truth",
        "context-truth-image-cost",
        TOOL_AGENT,
        "        payload: dict[str, Any] = {\"messages\": messages}\n"
        "        if tools:\n"
        "            payload[\"tools\"] = tools\n"
        "            payload[\"tool_choice\"] = _request_tool_choice(tools)\n"
        "        return _estimate_tokens(payload)\n",
        "        payload: dict[str, Any] = {\"messages\": messages}\n"
        "        if tools:\n"
        "            payload[\"tools\"] = tools\n"
        "            payload[\"tool_choice\"] = _request_tool_choice(tools)\n"
        "        return _estimate_tokens(_cost_images_realistically(payload))\n",
    ),
    (
        "context-truth",
        "context-truth-image-helper",
        TOOL_AGENT,
        "def _estimate_tokens(value: Any) -> int:\n",
        "_IMAGE_TOKEN_COST = 320\n"
        "\n"
        "\n"
        "def _cost_images_realistically(value: Any) -> Any:\n"
        "    \"\"\"Replace every image data URL with a stand-in of its true token cost.\n"
        "\n"
        "    `_estimate_tokens` is chars/3 over the serialised request, so a base64 image is\n"
        "    charged kilobytes-worth of tokens for a picture the encoder turns into ~64. That\n"
        "    single error makes the whole estimate 1.58-1.63x too high (measured on nvfp4_v4 and\n"
        "    _v5), which is why the harness delivers ~62% of the context window it thinks it is\n"
        "    filling. 320 is deliberately ~5x the nominal 4x-upscale cost, so this stays an\n"
        "    over-estimate at 8x upscale too -- the failure we cannot afford is UNDER-counting.\n"
        "    \"\"\"\n"
        "    if isinstance(value, dict):\n"
        "        out: dict[str, Any] = {}\n"
        "        for key, item in value.items():\n"
        "            if key == \"url\" and isinstance(item, str) and item.startswith(\"data:image\"):\n"
        "                out[key] = \"i\" * (_IMAGE_TOKEN_COST * 3)\n"
        "            else:\n"
        "                out[key] = _cost_images_realistically(item)\n"
        "        return out\n"
        "    if isinstance(value, list):\n"
        "        return [_cost_images_realistically(item) for item in value]\n"
        "    return value\n"
        "\n"
        "\n"
        "def _estimate_tokens(value: Any) -> int:\n",
    ),
    (
        "context-truth",
        "context-truth-reply-reserve",
        TOOL_AGENT,
        "        self._reply_reserve_tokens = self._max_output_tokens or 512\n",
        "        # Arm `context-truth`: 512 was only survivable because the token estimate ran\n"
        "        # 1.58x high and kept the real prompt near 63% of the window. With the estimate\n"
        "        # corrected, a 512 reserve would fill the prompt to 31,744 of a 32,768\n"
        "        # max_model_len and leave 1,024 tokens for a reply whose measured MEDIAN is\n"
        "        # 3,092. 4096 leaves 4,608 tokens of generation headroom at 32K.\n"
        "        self._reply_reserve_tokens = max(self._max_output_tokens or 512, 4096)\n",
    ),
    # ------------------------------------------------------------------------------------
    # `level-memory` -- stop erasing what the model learned at every level boundary.
    #
    # Measured on baseline3x_v23 (75 game-runs, novelty-gate only, FP8):
    #
    #     terminal events            92 level-ups + 44 GAME_OVERs = 136
    #     actions after a level-up   4,124 of 7,666 (54%)
    #     carried blocks with...     World model 146 / 214,  Cross-level notes 7 / 214
    #
    # Stock clears six of seven keys on every one of those events. The survivor is the one the
    # model almost never writes, so post-event play starts from an empty world model. GAME_OVER
    # is worse than a level-up: the runner auto-resets to the SAME level, and stock erases the
    # knowledge of that level at the moment the agent is about to replay it.
    #
    # TWO patches, one intervention. The first decides what survives; the second tags each
    # survivor in the prompt until the model rewrites it, so a layout change on the new level
    # reads as "re-verify" rather than as settled fact. Nothing is added to the window beyond
    # the block the model already wrote, so this does not buy context with prefill -- the trap
    # `context-window` fell into.
    #
    # Mechanism check: `tools/knowledge_carry.py` on the run's transcripts. `[carried across` is
    # the literal it counts.
    (
        "level-memory",
        "level-memory-keep",
        TOOL_AGENT,
        """    def _update_summarized_knowledge_from_step_summary(self) -> None:
        summary = self._last_step_summary
        if not summary:
            return
        if summary.get("level_transition") or summary.get("run_complete") or summary.get("game_over"):
            for key in (
                "world_model",
                "goal_model",
                "action_model",
                "recent_findings",
                "open_questions",
                "current_plan",
            ):
                self._summarized_knowledge[key] = ""
""",
        """    def _update_summarized_knowledge_from_step_summary(self) -> None:
        summary = self._last_step_summary
        if not summary:
            return
        # Arm `level-memory`. Stock cleared all six keys below on every level-up AND every
        # GAME_OVER; the one it spared, `cross_level_notes`, was written in 7 of 214 carried
        # blocks in baseline3x_v23. A level-up keeps the mechanics and drops what belonged to the
        # old layout. GAME_OVER replays the SAME level, so only the plan that just failed goes.
        if summary.get("run_complete"):
            event = ""
            cleared = ("world_model", "goal_model", "action_model",
                       "recent_findings", "open_questions", "current_plan")
        elif summary.get("level_transition"):
            event = "level-up"
            cleared = ("recent_findings", "open_questions", "current_plan")
        elif summary.get("game_over"):
            event = "GAME_OVER"
            cleared = ("current_plan",)
        else:
            return
        for key in cleared:
            self._summarized_knowledge[key] = ""
        kept = {
            key: self._summarized_knowledge.get(key, "")
            for key in ("world_model", "goal_model", "action_model", "recent_findings", "open_questions")
            if self._summarized_knowledge.get(key, "")
        }
        # Lives inside the knowledge dict so `_empty_world_model()` on a new session drops it.
        self._summarized_knowledge["_level_memory_carried"] = (
            {"event": event, "values": kept} if event and kept else {}
        )
""",
    ),
    (
        "level-memory",
        "level-memory-tag",
        TOOL_AGENT,
        """    def _summarized_knowledge_lines(self) -> list[str]:
        entries = [
            ("World model", self._summarized_knowledge.get("world_model", "")),
            ("Goal model", self._summarized_knowledge.get("goal_model", "")),
            ("Action model", self._summarized_knowledge.get("action_model", "")),
            ("Recent findings", self._summarized_knowledge.get("recent_findings", "")),
            ("Open questions", self._summarized_knowledge.get("open_questions", "")),
            ("Plan", self._summarized_knowledge.get("current_plan", "")),
            ("Cross-level notes", self._summarized_knowledge.get("cross_level_notes", "")),
        ]
        lines = [f"- {label}: {value}" for label, value in entries if value]
""",
        """    def _summarized_knowledge_lines(self) -> list[str]:
        entries = [
            ("World model", "world_model"),
            ("Goal model", "goal_model"),
            ("Action model", "action_model"),
            ("Recent findings", "recent_findings"),
            ("Open questions", "open_questions"),
            ("Plan", "current_plan"),
            ("Cross-level notes", "cross_level_notes"),
        ]
        # Arm `level-memory`: an item still identical to what survived the last level-up or
        # GAME_OVER is tagged, so the model knows it predates the current board; the tag drops as
        # soon as the model rewrites it. `[carried across` is what tools/knowledge_carry.py counts.
        carried = self._summarized_knowledge.get("_level_memory_carried") or {}
        carried_values = carried.get("values") or {}
        lines = []
        for label, key in entries:
            value = self._summarized_knowledge.get(key, "")
            if not value:
                continue
            if carried_values.get(key) == value:
                lines.append(
                    f"- {label} [carried across {carried.get('event')}; re-verify on the current board]: {value}"
                )
            else:
                lines.append(f"- {label}: {value}")
""",
    ),
    # -- analyzer-temp-03 --------------------------------------------------------
    # 2026-09-16. The Phase 3 sampling arm, and the only knob in that phase that moves one thing.
    # Stock samples the analyzer at temperature 0.6 / top_p 0.95 / top_k 20. This drops the
    # temperature to 0.3 and touches nothing else.
    #
    # TARGET: setup_commands.json, NOT configs/inference.json -- the config file is not what Kaggle
    # reads. tool_agent.py reads LOCAL_ANALYZER_TEMPERATURE at MODULE level (:145, consumed at
    # :1294), so the value must already be in the environment when the analyzer imports, which is
    # what the setup script's `setup_env` dict does. Patching kaggle.py instead would be inert, the
    # way `serving-v31` was before it was moved here.
    #
    # Mechanism check: the run's own corvid_setup_env.json records the effective env and must read
    # '0.3'; then tools/response_format_stats.py for the response shape. The named risk is that a
    # low temperature makes a thinking model loop -- watch turn_economics.py token percentiles and
    # zero-action turns, and idle_turn_rate.py against the control's 48.9%.
    (
        "analyzer-temp-03",
        "temp-03",
        SETUP,
        "'LOCAL_ANALYZER_TEMPERATURE': '0.6',",
        "'LOCAL_ANALYZER_TEMPERATURE': '0.3',",
    ),
]


_KNOWN_ARMS = {arm for arm, _, _, _, _ in ALL_PATCHES}
if not ACTIVE_ARMS <= _KNOWN_ARMS:
    raise SystemExit(f"ACTIVE_ARMS names no such arm(s): {sorted(ACTIVE_ARMS - _KNOWN_ARMS)}")

# What both this script and bundle_source.py's policy check actually apply. Filtering here rather
# than at either call site is deliberate: the two must never disagree about which levers are in the
# tree, or the policy check passes on a bundle that contains something it did not verify.
PATCHES: list[tuple[str, str, str, str]] = [
    entry[1:] for entry in ALL_PATCHES if entry[0] in ACTIVE_ARMS
]


def rebrand_text(text: str) -> str:
    """Apply the rename rules to one file's contents, leaving foreign Kaggle refs alone."""
    masked: list[str] = []

    def mask(match: re.Match[str]) -> str:
        masked.append(match.group(0))
        return f"\x00{len(masked) - 1}\x00"

    text = FOREIGN_REF.sub(mask, text)
    for old, new in SPECIFIC:
        text = text.replace(old, new)
    for old, new in GENERAL:
        text = text.replace(old, new)
    for index, original in enumerate(masked):
        text = text.replace(f"\x00{index}\x00", original)
    return text


def iter_source_files() -> list[Path]:
    files = []
    for path in sorted(STOCK.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(STOCK)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        files.append(path)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace an existing corvid-source tree")
    args = parser.parse_args()

    if not (STOCK / "taaf-kaggle-bundle.json").is_file():
        raise SystemExit(f"{STOCK} is not the stock bundle (no taaf-kaggle-bundle.json)")
    if CORVID.exists():
        if not args.force:
            raise SystemExit(f"{CORVID} already exists; pass --force to rebuild it")
        shutil.rmtree(CORVID)

    rewritten = copied = 0
    for path in iter_source_files():
        rel = path.relative_to(STOCK)
        target = CORVID / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel.as_posix() in VERBATIM:
            shutil.copy2(path, target)
            copied += 1
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, ValueError):
            shutil.copy2(path, target)
            copied += 1
            continue
        target.write_text(rebrand_text(text), encoding="utf-8", newline="")
        rewritten += 1

    for old, new in DIR_RENAMES:
        source, destination = CORVID / old, CORVID / new
        if source.is_dir():
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Windows denies a directory rename while anything still holds a handle inside it --
            # an editor, an indexer, or a stale __pycache__ from importing this tree locally
            # (tools/offline_harness_test.py does exactly that). It is transient, but when it
            # fires mid-build it leaves corvid-source half-renamed: the framework still named
            # `taaf`, which no longer imports. Retry briefly rather than exit on a broken tree.
            for attempt in range(6):
                try:
                    source.rename(destination)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise SystemExit(
                            f"could not rename {source} -> {destination} after 6 tries. "
                            "Something holds a handle inside it; close editors and remove "
                            "__pycache__ under notebooks/corvid-source, then re-run --force."
                        )
                    for cache in source.rglob("__pycache__"):
                        shutil.rmtree(cache, ignore_errors=True)
                    time.sleep(0.5 * (attempt + 1))
    for old, new in FILE_RENAMES:
        source, destination = CORVID / old, CORVID / new
        if source.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)

    (CORVID / "preamble.txt").write_text(PREAMBLE, encoding="utf-8", newline="")
    (CORVID / "git_status.txt").write_text(GIT_STATUS, encoding="utf-8", newline="")

    for name, relpath, anchor, replacement in PATCHES:
        path = CORVID / relpath
        if not path.is_file():
            raise SystemExit(f"patch {name!r}: {relpath} is not in the tree")
        text = path.read_text(encoding="utf-8")
        hits = text.count(anchor)
        if hits != 1:
            raise SystemExit(
                f"patch {name!r}: anchor matched {hits} times in {relpath}, expected exactly 1.\n"
                "Upstream probably reworded the line -- re-read it and update the anchor rather "
                "than loosening the match."
            )
        path.write_text(text.replace(anchor, replacement), encoding="utf-8", newline="")
    print(f"applied {len(PATCHES)} behavioural patch(es): "
          f"{', '.join(name for name, _, _, _ in PATCHES)}")

    leftovers = []
    for path in sorted(CORVID.rglob("*")):
        if not path.is_file() or path.suffix in SKIP_SUFFIXES:
            continue
        rel = path.relative_to(CORVID).as_posix()
        if rel in VERBATIM:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, ValueError):
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = FOREIGN_REF.sub("", line)
            if re.search(r"tufa|taaf|duck", stripped, re.IGNORECASE):
                leftovers.append(f"{rel}:{line_no}: {line.strip()[:120]}")

    print(f"rewrote {rewritten} files, copied {copied} verbatim -> {CORVID}")
    if leftovers:
        print(f"\n{len(leftovers)} un-rebranded line(s) remain:")
        for entry in leftovers[:40]:
            print("  " + entry)
        return 1
    print("no stray tufa/taaf/duck tokens outside the verbatim provenance files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
