"""Direct OpenAI-compatible tool-calling analyzer for ARC puzzle runs."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse, urlunparse

import requests

from inference.agent.action_names import to_engine_action, to_model_action
from inference.agent.prompts import (
    COMPACT_TOOL_SESSION_ADDENDUM,
    EXTRAS_PYTHON_LINES,
    EXTRAS_RUNTIME_STATE_LINES,
    FRONTIER_PROMPT_LINES,
    GAME_OVERVIEW_ADDENDUM,
    LOOP_MODE_MAX_ACTIONS,
    LOOP_MODE_MAX_CLICKS,
    LOOP_STREAK_THRESHOLD,
    MAX_ACTIONS_PER_TURN,
    MAX_CLICKS_PER_TURN,
    PREDICT_ADDENDUM,
    PYTHON_ADDENDUM,
    STRUCTURED_RUNTIME_STATE_ADDENDUM,
    MULTIMODAL_CONTEXT_ADDENDUM,
    TOOL_CALL_FORMAT_GUIDANCE,
    VISUAL_GAME_ADDENDUM,
    WORLD_MODEL_ANCHOR,
    WORLD_MODEL_CODE_LINES,
    WORLD_MODEL_GRID_REPLACEMENTS,
    WORLD_MODEL_NOTE_ADDENDUM,
    insert_after_line,
    replace_prompt_lines,
    strip_prompt_lines,
)

from inference.agent.vision_context import (
    current_grid_image_enabled,
    current_grid_image_part,
)

from inference.agent.python_tool_sandbox import run_sandboxed_python
from inference.utils.animation import describe_animation, pick_animation
from inference.agent.runtime_state import Frame, HistoryEntry, RUNTIME_STATE_FILENAME, load_runtime_state
from inference.utils.openai_compat import build_chat_payload, build_headers

log = logging.getLogger(__name__)

_LOCAL_ANALYZER_MODEL_ID = os.environ.get("LOCAL_ANALYZER_MODEL_ID", "")
_LOCAL_ANALYZER_BASE_URL = os.environ.get("LOCAL_ANALYZER_BASE_URL", "http://127.0.0.1:1234/v1")
_DEFAULT_ANALYZER_MODEL = os.environ.get(
    "INFERENCE_ANALYZER_MODEL",
    _LOCAL_ANALYZER_MODEL_ID,
)
_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    flags=re.DOTALL | re.IGNORECASE,
)
_TOOL_CALL_PARAMETER_RE = re.compile(
    r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>",
    flags=re.DOTALL | re.IGNORECASE,
)
_THINK_TAG_RE = re.compile(r"</?think>", flags=re.IGNORECASE)


def _get_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _contains_tool_call_markup(*chunks: str) -> bool:
    for chunk in chunks:
        lowered = chunk.lower()
        if "<tool_call" in lowered or "<function=" in lowered:
            return True
    return False


def _strip_tool_call_markup(text: str) -> str:
    if not text.strip():
        return ""
    stripped = _TOOL_CALL_BLOCK_RE.sub("", text)
    return stripped.strip()


def _recover_tool_calls_from_markup(*chunks: str) -> list[dict[str, Any]]:
    recovered: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for chunk in chunks:
        if not chunk.strip():
            continue
        for match in _TOOL_CALL_BLOCK_RE.finditer(chunk):
            tool_name = str(match.group(1) or "").strip()
            if not tool_name:
                continue
            raw_body = str(match.group(2) or "")
            arguments = {
                str(parameter_name).strip(): value
                for parameter_name, value in _TOOL_CALL_PARAMETER_RE.findall(raw_body)
                if str(parameter_name).strip()
            }
            cache_key = (
                tool_name,
                json.dumps(arguments, ensure_ascii=True, sort_keys=True),
            )
            if cache_key in seen:
                continue
            seen.add(cache_key)
            recovered.append(
                {
                    "id": f"markup-call-{len(recovered) + 1}",
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(arguments, ensure_ascii=True),
                    },
                }
            )
    return recovered


def _get_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


_LOCAL_ANALYZER_MAX_OUTPUT = _get_env_int("LOCAL_ANALYZER_MAX_OUTPUT", 0)
_LOCAL_ANALYZER_CONTEXT_WINDOW = _get_env_int("LOCAL_ANALYZER_CONTEXT_WINDOW", 32768)
_LOCAL_ANALYZER_TIMEOUT = _get_env_float("LOCAL_ANALYZER_TIMEOUT", 0.0)
_LOCAL_ANALYZER_TOOL_STEPS = _get_env_int("LOCAL_ANALYZER_TOOL_STEPS", 12)
_LOCAL_ANALYZER_TOOL_TIMEOUT = _get_env_int("LOCAL_ANALYZER_TOOL_TIMEOUT", 30)
_LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS = _get_env_int("LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS", 1024)
_LOCAL_ANALYZER_YIELD_SECONDS = _get_env_float("LOCAL_ANALYZER_YIELD_SECONDS", 0.0)
_LOCAL_ANALYZER_ENABLE_THINKING = _get_env_bool("LOCAL_ANALYZER_ENABLE_THINKING", True)
_LOCAL_ANALYZER_TEMPERATURE = _get_env_float("LOCAL_ANALYZER_TEMPERATURE", 0.6)
_LOCAL_ANALYZER_TOP_P = _get_env_float("LOCAL_ANALYZER_TOP_P", 0.95)
_LOCAL_ANALYZER_TOP_K = _get_env_int("LOCAL_ANALYZER_TOP_K", 20)
_LOCAL_ANALYZER_SEED = _get_env_int("LOCAL_ANALYZER_SEED", -1)
_REQUEST_SAFETY_MARGIN_TOKENS = 512
_CONTEXT_OVERFLOW_RETRY_TRIM_TOKENS = 512
_RESPONSE_META_MAX_CHARS = 4000

# Context trimming runs on hysteresis, and the reason is vLLM's prefix cache. Both windows
# below used to advance one block per turn: the request was trimmed until it *just* fit, and
# the cross-turn history kept exactly the last N assistant turns. Past the ceiling that shifts
# the retained prefix on every single turn, so the whole ~30k history region is a cache miss
# every turn. Measured on the 2026-08-01 8 h run: prefix hit rate 60.2%, prefill:decode 25.7:1,
# i.e. over 96% of the GPU's token work was re-reading context rather than generating.
#
# Trimming in chunks and then staying put keeps the prefix byte-identical for many turns.
# `_CONTEXT_TRIM_LOW_WATER` is the fraction of the budget a trim reduces the request to;
# 1.0 restores the old trim-to-just-fit behaviour exactly (the A/B control arm).
#
# Sizing: a trim frees (1-w) x budget, and each turn adds `growth` tokens, so the prefix
# survives (1-w) x budget / growth turns and the re-prefill amortises to growth / (1-w)
# tokens per turn -- against a full budget every turn at w=1. So w is a direct dial between
# context depth and prefill cost: 0.6 costs 2.5x growth per turn (~4x less prefill than
# today at the ~3k tokens/turn this agent generates) while still showing the model 60-100%
# of the window. Verified against the simulation in _test_context_trim.py.
_CONTEXT_TRIM_LOW_WATER = min(1.0, max(0.25, _get_env_float("LOCAL_ANALYZER_CONTEXT_TRIM_LOW_WATER", 0.6)))
# HIGH/LOW for the cross-turn window. LOW is the old constant, so the model never sees less
# history than it did before; the window now shifts once every HIGH-LOW turns instead of every
# turn. A larger prompt is cheap precisely because it is a cached prefix.
_PERSISTENT_HISTORY_ASSISTANT_TURNS_LOW = _get_env_int("LOCAL_ANALYZER_PERSISTENT_HISTORY_TURNS_LOW", 30)
_PERSISTENT_HISTORY_ASSISTANT_TURNS_HIGH = max(
    _PERSISTENT_HISTORY_ASSISTANT_TURNS_LOW,
    _get_env_int("LOCAL_ANALYZER_PERSISTENT_HISTORY_TURNS_HIGH", 45),
)

# Instrumentation for the two windows above. Without it the trim path is silent, and a null
# A/B result is uninterpretable: a flat vLLM prefix-cache hit rate could mean the hysteresis
# did not help, or that the run never reached the context ceiling so no trim ever ran. These
# counters separate the two, which is the whole point of running the arms at all.
#
# Cheap by construction: integer adds on a path that already estimates tokens, one extra
# estimate per actual trim (not on the common under-budget path), and one stdout line per
# `_CONTEXT_TRIM_LOG_EVERY` trims. Printed rather than logged because the offline harness
# does not configure a handler for this module's logger, and a diagnostic that might be
# filtered out is worse than none. Counters are process-wide (games share the process via
# the solver's concurrency), hence the lock.
_CONTEXT_TRIM_LOG_EVERY = _get_env_int("LOCAL_ANALYZER_CONTEXT_TRIM_LOG_EVERY", 25)
_CONTEXT_TRIM_STATS: dict[str, int] = {
    "calls": 0,             # _trim_messages_for_context invocations
    "fits": 0,              # returned untouched — still under the ceiling
    "trims": 0,             # hit the ceiling and dropped at least one block
    "blocks_dropped": 0,
    "tokens_before": 0,     # summed over trimming calls only
    "tokens_after": 0,
    "window_calls": 0,      # _persistent_history_messages invocations
    "window_cuts": 0,       # cross-turn window actually cut back to LOW
    "anchor_reinjected": 0, # trim left no user message and the board prompt was put back
    "compactions": 0,       # dropped exchanges were summarised into a note instead of deleted
}
_CONTEXT_TRIM_LOCK = threading.Lock()


def context_trim_summary(stats: dict[str, int] | None = None) -> str:
    """One greppable line describing the state of both context windows.

    `trims=0` is the result that invalidates a run: the shape never reached the ceiling,
    so the arms cannot differ and the prefix-cache numbers say nothing about hysteresis.
    """
    snapshot = dict(_CONTEXT_TRIM_STATS) if stats is None else stats
    calls = snapshot["calls"]
    trims = snapshot["trims"]
    return (
        f"taaf.ctxtrim: low_water={_CONTEXT_TRIM_LOW_WATER:.2f} "
        f"window={_PERSISTENT_HISTORY_ASSISTANT_TURNS_LOW}/{_PERSISTENT_HISTORY_ASSISTANT_TURNS_HIGH} "
        f"calls={calls} fits={snapshot['fits']} trims={trims} "
        f"trim_rate={(100.0 * trims / calls if calls else 0.0):.1f}% "
        f"blocks_dropped={snapshot['blocks_dropped']} "
        f"tokens_before_avg={(snapshot['tokens_before'] // trims if trims else 0)} "
        f"tokens_after_avg={(snapshot['tokens_after'] // trims if trims else 0)} "
        f"tokens_freed={snapshot['tokens_before'] - snapshot['tokens_after']} "
        f"window_calls={snapshot['window_calls']} window_cuts={snapshot['window_cuts']} "
        f"anchor_reinjected={snapshot['anchor_reinjected']} "
        # compactions should track trims closely. compactions=0 with trims>0 means the digest
        # never got built and we are back to plain eviction.
        f"compactions={snapshot.get('compactions', 0)}"
    )


def _note_context_trim(**deltas: int) -> None:
    with _CONTEXT_TRIM_LOCK:
        for key, value in deltas.items():
            _CONTEXT_TRIM_STATS[key] += value
        due = (
            deltas.get("trims")
            and _CONTEXT_TRIM_LOG_EVERY > 0
            and _CONTEXT_TRIM_STATS["trims"] % _CONTEXT_TRIM_LOG_EVERY == 0
        )
        snapshot = dict(_CONTEXT_TRIM_STATS) if due else None
    if snapshot is not None:
        print(context_trim_summary(snapshot), flush=True)

# Per-turn action budget (defaults live in prompts.py so the enforced cap and the cap
# stated in the prompt cannot drift apart). Scoring is (baseline/actions)**2 per level,
# so a blind multi-action probe is quadratically expensive: on a baseline-36 level, two
# 36-action sweeps cap it at 25%. Long batches are also unobservable — the model can't
# react to action k+1 without seeing the result of action k. Cap the turn and let it
# re-plan; extra analyzer turns cost tokens, not scored actions.
_MAX_ACTIONS_PER_CALL = _get_env_int("LOCAL_ANALYZER_MAX_ACTIONS_PER_TURN", MAX_ACTIONS_PER_TURN)
# Clicks are the blind-sweep vector (coordinate guessing), so they get a tighter cap
# than directional moves, where a known-good run of N steps is legitimate.
_MAX_CLICKS_PER_CALL = _get_env_int("LOCAL_ANALYZER_MAX_CLICKS_PER_TURN", MAX_CLICKS_PER_TURN)
_CLICK_ACTION_NAMES = {"MOUSE", "ACTION6", "CLICK"}

# Loop mode. The runner reports `dead_action_streak` — consecutive actions that landed on a
# board this level had already visited. A streak means the current plan is provably not
# producing new state, so the budget collapses to a single action and the model has to look
# before spending again. 47% of scored actions in the 1.15 run were such repeats.
_LOOP_STREAK_THRESHOLD = _get_env_int("LOCAL_ANALYZER_LOOP_STREAK_THRESHOLD", LOOP_STREAK_THRESHOLD)
_LOOP_MODE_MAX_ACTIONS = _get_env_int("LOCAL_ANALYZER_LOOP_MODE_MAX_ACTIONS", LOOP_MODE_MAX_ACTIONS)
_LOOP_MODE_MAX_CLICKS = _get_env_int("LOCAL_ANALYZER_LOOP_MODE_MAX_CLICKS", LOOP_MODE_MAX_CLICKS)

_PYTHON_TOOL_DESCRIPTION = (
    "Run one ephemeral Python snippet against preloaded ASCII game state. Available globals: "
    "`current_frame`, `previous_frame`, `history`, `transitions`, `last_transition`, "
    "`valid_actions`, `last_action_result`, "
    "and `action(actions)` for executing one or more real environment actions. "
    "`current_frame` and each `history[*].frame` expose only `.ascii`, `.segmentation`, `.step`, and `.level`; "
    "`history[-1].frame` is the current post-action frame, not the previous frame. "
    "For before/after diffs, compare `previous_frame` to `current_frame` or use `last_transition.before_frame` and `.after_frame`. "
    "For MOUSE, pass `row` and `col` integer fields; legacy x/y fields are rejected. "
    "The raw numeric grid is not available. Use `.segmentation` as the primary view; use `.ascii` only to read a small, specific region. "
    "Use `print(...)` for compact output or assign final data to `result`."
)

def _normalize_valid_actions(valid_actions: list[str] | None) -> list[str]:
    names: list[str] = []
    for value in valid_actions or []:
        engine_name = to_engine_action(value)
        name = to_model_action(engine_name or value)
        if name and name not in names:
            names.append(name)
    return names


def _format_valid_action_line(valid_actions: list[str] | None) -> str:
    names = _normalize_valid_actions(valid_actions)
    if not names:
        return "unknown"
    return ", ".join(names)


def _terminal_action_reason(result: dict[str, Any]) -> str | None:
    if result.get("run_complete"):
        return "run_complete"
    if result.get("game_over"):
        return "game_over"
    if result.get("level_completed"):
        return "level_completed"
    if result.get("done"):
        return "done"
    return None


def _terminal_action_stop_detail(reason: str | None) -> str:
    if reason == "run_complete":
        return "No further actions were executed because the run is already complete."
    if reason == "game_over":
        return (
            "No further actions were executed because the previous action reached GAME_OVER; "
            "the runner will auto-reset before the next analyzer turn."
        )
    if reason == "level_completed":
        return (
            "No further actions were executed because the previous action completed a level; "
            "re-ground on the new scene before acting again."
        )
    if reason == "done":
        return "No further actions were executed because the environment reported done."
    return "No further actions were executed because the previous action reached a terminal state."


def _display_action_number(action_num: int) -> int:
    return max(1, int(action_num) + 1)


def _is_click_action(action: dict[str, Any]) -> bool:
    return str(action.get("action", "")).strip().upper() in _CLICK_ACTION_NAMES


def _budget_exhausted_action_result(
    previous: dict[str, Any] | None,
    note: str,
) -> dict[str, Any]:
    """Result payload for an ``action(...)`` call refused by the turn budget."""
    prior = previous if isinstance(previous, dict) else {}
    refused = {
        "executed": False,
        "action_num": prior.get("action_num"),
        "level": prior.get("level"),
        "score": prior.get("score"),
        "reward": 0.0,
        "state": prior.get("state"),
        "valid_actions": prior.get("valid_actions", []),
        "board_changed": False,
        "done": False,
        "level_completed": False,
        "game_over": False,
        "run_complete": False,
        "executed_count": 0,
        "stopped_early": True,
        "batch_capped": True,
        "batch_cap_note": note,
        "stop_reason": "turn_action_budget_spent",
        "stop_detail": (
            "This turn's action budget is spent. Nothing was executed. Return from the "
            "snippet, read the resulting frame, and act again on the next turn."
        ),
    }
    # Carry the visited-state counters through a refusal. Nothing executed, so the loop
    # streak has not been broken — dropping it here would let a snippet whose first call
    # tripped loop mode escape back to the full budget on its next call.
    for key in ("dead_action_streak", "novel_states", "level_actions", "repeat_state"):
        if key in prior:
            refused[key] = prior[key]
    return refused


def _apply_batch_policy(
    actions: list[dict[str, Any]],
    *,
    actions_used: int,
    clicks_used: int,
    dead_action_streak: int = 0,
) -> tuple[list[dict[str, Any]], str | None]:
    """Trim an action batch to what is left of this turn's action budget.

    The budget spans the whole ``python`` snippet, not a single ``action(...)``
    call — a ``for`` loop of one-action calls is the same blind sweep as one
    long batch. Returns ``(kept, note)``; ``note`` is ``None`` when nothing was
    dropped. The batch is truncated (not filtered) so the executed actions keep
    the order the model intended.

    ``dead_action_streak`` is how many actions in a row landed on a board this level
    had already visited. Past the threshold the caps collapse to loop mode: the plan
    is demonstrably not producing new state, so the cheapest correct move is to stop
    and look rather than spend four more actions confirming it.
    """
    loop_mode = _LOOP_STREAK_THRESHOLD > 0 and dead_action_streak >= _LOOP_STREAK_THRESHOLD
    max_actions = min(_MAX_ACTIONS_PER_CALL, _LOOP_MODE_MAX_ACTIONS) if loop_mode else _MAX_ACTIONS_PER_CALL
    max_clicks = min(_MAX_CLICKS_PER_CALL, _LOOP_MODE_MAX_CLICKS) if loop_mode else _MAX_CLICKS_PER_CALL

    kept: list[dict[str, Any]] = []
    clicks = clicks_used
    limit_hit = ""
    for action in actions:
        if actions_used + len(kept) >= max_actions:
            limit_hit = f"at most {max_actions} actions per turn"
            break
        if _is_click_action(action):
            if clicks >= max_clicks:
                limit_hit = f"at most {max_clicks} clicks per turn"
                break
            clicks += 1
        kept.append(action)
    if not limit_hit:
        return actions, None
    if loop_mode:
        note = (
            f"Batch trimmed from {len(actions)} to {len(kept)} action(s): loop mode is "
            f"active ({limit_hit}) because the last {dead_action_streak} actions all landed "
            "on boards this level had already visited. Those actions bought nothing. Do not "
            "re-issue this plan — the board is either reversing your moves or gated by state "
            "you cannot see. Find what changes the reachable set before spending more."
        )
    else:
        note = (
            f"Batch trimmed from {len(actions)} to {len(kept)} action(s): {limit_hit} "
            f"(already used {actions_used} this turn, {clicks_used} of them clicks). "
            "Scoring is (baseline/actions)^2 per level, so unobserved actions are "
            "quadratically expensive — inspect the resulting frame, then act again on "
            "the next turn."
        )
    return kept, note


def _normalize_summary_text(value: Any, *, max_chars: int | None = 280) -> str:
    text = " ".join(str(value or "").split())
    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars].rstrip()}... [{omitted} chars omitted]"


def _extract_labeled_blocks(content: str, labels: list[str]) -> dict[str, str]:
    normalized_labels = {label.lower(): label for label in labels}
    targets = tuple(f"{label.lower()}:" for label in labels)
    extracted: dict[str, list[str]] = {label: [] for label in labels}
    current_label: str | None = None

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        candidate = stripped
        while candidate.startswith(("-", "*")):
            candidate = candidate[1:].lstrip()
        lowered = candidate.lower()

        matched_label: str | None = None
        inline_value = ""
        for target in targets:
            if lowered.startswith(target):
                matched_label = normalized_labels[target[:-1]]
                inline_value = candidate[len(target):].strip()
                break

        if matched_label is not None:
            current_label = matched_label
            if inline_value:
                extracted[current_label].append(inline_value)
            continue

        if current_label is not None and stripped:
            extracted[current_label].append(stripped)

    return {
        label: _normalize_summary_text("\n".join(lines).strip(), max_chars=None)
        for label, lines in extracted.items()
        if "\n".join(lines).strip()
    }


def _extract_scientist_note(content: str) -> dict[str, str]:
    if not content.strip():
        return {}
    extracted = _extract_labeled_blocks(
        content,
        [
            "World model",
            "Goal model",
            "Action model",
            "Recent findings",
            "Open questions",
            "Plan",
            "Cross-level notes",
            "Hypothesis",
            "History check",
            "Next test",
        ],
    )
    result = {
        "world_model": extracted.get("World model", ""),
        "goal_model": extracted.get("Goal model", ""),
        "action_model": extracted.get("Action model", ""),
        "recent_findings": extracted.get("Recent findings", ""),
        "open_questions": extracted.get("Open questions", ""),
        "current_plan": extracted.get("Plan", ""),
        "cross_level_notes": extracted.get("Cross-level notes", ""),
    }
    if not result["world_model"]:
        result["world_model"] = extracted.get("Hypothesis", "")
    if not result["recent_findings"]:
        result["recent_findings"] = extracted.get("History check", "")
    if not result["current_plan"]:
        result["current_plan"] = extracted.get("Next test", "")
    return result


#: Predict-then-verify. The system prompt already says "If you cannot name the specific change you
#: expect an action to produce, do not execute it" — and transcripts show it violated on
#: essentially every turn: explicit predictions run 0-4 per game against 68-356 "let me try".
#: Nothing captured the prediction, so a wrong action model was never contradicted.
#:
#: Why this and not more memory: of 16 level-1 clears in one run, ~7 were LUCKY — the agent walked
#: the novelty frontier into a win, then had to explain its own success from a trimmed context,
#: invented a causal story, and spent level 2 testing the fiction. `bp35` asserted "collect green
#: blocks by clicking" (a mechanism it never had), clicked nine, and hit GAME_OVER. Five of
#: fourteen stalled games died that way. Forcing an earned win removes the thing to confabulate.
#: The three games that predicted unprompted (ft09, re86, lp85) were the three best in the run.
_PREDICTION_ENABLED = _get_env_int("LOCAL_ANALYZER_PREDICTION", 1)
#: How often to print the running accuracy line. 0 disables the periodic line.
_PREDICTION_LOG_EVERY = _get_env_int("LOCAL_ANALYZER_PREDICTION_LOG_EVERY", 100)

#: Mirrors `solver._FRONTIER_ENABLED` (same env var, same default) so the prompt can drop the
#: lines describing `untried_here` / `dead_moves_here` when the payload will not carry them.
#: Read here rather than imported to keep the agent package independent of the framework one.
_FRONTIER_ENABLED = _get_env_int("LOCAL_ANALYZER_FRONTIER", 1)

#: Everything we added on top of the shipped system prompt that has no runtime switch of its
#: own: repeat-state coaching, the mode-discovery rule, the corrected scoring objective, and
#: the carry-over note. ~750 tokens, 13.8% of the prompt. 0 restores the shorter earlier
#: prompt, which is the only way to run a config that is actually comparable to the builds
#: from before that text existed.
_PROMPT_EXTRAS = _get_env_int("LOCAL_ANALYZER_PROMPT_EXTRAS", 1)

#: World-model-as-code: the model writes `step(grid, action)` and the sandbox's `backtest`
#: checks it against recorded history before any of it is acted on. Ships OFF (0) so the bundle
#: can be uploaded ahead of the arm that enables it, and so the config that scored 1.50 is
#: reproducible byte-for-byte from the same dataset version. Flip from notebook cell 2.
_WORLD_MODEL_CODE = _get_env_int("LOCAL_ANALYZER_WORLD_MODEL_CODE", 0)

_PREDICT_STATS: dict[str, int] = {
    "actions_scored": 0,      # first-of-batch actions we could grade
    "with_prediction": 0,     # ... of those, ones carrying a parsed prediction
    "correct": 0,
    "said_change": 0,
    "said_change_right": 0,
    "said_nochange": 0,
    "said_nochange_right": 0,
    "missing": 0,             # action taken with no prediction at all
    "unparsed": 0,            # a Predict: line we could not classify
    "unscorable": 0,          # level/shape change - no honest ground truth
}
_PREDICT_LOCK = threading.Lock()


def prediction_summary(stats: dict[str, int] | None = None) -> str:
    """One greppable line. `coverage` near zero means the contract is inert — the model is not
    writing the line at all, which is exactly how the world-model note failed."""
    snap = dict(_PREDICT_STATS) if stats is None else stats
    scored = snap["actions_scored"]
    made = snap["with_prediction"]
    pct = lambda a, b: (100.0 * a / b) if b else 0.0  # noqa: E731
    return (
        f"taaf.predict: actions_scored={scored} with_prediction={made} "
        f"coverage={pct(made, scored):.1f}% "
        f"accuracy={pct(snap['correct'], made):.1f}% "
        f"change={snap['said_change']}/{pct(snap['said_change_right'], snap['said_change']):.0f}%-right "
        f"nochange={snap['said_nochange']}/{pct(snap['said_nochange_right'], snap['said_nochange']):.0f}%-right "
        f"missing={snap['missing']} unparsed={snap['unparsed']} unscorable={snap['unscorable']}"
    )


def _note_prediction(**deltas: int) -> None:
    with _PREDICT_LOCK:
        for key, value in deltas.items():
            _PREDICT_STATS[key] += value
        due = (
            deltas.get("actions_scored")
            and _PREDICTION_LOG_EVERY > 0
            and _PREDICT_STATS["actions_scored"] % _PREDICTION_LOG_EVERY == 0
        )
        snapshot = dict(_PREDICT_STATS) if due else None
    if snapshot is not None:
        print(prediction_summary(snapshot), flush=True)


#: Labels accepted for the prediction line. `_extract_labeled_blocks` matches `<label>:` after
#: stripping leading `-`/`*`, so `**Predict:**` already works but `Prediction:` does not (the "i"
#: breaks the prefix match). Cheap tolerance for the ways a model naturally writes it.
_PREDICT_LABELS = ["Predict", "Prediction", "Predicted"]


def _parse_prediction(content: str) -> tuple[bool | None, str]:
    """Pull `Predict: REPEAT ...` / `Predict: NEW ...` out of model text.

    Returns `(expects_repeat, raw_text)`. `None` means a Predict line was present but could not be
    classified — counted separately so an unparseable format cannot masquerade as either a correct
    or an absent prediction.

    RETARGETED 2026-08-08 from CHANGE/NOCHANGE. That question was near-free: 74.9% of actions
    change the interior, the agent answered CHANGE 94% of the time, and measured accuracy was
    77.0% against a 74.9% base rate — **+2.1 points, essentially chance**. "Will this land on a
    board this level has already visited?" has a 40.6% base rate, cannot be answered by looking at
    the frontier (only 82 of 947 dead actions were re-taken moves it had flagged; the other 865
    reached a seen board by a NEW route), and a correct REPEAT prediction converts directly into a
    saved action.
    """
    if not content:
        return None, ""
    # `_extract_labeled_blocks` strips leading `-` and `*` but not `#`, so a prediction written as
    # a Python comment above the action call — the form the model actually reaches for, 132 times
    # in v20 — would not parse. Strip comment markers first; this is scoped to prediction parsing.
    content = "\n".join(line.lstrip().lstrip("#").lstrip() for line in content.splitlines())
    blocks = _extract_labeled_blocks(content, _PREDICT_LABELS)
    block = next((blocks[label] for label in _PREDICT_LABELS if blocks.get(label)), "")
    if not block:
        return None, ""
    head = block.strip().lstrip("*-#: ").upper()
    if head.startswith(("REPEAT", "SEEN", "REVISIT")):
        return True, block.strip()
    if head.startswith(("NEW", "NOVEL", "UNSEEN")):
        return False, block.strip()
    return None, block.strip()


def _actual_repeat(payload: dict[str, Any]) -> bool | None:
    """Ground truth: did this action land on a board this level had already visited?

    `repeat_state` is computed by `solver._note_visited_state` (md5 of the board with the HUD band
    masked) and spread into every action payload — nothing new is calculated here. A level
    transition is unscorable: the visited set is reset for the new scene, so "already visited"
    has no meaning across the boundary.
    """
    if payload.get("level_completed") or payload.get("run_complete"):
        return None
    value = payload.get("repeat_state")
    if value is None:
        return None
    return bool(value)


def _empty_world_model() -> dict[str, str]:
    return {
        "world_model": "",
        "goal_model": "",
        "action_model": "",
        "recent_findings": "",
        "open_questions": "",
        "current_plan": "",
        "cross_level_notes": "",
    }


def _request_tool_choice(tools: list[dict[str, Any]] | None) -> str | None:
    return "auto" if tools else None


def _trim_log_text(text: str, *, max_chars: int = _RESPONSE_META_MAX_CHARS) -> str:
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    omitted = len(stripped) - max_chars
    return f"{stripped[:max_chars].rstrip()}\n... [truncated {omitted} chars]"


def _format_model_response_meta(
    *,
    finish_reason: str,
    reasoning: str,
    content: str,
    tool_calls: list[dict[str, Any]],
    tool_call_markup_in_text: bool,
    recovered_tool_calls_from_markup: bool,
    malformed_argument_errors: list[str],
) -> str:
    lines = [
        f"finish_reason: {finish_reason or '(empty)'}",
        f"tool_call_count: {len(tool_calls)}",
        f"content_chars: {len(content)}",
        f"reasoning_chars: {len(reasoning)}",
        f"tool_call_markup_in_text: {'yes' if tool_call_markup_in_text else 'no'}",
        f"tool_calls_recovered_from_markup: {'yes' if recovered_tool_calls_from_markup else 'no'}",
    ]
    if malformed_argument_errors:
        lines.append("tool_call_argument_issues:")
        lines.extend(f"- {issue}" for issue in malformed_argument_errors)
    if tool_calls:
        lines.append("raw_tool_calls:")
        lines.append(_trim_log_text(json.dumps(tool_calls, indent=2, ensure_ascii=True)))
    return "\n".join(lines)


def _build_system_prompt(*, tool_output_tokens: int) -> str:
    """Assemble the system prompt, dropping text whose runtime is switched off.

    Every gate here mirrors a runtime flag, because a prompt that promises fields the payload
    will not contain is worse than either setting alone. With all flags at their defaults this
    returns the shipped prompt byte-for-byte; `strip_prompt_lines` only ever runs on an OFF
    path, and it raises if a fragment it was told to remove is no longer there to remove.
    """
    runtime_state = STRUCTURED_RUNTIME_STATE_ADDENDUM
    python_guidance = PYTHON_ADDENDUM
    if not _FRONTIER_ENABLED:
        runtime_state = strip_prompt_lines(runtime_state, FRONTIER_PROMPT_LINES)
    if not _PROMPT_EXTRAS:
        runtime_state = strip_prompt_lines(runtime_state, EXTRAS_RUNTIME_STATE_LINES)
        python_guidance = strip_prompt_lines(python_guidance, EXTRAS_PYTHON_LINES)
    if _WORLD_MODEL_CODE:
        # Repair the contradiction FIRST: the runtime-state block otherwise states three times
        # that there is no grid, which is what v8's world-model block lost the argument to.
        runtime_state = replace_prompt_lines(runtime_state, WORLD_MODEL_GRID_REPLACEMENTS)
        # Then splice the block in beside the loop instruction the model actually follows,
        # rather than appending it to the end of a ~4k-token prompt where v8 left it.
        python_guidance = insert_after_line(
            python_guidance, WORLD_MODEL_ANCHOR, WORLD_MODEL_CODE_LINES
        )

    prompt = "You are a coding agent solving a grid-based puzzle game."
    prompt += GAME_OVERVIEW_ADDENDUM
    prompt += runtime_state
    if current_grid_image_enabled():
        prompt += MULTIMODAL_CONTEXT_ADDENDUM
    prompt += VISUAL_GAME_ADDENDUM
    prompt += python_guidance
    prompt += COMPACT_TOOL_SESSION_ADDENDUM.format(tool_output_tokens=tool_output_tokens)
    if _PREDICTION_ENABLED:
        prompt += PREDICT_ADDENDUM
    if _PROMPT_EXTRAS:
        prompt += WORLD_MODEL_NOTE_ADDENDUM
    return prompt


@dataclass(frozen=True)
class AnalyzerModelConfig:
    provider: str
    base_url: str
    model_id: str


@dataclass(frozen=True)
class AnalyzerTurnResult:
    step_executed: bool
    retryable_failure: bool = False
    reasoning: str = ""
    yielded_control: bool = False


@dataclass(frozen=True)
class _ToolDispatchResult:
    content: str
    step_executed: bool = False


@dataclass(frozen=True)
class _AsciiFrameView:
    ascii: str
    step: int
    level: int
    shape: tuple[int, int]

    def __str__(self) -> str:
        rows, cols = self.shape
        return f"AsciiFrameView(level={self.level}, step={self.step}, shape={rows}x{cols})"

    __repr__ = __str__


@dataclass(frozen=True)
class _AsciiHistoryEntryView:
    action: str
    frame: _AsciiFrameView

    def __str__(self) -> str:
        return f"AsciiHistoryEntryView(action={self.action!r}, frame={self.frame})"

    __repr__ = __str__


def _to_ascii_frame_view(frame: Frame | None) -> _AsciiFrameView | None:
    if frame is None:
        return None
    return _AsciiFrameView(
        ascii=frame.ascii,
        step=frame.step,
        level=frame.level,
        shape=frame.shape,
    )


def _to_ascii_history_views(history_entries: list[HistoryEntry]) -> list[_AsciiHistoryEntryView]:
    views: list[_AsciiHistoryEntryView] = []
    for entry in history_entries:
        frame_view = _to_ascii_frame_view(entry.frame)
        if frame_view is None:
            continue
        views.append(_AsciiHistoryEntryView(action=entry.action, frame=frame_view))
    return views


def _ascii_frame_view_payload(frame: Frame | None) -> dict[str, Any] | None:
    view = _to_ascii_frame_view(frame)
    if view is None:
        return None
    return {
        "ascii": view.ascii,
        "step": view.step,
        "level": view.level,
        "shape": [int(view.shape[0]), int(view.shape[1])],
        "grid": [list(row) for row in frame.grid],
    }


def _ascii_history_view_payload(history_entries: list[HistoryEntry]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for entry in history_entries:
        frame_payload = _ascii_frame_view_payload(entry.frame)
        if frame_payload is None:
            continue
        payload.append({"action": entry.action, "frame": frame_payload})
    return payload


def _format_action_span(start_action_num: int | None, end_action_num: int | None) -> str | None:
    if start_action_num is None or end_action_num is None:
        return None
    if start_action_num <= 0 or end_action_num <= 0:
        return None
    if start_action_num == end_action_num:
        return f"{start_action_num}"
    return f"{start_action_num}-{end_action_num}"


#: What one board image actually costs the model, in tokens.
#:
#: The board is sent as an inline PNG data URL (`vision_context.frame_to_png_data_url`). At
#: the shipped MULTIMODAL_UPSCALE=4 a 64x64 grid renders to 256x256, which Qwen3-VL encodes
#: as (256/16)^2 / 4 = 256 vision tokens after the 2x2 patch merge.
#:
#: The base64 text is NOT what the model reads, but `_estimate_tokens` used to json.dumps the
#: whole request and bill it at 3 chars/token, so a single board was charged 802 tokens
#: (sparse) to 3695 (busy) -- measured at the shipped grid size and upscale. The trim budget
#: was therefore being spent on base64 rather than on reasoning: the 2026-08-04 run finished
#: with tokens_after_avg=14872 against a 6023-token fixed prefix, i.e. ~8.8k of "history"
#: that is only a handful of images, and `window_cuts=0` in every run ever recorded because
#: the token trimmer always bit long before the 30/45 assistant-turn window could engage.
_IMAGE_TOKEN_COST = _get_env_int("LOCAL_ANALYZER_IMAGE_TOKEN_COST", 256)


def _strip_images_for_estimate(value: Any) -> tuple[Any, int]:
    """Return `value` with image payloads removed, plus how many were removed.

    Only used for measurement -- the request actually sent is untouched.
    """
    if isinstance(value, dict):
        if value.get("type") == "image_url":
            return {"type": "image_url"}, 1
        total = 0
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            cleaned[key], found = _strip_images_for_estimate(item)
            total += found
        return cleaned, total
    if isinstance(value, list):
        total = 0
        cleaned_list: list[Any] = []
        for item in value:
            new_item, found = _strip_images_for_estimate(item)
            cleaned_list.append(new_item)
            total += found
        return cleaned_list, total
    return value, 0


#: REMOVED 2026-08-06: `_strip_history_images`.
#:
#: It replaced superseded board images in carried-forward history with a text marker, to stop
#: paying N vision encodes per turn for boards already moved past. It cut tokens and it cost us
#: 20% of our actions, because it **rewrote messages that had already been sent**: a message was
#: `text + image` at turn N and `text + marker` at turn N+1. vLLM's prefix cache matches an exact
#: token prefix, so mutating history invalidated the cache every single turn. Measured on an
#: isolated arm against an otherwise identical control: prefix cache hit **63.3% -> 35.4%**,
#: prefill work UP (2904 -> 3293 tok/s), decode DOWN (265 -> 241 tok/s), actions **1999 -> 1604**.
#:
#: THE RULE THIS BOUGHT: never rewrite a message that has already been sent. Appending is cheap —
#: the cached prefix survives. Editing in place costs a full re-prefill of everything after it,
#: which dwarfs any token saving. Re-reading context is the dominant GPU cost on this stack.
#: Any future context work (compaction included) must be append-and-drop, never edit-in-place.


#: Summarising compaction. When the request goes over budget the trimmer used to DELETE the oldest
#: exchanges outright; everything the agent had worked out in them was simply gone. OpenAI's
#: published ablation took GPT-5.6 Sol from 13.3% to 38.3% on this benchmark, model unchanged, by
#: preserving reasoning and replacing truncation with summarising compaction — the largest
#: harness-only delta anyone has reported here. Tufa list it as their own top future-work item.
#:
#: The digest is DETERMINISTIC — no extra model call. A summarisation call would cost decode
#: bandwidth, which is the binding constraint (actions track decode 1:1), and would add a failure
#: mode on the critical path. What the raw exchanges uniquely hold is the mechanical record of what
#: was tried and what it did, and that can be extracted by pattern rather than by inference.
#:
#: Notes are USER-role and live at the FRONT of history, in creation order, and are never edited.
#: Appending note N+1 after note N leaves `[system, note_1..note_N]` byte-identical, so the cached
#: prefix survives — the lesson from the image-strip regression above. Being user-role also means
#: `_drop_until_first_user_message` keeps them and they double as the user anchor.
#: Keep the level-invariant half of the carried world model across a level change or a death,
#: instead of erasing all seven fields. 0 restores the old total wipe (the A/B control arm).
#: See `_update_summarized_knowledge_from_step_summary` for why this is the lead depth change.
_KEEP_MODEL_ACROSS_LEVELS = _get_env_int("LOCAL_ANALYZER_KEEP_MODEL_ACROSS_LEVELS", 1)

_COMPACTION_ENABLED = _get_env_int("LOCAL_ANALYZER_COMPACTION", 1)
#: Bounded so the notes region cannot itself grow into the budget it exists to protect.
_COMPACTION_MAX_NOTES = _get_env_int("LOCAL_ANALYZER_COMPACTION_MAX_NOTES", 6)
_COMPACTION_MAX_ACTIONS_LISTED = _get_env_int("LOCAL_ANALYZER_COMPACTION_MAX_ACTIONS", 24)
_COMPACTION_TAG = "[compacted history]"

_ACTION_DISPLAY_RE = re.compile(r'"action_display"\s*:\s*"([^"]{1,60})"')
_REPEAT_STATE_RE = re.compile(r'"repeat_state"\s*:\s*(?:true|True)')
_LEVEL_DONE_RE = re.compile(r'"level_completed"\s*:\s*(?:true|True)')


def _is_compaction_note(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, str) and content.startswith(_COMPACTION_TAG)


def _compaction_digest(dropped: list[dict[str, Any]], *, index: int = 0) -> dict[str, Any] | None:
    """Summarise exchanges about to be evicted into one user-role note.

    Extraction is by regex over the serialised messages rather than by parsing a known schema:
    tool payloads here are whatever the python sandbox returned, so a defensive scan degrades to
    "N exchanges dropped" instead of raising on an unexpected shape.
    """
    if not dropped:
        return None
    actions: list[str] = []
    repeats = 0
    levels = 0
    exchanges = 0
    carried: list[str] = []
    for message in dropped:
        if _is_compaction_note(message):
            # An older note is being evicted by the cap: fold its text forward so the chain of
            # what happened is not broken, rather than silently losing the oldest history twice.
            carried.append(str(message.get("content", ""))[len(_COMPACTION_TAG):].strip())
            continue
        exchanges += 1
        # Scan the raw content, NOT json.dumps(message): tool payloads are already JSON strings,
        # so re-encoding escapes every quote and the patterns below stop matching.
        content = message.get("content")
        if isinstance(content, str):
            blob = content
        else:
            try:
                blob = json.dumps(content, ensure_ascii=True, default=str)
            except (TypeError, ValueError):
                blob = str(content)
        actions.extend(_ACTION_DISPLAY_RE.findall(blob))
        repeats += len(_REPEAT_STATE_RE.findall(blob))
        levels += len(_LEVEL_DONE_RE.findall(blob))

    # The monotonic index gives each note a stable identity. Without it every note begins with the
    # same text, so nothing downstream — including the prefix-mutation guard in the tests — can
    # tell note #3 from note #4, and a rewritten note would be indistinguishable from a new one.
    parts = [
        f"{_COMPACTION_TAG} #{index} — {exchanges} earlier message(s) were summarised away "
        "to stay inside the context budget."
    ]
    if actions:
        shown = actions[:_COMPACTION_MAX_ACTIONS_LISTED]
        suffix = "" if len(actions) <= len(shown) else f" (first {len(shown)} of {len(actions)})"
        parts.append(f"Actions taken in them{suffix}: {', '.join(shown)}.")
        if repeats:
            parts.append(
                f"{repeats} of those returned repeat_state, i.e. landed on a board this level had "
                "already visited and bought nothing."
            )
        if levels:
            parts.append(f"{levels} completed a level.")
    else:
        parts.append("They contained no executed actions (inspection only).")
    parts.append(
        "Treat this as history you cannot re-read: the authoritative current facts are the board "
        "in front of you, the world-model block, and last_action_result's novelty frontier."
    )
    if carried:
        parts.append("Earlier still: " + " ".join(carried))
    return {"role": "user", "content": " ".join(parts)}


def _estimate_tokens(value: Any) -> int:
    stripped, image_count = _strip_images_for_estimate(value)
    try:
        rendered = json.dumps(stripped, ensure_ascii=True, sort_keys=True, default=str)
    except TypeError:
        rendered = str(stripped)
    return max(1, (len(rendered) + 2) // 3 + image_count * _IMAGE_TOKEN_COST)


def _host_accessible_base_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    hostname = (parsed.hostname or "").strip().lower()
    if hostname != "host.docker.internal":
        return base_url
    netloc = "127.0.0.1"
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    return urlunparse(parsed._replace(netloc=netloc))


def _resolve_analyzer_model(model: str) -> AnalyzerModelConfig:
    requested = (model or "").strip()
    lowered = requested.lower()
    if lowered in {"local", "local-qwen", "qwen-local", "qwen"}:
        configured_base_url = os.environ.get("LOCAL_ANALYZER_BASE_URL", _LOCAL_ANALYZER_BASE_URL).strip()
        if not configured_base_url:
            raise ValueError("LOCAL_ANALYZER_BASE_URL must be set for the local analyzer preset.")

        provider = os.environ.get("LOCAL_ANALYZER_PROVIDER", os.environ.get("OPENAI_PROVIDER", "vllm")).strip().lower()
        if not provider:
            provider = "vllm"
        model_id = os.environ.get("LOCAL_ANALYZER_MODEL_ID", "").strip() or _LOCAL_ANALYZER_MODEL_ID.strip()
        if not model_id:
            raise ValueError("LOCAL_ANALYZER_MODEL_ID must be set for the local analyzer preset.")
        return AnalyzerModelConfig(
            provider=provider,
            base_url=_host_accessible_base_url(configured_base_url),
            model_id=model_id,
        )

    if not requested:
        requested = _LOCAL_ANALYZER_MODEL_ID.strip()
    if not requested:
        raise ValueError(
            "Analyzer model id is required. Set analyzer.model_id in config, pass --model, "
            "or set LOCAL_ANALYZER_MODEL_ID / INFERENCE_ANALYZER_MODEL."
        )

    provider = os.environ.get("OPENAI_PROVIDER", os.environ.get("LOCAL_ANALYZER_PROVIDER", "vllm")).strip().lower()
    if not provider:
        provider = "vllm"
    base_url = _host_accessible_base_url(
        os.environ.get("OPENAI_BASE_URL", os.environ.get("LOCAL_ANALYZER_BASE_URL", _LOCAL_ANALYZER_BASE_URL)).strip()
    )
    if not base_url:
        raise ValueError("OPENAI_BASE_URL or LOCAL_ANALYZER_BASE_URL must be set for direct model ids.")
    return AnalyzerModelConfig(provider=provider, base_url=base_url, model_id=requested)


def _append_transcript_section(log_path: Path, label: str, content: str) -> None:
    rendered_content = content.strip()
    if not rendered_content:
        return
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{label}]\n")
        f.write(rendered_content)
        f.write("\n\n")


def _render_transcript_section(label: str, content: str) -> str:
    rendered_content = content.strip()
    if not rendered_content:
        return ""
    return f"[{label}]\n{rendered_content}\n\n"


def _json_like_payload(value: Any) -> Any | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        return json.loads(stripped)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def _render_scalar_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True)


def _render_human_readable_lines(value: Any, *, indent: int = 0) -> list[str]:
    prefix = " " * indent
    if isinstance(value, dict):
        if not value:
            return [f"{prefix}{{}}"]
        lines: list[str] = []
        for key, item in value.items():
            key_text = str(key)
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}{key_text}:")
                lines.extend(_render_human_readable_lines(item, indent=indent + 2))
                continue
            if isinstance(item, str) and "\n" in item:
                multiline = item.splitlines() or [""]
                lines.append(f"{prefix}{key_text}: |")
                lines.extend(f"{prefix}  {line}" for line in multiline)
                continue
            lines.append(f"{prefix}{key_text}: {_render_scalar_value(item)}")
        return lines
    if isinstance(value, list):
        if not value:
            return [f"{prefix}[]"]
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}-")
                lines.extend(_render_human_readable_lines(item, indent=indent + 2))
                continue
            if isinstance(item, str) and "\n" in item:
                multiline = item.splitlines() or [""]
                lines.append(f"{prefix}- |")
                lines.extend(f"{prefix}  {line}" for line in multiline)
                continue
            lines.append(f"{prefix}- {_render_scalar_value(item)}")
        return lines
    if isinstance(value, str):
        if "\n" in value:
            multiline = value.splitlines() or [""]
            return [f"{prefix}|", *(f"{prefix}  {line}" for line in multiline)]
        return [f"{prefix}{value}"]
    return [f"{prefix}{_render_scalar_value(value)}"]


def _render_human_readable_value(value: Any) -> str:
    return "\n".join(_render_human_readable_lines(value))


def _render_jsonish_text(value: Any) -> str:
    parsed = _json_like_payload(value)
    if parsed is not None:
        return _render_human_readable_value(parsed)
    return _normalize_message_content(value) if not isinstance(value, str) else value.strip()


def _render_tool_parameter_text(value: Any) -> str:
    if isinstance(value, str):
        return value.rstrip("\n")
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, ensure_ascii=True)
    return str(value)


def _normalize_tool_call_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return json.loads(json.dumps(arguments))
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            return {}
        if stripped.startswith("<tool_call>"):
            recovered_tool_calls = _recover_tool_calls_from_markup(stripped)
            if recovered_tool_calls:
                recovered_arguments = recovered_tool_calls[0].get("function", {}).get("arguments", "{}")
                return json.loads(str(recovered_arguments))
            return {}
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("tool call arguments must decode to a JSON object")
    raise ValueError("tool call arguments must be a JSON object or JSON object string")


def _render_tool_call_markup(tool_name: str, arguments: Any) -> str:
    name = str(tool_name or "").strip()
    if not name:
        return ""
    try:
        parsed_arguments = _normalize_tool_call_arguments(arguments)
    except (TypeError, ValueError, json.JSONDecodeError):
        return ""

    lines = ["<tool_call>", f"<function={name}>"]
    for parameter_name, parameter_value in parsed_arguments.items():
        lines.append(f"<parameter={parameter_name}>")
        rendered_value = _render_tool_parameter_text(parameter_value)
        if rendered_value:
            lines.extend(rendered_value.splitlines())
        lines.append("</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def _render_tool_result_display(content: Any) -> str:
    parsed = _json_like_payload(content) if isinstance(content, str) else (content if isinstance(content, dict) else None)
    if isinstance(parsed, dict):
        stdout = str(parsed.get("stdout", "") or "").rstrip("\n")
        error = str(parsed.get("error", "") or "").rstrip("\n")
        result = parsed.get("result")
        has_result = result not in (None, "", [], {})
        if stdout and not error and not has_result:
            return stdout

        blocks: list[str] = []
        if stdout:
            blocks.append(stdout)
        if has_result:
            rendered_result = _render_human_readable_value(result)
            if stdout:
                blocks.append(f"result:\n{rendered_result}")
            else:
                blocks.append(rendered_result)
        if error:
            if stdout or has_result:
                blocks.append(f"error:\n{error}")
            else:
                blocks.append(error)
        if blocks:
            return "\n\n".join(block for block in blocks if block.strip())

    return _render_jsonish_text(content)


def _resolve_run_artifact_location(state_path: Path) -> tuple[Path, str | None]:
    parent = state_path.parent
    if parent.name == "artifacts" and parent.parent != parent:
        run_root = parent.parent
        runtime_state_files = list(parent.glob(f"*_{RUNTIME_STATE_FILENAME}"))
        if len(runtime_state_files) <= 1:
            return run_root, None
        runtime_state_stem = Path(RUNTIME_STATE_FILENAME).stem
        suffix = f"_{runtime_state_stem}"
        state_stem = state_path.stem
        game_stem = state_stem[:-len(suffix)] if state_stem.endswith(suffix) else state_stem
        return run_root, game_stem
    return parent, None


def _resolve_named_run_artifact(
    state_path: Path,
    *,
    default_name: str,
    per_game_suffix: str,
    directory_name: str | None = None,
) -> Path:
    run_root, game_stem = _resolve_run_artifact_location(state_path)
    output_root = run_root / directory_name if directory_name else run_root
    if game_stem:
        return output_root / f"{game_stem}{per_game_suffix}"
    return output_root / default_name


def _render_prompt_log_message(message: dict[str, Any]) -> str:
    role = str(message.get("role", "")).strip().upper() or "UNKNOWN"
    header = f"[{role}]"
    tool_call_id = str(message.get("tool_call_id", "")).strip()
    if role == "TOOL" and tool_call_id:
        header = f"[TOOL RESULT: {tool_call_id}]"
    blocks = [header]

    content = _normalize_message_content(message.get("content", ""))
    if content:
        blocks.append(_render_tool_result_display(content) if role == "TOOL" else content)

    reasoning = _extract_reasoning_text(message)
    if reasoning:
        blocks.append("[REASONING]")
        blocks.append(reasoning)

    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        for tool_call in tool_calls:
            function = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
            name = str(function.get("name", "")).strip() or "unknown"
            blocks.append(f"[ASSISTANT TOOL CALL: {name}]")
            tool_call_id = str(tool_call.get("id", "")).strip()
            if tool_call_id:
                blocks.append(f"id: {tool_call_id}")
            rendered_tool_call = _render_tool_call_markup(name, function.get("arguments", "{}"))
            if rendered_tool_call:
                blocks.append(rendered_tool_call)
            else:
                raw_arguments = function.get("arguments", "{}")
                try:
                    parsed_arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
                    rendered_arguments = json.dumps(parsed_arguments, indent=2, ensure_ascii=True)
                except (TypeError, ValueError, json.JSONDecodeError):
                    rendered_arguments = str(raw_arguments)
                blocks.append("arguments:")
                blocks.append(rendered_arguments if rendered_arguments.strip() else "{}")

    return "\n".join(blocks)


def _resolve_prompt_log_path(state_path: Path) -> Path:
    return _resolve_named_run_artifact(
        state_path,
        default_name="prompt.log",
        per_game_suffix=".log",
        directory_name="prompts",
    )


def _resolve_request_log_path(state_path: Path) -> Path:
    return _resolve_named_run_artifact(
        state_path,
        default_name="requests.jsonl",
        per_game_suffix="_requests.jsonl",
    )


def _append_request_snapshot(
    log_path: Path,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    event: str | None = None,
    tool_choice: str | None = None,
    finish_reason: str | None = None,
    analysis_step: int | None = None,
    action: int | None = None,
    request_index_within_turn: int | None = None,
) -> None:
    payload = {
        "messages": messages,
        "tools": tools or [],
    }
    if event:
        payload["event"] = event
    if tool_choice:
        payload["tool_choice"] = tool_choice
    if finish_reason is not None:
        payload["finish_reason"] = str(finish_reason)
    if analysis_step is not None:
        payload["analysis_step"] = analysis_step
    if action is not None:
        payload["action"] = action
    if request_index_within_turn is not None:
        payload["request_index_within_turn"] = request_index_within_turn
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                payload,
                ensure_ascii=True,
            )
        )
        f.write("\n")


def _write_prompt_log_snapshot(
    log_path: Path,
    *,
    model_id: str,
    base_url: str,
    display_action_num: int,
    analysis_step: int | None,
    request_index: int,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: str | None,
    transcript: str,
) -> None:
    rendered_messages = "\n\n".join(_render_prompt_log_message(message) for message in messages)
    rendered_tools: list[str] = []
    for tool in tools or []:
        function = tool.get("function", {}) if isinstance(tool, dict) else {}
        name = str(function.get("name", "")).strip() or "unknown"
        description = str(function.get("description", "")).strip()
        if description:
            rendered_tools.append(f"- {name}: {description}")
        else:
            rendered_tools.append(f"- {name}")
    analysis_label = str(analysis_step) if analysis_step is not None else "n/a"
    transcript_text = transcript.strip()

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("LATEST MODEL CALL SNAPSHOT\n")
        f.write(f"model: {model_id}\n")
        f.write(f"base_url: {base_url}\n")
        f.write(f"analysis_step: {analysis_label}\n")
        f.write(f"action: {display_action_num}\n")
        f.write(f"request_index_within_turn: {request_index}\n")
        f.write(f"message_count: {len(messages)}\n")
        f.write(f"tool_choice: {tool_choice or '(none)'}\n")
        f.write("\n[AVAILABLE TOOLS]\n")
        f.write("\n".join(rendered_tools) if rendered_tools else "(none)")
        f.write("\n\n[MODEL INPUT]\n")
        f.write(rendered_messages.strip())
        f.write("\n\n[TURN TRANSCRIPT SO FAR]\n")
        f.write(transcript_text)
        f.write("\n")


def _normalize_message_content(content: Any) -> str:
    def _strip_think_tags(text: str) -> str:
        cleaned = _THINK_TAG_RE.sub("", text)
        cleaned = "\n".join(line for line in cleaned.splitlines() if line.strip())
        return cleaned.strip()

    if isinstance(content, str):
        return _strip_think_tags(content)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return _strip_think_tags("\n".join(part for part in parts if part))
    return ""


def _extract_reasoning_text(message: dict[str, Any]) -> str:
    reasoning = message.get("reasoning")
    if reasoning in (None, ""):
        reasoning = message.get("reasoning_content", "")
    return _normalize_message_content(reasoning)


def _is_context_length_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return (
        "maximum context length" in message
        or "reduce the length of the input prompt" in message
        or "parameter=input_tokens" in message
        or '"param":"input_tokens"' in message
    )


@dataclass
class _ChatCompletionResult:
    message: dict[str, Any]
    finish_reason: str = ""
    usage: dict[str, Any] | None = None


class ToolAgent:
    """Direct tool-calling analyzer compatible with OpenAI-style endpoints."""

    def __init__(
        self,
        *,
        model: str = _DEFAULT_ANALYZER_MODEL,
        timeout: Optional[float] = None,
        save_request_logs: bool = False,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str | None = None,
    ) -> None:
        resolved_model = _resolve_analyzer_model(model)
        if base_url is not None or provider is not None:
            resolved_model = AnalyzerModelConfig(
                provider=str(provider or resolved_model.provider).strip() or resolved_model.provider,
                base_url=(
                    _host_accessible_base_url(str(base_url).strip())
                    if base_url is not None and str(base_url).strip()
                    else resolved_model.base_url
                ),
                model_id=resolved_model.model_id,
            )
        self._model = resolved_model
        configured_timeout = _LOCAL_ANALYZER_TIMEOUT if timeout is None else timeout
        self._timeout = None if configured_timeout is None or configured_timeout <= 0 else float(configured_timeout)
        self._api_key = str(api_key or "").strip()
        self._tool_steps = None if _LOCAL_ANALYZER_TOOL_STEPS <= 0 else max(1, _LOCAL_ANALYZER_TOOL_STEPS)
        self._python_timeout = min(30, max(1, _LOCAL_ANALYZER_TOOL_TIMEOUT))
        self._yield_seconds = None if _LOCAL_ANALYZER_YIELD_SECONDS <= 0 else float(_LOCAL_ANALYZER_YIELD_SECONDS)
        configured_max_output = _LOCAL_ANALYZER_MAX_OUTPUT
        self._max_output_tokens = None if configured_max_output <= 0 else max(1, configured_max_output)
        self._reply_reserve_tokens = self._max_output_tokens or 512
        self._tool_output_tokens = max(64, _LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS)
        self._tool_output_chars = max(256, self._tool_output_tokens * 4)
        self._save_request_logs = bool(save_request_logs)
        self._system_prompt = _build_system_prompt(
            tool_output_tokens=self._tool_output_tokens,
        )
        self._request_safety_margin_tokens = _REQUEST_SAFETY_MARGIN_TOKENS
        self._context_budget_tokens = max(
            1024,
            _LOCAL_ANALYZER_CONTEXT_WINDOW - self._reply_reserve_tokens - self._request_safety_margin_tokens,
        )
        self._history_messages: list[dict[str, Any]] = []
        self._session_runtime_dir: Path | None = None
        self._session_total_tokens = 0
        self._session_generated_tokens = 0
        self._step_env_callback: Callable[[dict[str, Any]], dict[str, Any]] | None = None
        self._current_valid_actions: list[str] = []
        self._last_step_summary: dict[str, Any] | None = None
        self._last_action_result: dict[str, Any] | None = None
        self._summarized_knowledge = _empty_world_model()
        #: Set when a level change aged the world model, so the next prompt can tell the model to
        #: re-verify the mechanics it kept rather than assume they still hold.
        self._level_just_changed = False
        #: `(expects_interior_change, raw_text)` from the reply that is about to act, consumed by
        #: the first action it produces. One prediction per reply, not per action: 70% of actions
        #: are singletons and the mean is 1.26 per step, so grading the first action of a batch
        #: covers most of the stream without pretending one sentence predicted five outcomes.
        self._pending_prediction: tuple[bool | None, str] | None = None

    def _headers(self) -> dict[str, str]:
        api_key = (
            self._api_key
            or os.environ.get("LOCAL_ANALYZER_API_KEY", "").strip()
            or os.environ.get("OPENROUTER_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )
        site_url = os.environ.get("LOCAL_ANALYZER_SITE_URL", "").strip()
        app_name = os.environ.get("LOCAL_ANALYZER_APP_NAME", "ARC3 Agent Harness").strip()
        return build_headers(
            provider=self._model.provider,
            api_key=api_key,
            referer=site_url,
            title=app_name,
        )

    def _ensure_session(self, state_path: Path) -> None:
        runtime_dir = state_path.parent
        if self._session_runtime_dir != runtime_dir:
            self._session_runtime_dir = runtime_dir
            self._history_messages = []
            self._session_total_tokens = 0
            self._session_generated_tokens = 0
            self._last_step_summary = None
            self._last_action_result = None
            self._summarized_knowledge = _empty_world_model()

    @property
    def total_tokens(self) -> int:
        return max(0, int(self._session_total_tokens))

    @property
    def generated_tokens(self) -> int:
        return max(0, int(self._session_generated_tokens))

    def _accumulate_usage_tokens(self, usage: dict[str, Any] | None) -> None:
        if not isinstance(usage, dict):
            return
        generated_token_count = 0
        for key in ("completion_tokens", "output_tokens", "generated_tokens"):
            raw_value = usage.get(key)
            try:
                generated_token_count = max(0, int(raw_value))
                break
            except (TypeError, ValueError):
                continue
        self._session_generated_tokens += generated_token_count

        total_tokens = usage.get("total_tokens")
        try:
            if total_tokens is not None:
                self._session_total_tokens += max(0, int(total_tokens))
                return
        except (TypeError, ValueError):
            pass

        token_count = 0
        for key in ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens"):
            raw_value = usage.get(key)
            try:
                token_count += max(0, int(raw_value))
            except (TypeError, ValueError):
                continue
        self._session_total_tokens += token_count

    def _summarize_step_sequence(self, action_results: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not action_results:
            return None
        executed_results = [item for item in action_results if item.get("executed")]
        if not executed_results:
            return None

        total_executed = 0
        executed_actions: list[str] = []
        for item in executed_results:
            count = item.get("executed_count")
            try:
                parsed = int(count) if count is not None else 1
            except (TypeError, ValueError):
                parsed = 1
            total_executed += max(1, parsed)
            action_names = item.get("executed_actions")
            if isinstance(action_names, list):
                executed_actions.extend(str(name).strip() for name in action_names if str(name).strip())
            else:
                fallback_action = str(item.get("action_display") or "").strip()
                if fallback_action:
                    executed_actions.append(fallback_action)

        last = executed_results[-1]
        try:
            end_action_num = int(last.get("action_num"))
        except (TypeError, ValueError):
            end_action_num = None
        start_action_num = None
        if end_action_num is not None and total_executed > 0:
            start_action_num = max(1, end_action_num - total_executed + 1)

        return {
            "start_action_num": start_action_num,
            "end_action_num": end_action_num,
            "executed_count": total_executed,
            "executed_actions": executed_actions,
            "level": last.get("level"),
            "level_transition": any(bool(item.get("level_completed")) for item in executed_results),
            "run_complete": any(bool(item.get("run_complete")) for item in executed_results),
            "game_over": any(bool(item.get("game_over")) for item in executed_results),
            "board_changed": any(bool(item.get("board_changed")) for item in executed_results),
            "edge_only_change": (
                any(bool(item.get("board_changed")) for item in executed_results)
                and all(
                    bool(item.get("change_confined_to_edge"))
                    for item in executed_results
                    if item.get("board_changed")
                )
            ),
            "repeat_states": sum(1 for item in executed_results if item.get("repeat_state")),
            # Not from `last`: a sequence whose 2nd action animated must not lose that because
            # the 5th did not. pick_animation takes the most informative of the batch.
            "animation": pick_animation([item.get("animation") for item in executed_results]),
            "dead_action_streak": last.get("dead_action_streak") or 0,
            "novel_states": last.get("novel_states"),
            "level_actions": last.get("level_actions"),
            "stop_reason": last.get("stop_reason"),
            # Frontier for the board the batch ended on — taken from `last`, not aggregated,
            # because it describes where the agent is standing now, not where it has been.
            "dead_moves_here": last.get("dead_moves_here"),
            "untried_here": last.get("untried_here"),
        }

    def _describe_last_outcome(self, summary: dict[str, Any] | None) -> str:
        if not summary:
            return ""
        span = _format_action_span(
            summary.get("start_action_num"),
            summary.get("end_action_num"),
        )
        count = summary.get("executed_count")
        prefix = "Last executed sequence"
        if span and count:
            prefix = f"Actions {span} ({count} total)"
        elif span:
            prefix = f"Action span {span}"
        elif count:
            prefix = f"Last executed sequence ({count} total)"

        level = summary.get("level")
        if summary.get("level_transition"):
            level_text = f" to level {level}" if level is not None else ""
            return f"{prefix} triggered a level transition{level_text}; re-ground on the new scene."
        if summary.get("run_complete"):
            return f"{prefix} completed the run."
        if summary.get("game_over"):
            return f"{prefix} reached GAME_OVER."

        pieces = [prefix]
        if summary.get("board_changed"):
            if summary.get("edge_only_change"):
                pieces.append(
                    "changed only cells along the board edge (the signature of a HUD/timer strip, not gameplay); "
                    "do not repeat this action expecting progress."
                )
            else:
                pieces.append("produced a board change; verify that it affected gameplay objects rather than only HUD elements.")
        else:
            pieces.append("did not show a confirmed board change; treat this as weak evidence until verified.")

        repeats = summary.get("repeat_states") or 0
        streak = summary.get("dead_action_streak") or 0
        if repeats:
            count = summary.get("executed_count") or repeats
            pieces.append(
                f"{repeats} of {count} action(s) returned this level to a board it had already "
                "visited, so that budget bought nothing."
            )
        if streak >= _LOOP_STREAK_THRESHOLD:
            pieces.append(
                f"You are in a loop: {streak} consecutive actions reached no new board, so the "
                "per-turn budget is now one action. Either the board reverses your moves or "
                "something you cannot see is gating them — establish which before acting again."
            )
        novel = summary.get("novel_states")
        spent = summary.get("level_actions")
        if isinstance(novel, int) and isinstance(spent, int) and spent >= 10 and novel * 2 <= spent:
            pieces.append(
                f"This level has shown you only {novel} distinct boards across {spent} actions; "
                "you are circling rather than exploring."
            )
        # Name the frontier explicitly. "You are circling" was already true and the agent
        # still could not act on it; the actionable form is which moves from THIS board are
        # known-dead and which have never been tried.
        dead_here = summary.get("dead_moves_here")
        untried_here = summary.get("untried_here")
        if isinstance(dead_here, list) and dead_here:
            pieces.append(
                f"From this exact board you have already tried {', '.join(str(x) for x in dead_here)} "
                "and each returned to a board this level had already seen — these games are "
                "deterministic, so repeating them here cannot help."
            )
        if isinstance(untried_here, list) and untried_here:
            pieces.append(
                f"Never tried from this board: {', '.join(str(x) for x in untried_here)}."
            )
        stop_reason = _normalize_summary_text(summary.get("stop_reason"))
        if stop_reason:
            pieces.append(f"stop_reason={stop_reason}.")
        return " ".join(pieces)

    def _capture_prediction(self, content: str) -> None:
        """Remember what this reply says it expects, so the next action can be graded against it."""
        if not _PREDICTION_ENABLED:
            return
        expects, raw = _parse_prediction(content)
        if raw:
            self._pending_prediction = (expects, raw)

    def _grade_prediction(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Grade the pending prediction against what the action actually did.

        Returns fields to merge into the model-visible action result. Consumes the prediction so a
        single sentence cannot be credited for a whole batch.
        """
        if not _PREDICTION_ENABLED or not payload.get("executed"):
            return {}
        # batch_index is ONE-based (`solver.py`: `enumerate(requested_actions, start=1)`), so the
        # first action is 1, not 0. Filtering on `> 0` here would have skipped every action and
        # made this whole mechanism silently inert — the same shape of bug as the frontier's
        # engine-name filter. Only the first action of a batch is the one the prediction described.
        batch_index = payload.get("batch_index")
        if isinstance(batch_index, int) and batch_index > 1:
            return {}

        # getattr, not attribute access: `_compact_action_result` is also driven against bare
        # `object.__new__(ToolAgent)` instances that never ran __init__.
        pending = getattr(self, "_pending_prediction", None)
        self._pending_prediction = None
        actual = _actual_repeat(payload)
        if actual is None:
            _note_prediction(unscorable=1)
            return {}

        _note_prediction(actions_scored=1)
        if pending is None:
            _note_prediction(missing=1)
            return {
                "prediction": "MISSING",
                "prediction_note": (
                    "You acted without stating what you expected. Write a `Predict:` line before "
                    "every action — an action whose outcome you did not predict cannot teach you "
                    "anything, because any result confirms it."
                ),
            }
        expects, raw = pending
        if expects is None:
            _note_prediction(unparsed=1)
            return {
                "prediction": "UNPARSED",
                "prediction_note": (
                    "Your `Predict:` line did not start with REPEAT or NEW, so it could not be "
                    "checked. Use exactly `Predict: REPEAT <why>` or `Predict: NEW <what>`."
                ),
            }

        correct = expects == actual
        _note_prediction(
            with_prediction=1,
            correct=1 if correct else 0,
            said_change=1 if expects else 0,
            said_change_right=1 if (expects and correct) else 0,
            said_nochange=0 if expects else 1,
            said_nochange_right=1 if (not expects and correct) else 0,
        )
        observed = (
            "it landed on a board this level had already visited"
            if actual
            else "it reached a board that is new for this level"
        )
        if correct:
            note = f"Prediction CONFIRMED: {observed}, as you expected."
            if expects:
                note += (
                    " You knew that action was wasted and spent it anyway — next time act on the "
                    "prediction and choose a move you expect to reach somewhere new."
                )
        else:
            note = (
                f"Prediction WRONG: you expected "
                f"{'a board you had already seen' if expects else 'somewhere new'}, but "
                f"{observed}. Your model of where actions lead is wrong here — fix it before "
                "acting again rather than trying a different action."
            )
        return {
            "prediction": "REPEAT" if expects else "NEW",
            "predicted_text": raw[:200],
            "prediction_correct": correct,
            "prediction_note": note,
        }

    def _update_summarized_knowledge_from_assistant(self, content: str) -> None:
        note = _extract_scientist_note(content)
        if not note:
            return
        for key, value in note.items():
            if value:
                self._summarized_knowledge[key] = value

    def _update_summarized_knowledge_from_step_summary(self) -> None:
        """Age the carried world model when the situation changes.

        This used to erase six of the seven fields whenever ANY of `level_transition`,
        `run_complete` or `game_over` fired — including `action_model`, which is the record of
        what each action DOES and is level-invariant. Only `cross_level_notes` survived, and in
        22 of 25 games that key was itself empty, so a wipe was total.

        Two things made that expensive. It fired on **game_over**, so dying erased your
        understanding of the mechanics — in one observed run the note that said "game over is NOT
        permanent, clicking a gray target continues the game" was deleted *by* a game over. And it
        fired on `level_transition`, i.e. precisely when the agent had just proved it understood
        the game. Measured: 14 level-ups + 25 game-overs = 39 wipes in one 25-game run, and in
        3 of 4 observed collapses the model never rebuilt the block for the rest of the game.

        Depth is where the score is — a level-2 is worth exactly two level-1s — and 62% of the
        budget of games that clear a level is then spent failing the next one. Erasing the
        mechanics at that boundary works directly against the only lever that pays.

        Set `LOCAL_ANALYZER_KEEP_MODEL_ACROSS_LEVELS=0` to restore the old total wipe (the A/B
        control arm). The retention is a bet, not a certainty: the published failure taxonomy
        warns that a WRONG theory hardening is itself a top failure mode, which is why
        `recent_findings` and `current_plan` are still cleared and why the prompt asks for
        re-verification rather than assuming the model still holds.
        """
        summary = self._last_step_summary
        if not summary:
            return
        level_changed = bool(summary.get("level_transition") or summary.get("run_complete"))
        game_over = bool(summary.get("game_over"))
        if not (level_changed or game_over):
            return

        if not _KEEP_MODEL_ACROSS_LEVELS:
            for key in (
                "world_model",
                "goal_model",
                "action_model",
                "recent_findings",
                "open_questions",
                "current_plan",
            ):
                self._summarized_knowledge[key] = ""
            return

        if game_over and not level_changed:
            # Dying invalidates the plan you were executing, nothing else. The mechanics that
            # got you there — and the mechanics of the death itself — are still true.
            self._summarized_knowledge["current_plan"] = ""
            return

        # Level change: keep the mechanics (world_model, goal_model, action_model,
        # open_questions, cross_level_notes), drop what is genuinely level-specific.
        self._summarized_knowledge["current_plan"] = ""
        self._summarized_knowledge["recent_findings"] = ""
        self._level_just_changed = True

    def _summarized_knowledge_lines(self) -> list[str]:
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
        if not lines:
            # Never render nothing. `_build_user_prompt` announces "Below you are provided with the
            # current world model from the previous turn" and then closes with "end of world
            # model", so an empty region reads as "there is nothing worth knowing" rather than
            # "you have not written one yet". Measured: the block was empty on 73% of turns and
            # 11 of 25 games never populated it once, with no signal to the model that the
            # channel existed.
            return [
                "Working world model carried from earlier turns: (EMPTY — you have not written a "
                "carry-over note yet. Write one in this reply. Once history is trimmed it is the "
                "only thing about this game that survives.)"
            ]
        header = "Working world model carried from earlier turns:"
        footer = [
            "- Revise any item above immediately if `current_frame` or `history` contradicts it.",
        ]
        if self._level_just_changed:
            # Consumed once, on the first prompt built after the level changed.
            self._level_just_changed = False
            header = (
                "Working world model carried from the PREVIOUS LEVEL — you just cleared one, so the "
                "layout has changed but the mechanics usually have not:"
            )
            footer = [
                "- Re-verify the Action model against the new board before trusting it: confirm each "
                "action still does what it did here, and only then plan. Clearing a level on a lucky "
                "wrong theory and carrying it forward is the most common way runs die.",
                "- Your previous plan and recent findings were level-specific and have been cleared.",
            ]
        return [header, *lines, *footer]

    def _build_user_message(self, user_prompt: str, current_frame: Frame | None) -> dict[str, Any]:
        image_part = current_grid_image_part(current_frame)
        if image_part is None:
            return {"role": "user", "content": user_prompt}

        return {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{user_prompt}\n\nCurrent grid image:"},
                image_part,
            ],
        }


    def _build_user_prompt(
        self,
        action_num: int,
        *,
        valid_actions: list[str] | None,
        current_frame: Frame | None = None,
        history_entries: list[HistoryEntry] | None = None,
        previous_step_summary: dict[str, Any] | None = None,
    ) -> str:
        history_entries = history_entries or []
        current_step = max(current_frame.step if current_frame is not None else 0, max(0, action_num)) + 1
        current_level = current_frame.level if current_frame is not None else 1
        summary_level = None
        if previous_step_summary is not None:
            try:
                summary_level = int(previous_step_summary.get("level"))
            except (TypeError, ValueError):
                summary_level = None
        if summary_level is not None:
            current_level = max(current_level, summary_level)
        observed_max_level = max(
            [current_level, *[entry.frame.level for entry in history_entries if entry.frame is not None]],
            default=current_level,
        )
        lines: list[str] = []
        if previous_step_summary:
            count = previous_step_summary.get("executed_count")
            try:
                normalized_count = int(count) if count is not None else None
            except (TypeError, ValueError):
                normalized_count = None
            action_label = "action" if normalized_count == 1 else "actions"
            lines.append(f"The code executed {normalized_count or 0} {action_label} in the previous sequence.")
            executed_actions = previous_step_summary.get("executed_actions")
            rendered_actions: list[str] = []
            if isinstance(executed_actions, list):
                rendered_actions = [str(name).strip() for name in executed_actions if str(name).strip()]
            if rendered_actions:
                action_prefix = "Executed actions (first 10):" if len(rendered_actions) > 10 else "Executed actions:"
                lines.append(f"{action_prefix} {', '.join(rendered_actions[:10])}.")
            else:
                lines.append("Executed actions: none.")
            if previous_step_summary.get("run_complete"):
                lines.append("You have completed the run!")
            elif previous_step_summary.get("level_transition"):
                lines.append("You have progressed to a new level!")
            else:
                lines.append("You are still on the same level.")
            if previous_step_summary.get("game_over"):
                lines.append("The game is over.")
            # The cross-turn novelty frontier, in prose. `_describe_last_outcome` was written for
            # this and then never called — so the frontier reached the model only as JSON fields
            # buried in `last_action_result`, which v13 showed it ignoring when the signal was the
            # equally-buried `repeat_state`. Both external results that moved this benchmark
            # (+55% levels at equal budget; ft09 2.0/125 actions -> 11.36/21) came from ACTING on
            # no-impact detection, not from reporting it. Naming the closed and untried moves in
            # the prompt body is what makes it actionable. Costs ~40 tokens on turns that have a
            # frontier to report, and nothing on turns that do not.
            outcome = self._describe_last_outcome(previous_step_summary)
            if outcome:
                lines.append(outcome)
            # Same argument as the frontier above, applied to animations: the JSON field alone
            # gets ignored, so say it in prose. Silent when the action did not animate.
            animation_line = describe_animation(previous_step_summary.get("animation"))
            if animation_line:
                lines.append(animation_line)
        elif (current_frame is not None and current_frame.step > 0) or action_num > 0:
            lines.append("No previous action sequence was captured.")
        else:
            lines.append("No previous sequence has been executed yet.")
        state_line = f"Current state: step {current_step}, level {current_level}"
        if observed_max_level > current_level:
            state_line += f" out of observed max level {observed_max_level} so far"
        state_line += "."
        lines.extend(
            [
                state_line,
                f"Valid actions right now: {_format_valid_action_line(valid_actions)}.",
                "Only tool: `python`. It receives `current_frame`, `previous_frame`, `history`, `transitions`, `last_transition`, `valid_actions`, `last_action_result`, and `action(actions)`.",
                "Only letter-coded board views and lightweight metadata are exposed; raw numeric color IDs are not available.",
                "Keep tool output compact: use `current_frame.segmentation` as the primary view, and `current_frame.ascii` only for a small specific region; never print full boards.",
                "For the most recent change, compare `previous_frame` to `current_frame`, or `last_transition.before_frame` to `last_transition.after_frame`; `history[-1].frame` is the current frame, not the previous one.",
                "Use Python to inspect the evidence, refine that world model from the newest history, and search or score candidate actions or short sequences against the current goal as you currently understand it.",
                "Maintain a compact working world model of what the current level seems to contain, what actions appear to do, what the goal seems to be, what is still uncertain, and what plan currently looks best.",
                "Below you are provided with the current world model from the previous turn. The default behavior is to copy it and add or remove things based on the evidence that you gathered. BEFORE EXECUTING NEW ACTIONS YOU MUST ALWAYS GIVE THE REVISED VERSION OF THE WORLD MODEL.",
            ]
        )
        lines.append(
            "You may call `action(actions)` more than once in one Python snippet if your search or control loop needs it, "
            "but stop immediately if a result reports `game_over`, `run_complete`, `level_completed`, or `done`."
        )
        lines.extend(self._summarized_knowledge_lines())
        lines.append("end of world model. ")
        if action_num == 0:
            lines.append(
                "Ground yourself in `current_frame` before acting, but start with a compact structural summary rather than restating the full frame."
            )
        else:
            lines.append(
                "Focus on what changed most recently in `history`, update the target environment change if needed, and separate gameplay-object changes from HUD-only changes."
            )
        lines.extend(
            [
                "When ready, call `action(actions)` from inside the `python` tool with the best valid action or ordered batch selected by your code. "
                f"Batch only a sequence you can already predict the outcome of, never to probe: at most {_MAX_ACTIONS_PER_CALL} actions "
                f"(at most {_MAX_CLICKS_PER_CALL} clicks) per call, and anything longer is trimmed.",
                "You may call `action(actions)` more than once in one Python snippet if your search or control loop needs it.",
                "If you include assistant text before a tool call, keep it short and use it to update the world model. Helpful optional prefixes are `World model:`, `Goal model:`, `Action model:`, `Recent findings:`, `Open questions:`, `Plan:`, and `Cross-level notes:`.",
                TOOL_CALL_FORMAT_GUIDANCE,
            ]
        )
        if "MOUSE" in _normalize_valid_actions(valid_actions):
            lines.append("If you use MOUSE, include integer row and col arguments.")
        return "\n".join(lines)

    def _tools(self, state_path: Path) -> list[dict[str, Any]]:
        self._ensure_session(state_path)
        return [
            {
                "type": "function",
                "function": {
                    "name": "python",
                    "description": _PYTHON_TOOL_DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {
                                "type": "string",
                                "description": (
                                    "Python code to run. The snippet is ephemeral and is not saved across tool calls."
                                ),
                            },
                        },
                        "required": ["code"],
                    },
                },
            }
        ]

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        request_timeout_seconds: float | None = None,
    ) -> _ChatCompletionResult:
        payload = build_chat_payload(
            provider=self._model.provider,
            model=self._model.model_id,
            messages=messages,
            max_tokens=self._max_output_tokens,
            temperature=_LOCAL_ANALYZER_TEMPERATURE,
            top_p=_LOCAL_ANALYZER_TOP_P,
            top_k=_LOCAL_ANALYZER_TOP_K,
            thinking=bool(_LOCAL_ANALYZER_ENABLE_THINKING),
            tools=tools,
            tool_choice=_request_tool_choice(tools),
            seed=_LOCAL_ANALYZER_SEED,
        )
        def post_chat(request_payload: dict[str, Any]) -> requests.Response:
            return requests.post(
                f"{self._model.base_url.rstrip('/')}/chat/completions",
                headers=self._headers(),
                json=request_payload,
                timeout=request_timeout_seconds if request_timeout_seconds is not None else self._timeout,
            )

        response = post_chat(payload)
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            detail = response.text.strip()
            message = f"{exc}"
            if detail:
                message += f" | response: {detail}"
            raise requests.RequestException(message) from exc
        if getattr(response, "status_code", 200) >= 400:
            detail = response.text.strip()
            message = f"{response.status_code} Error"
            if detail:
                message += f" | response: {detail}"
            raise requests.RequestException(message)
        payload = response.json()
        choices = payload.get("choices", [])
        if not choices:
            raise requests.RequestException("server returned no choices")
        choice = choices[0]
        return _ChatCompletionResult(
            message=choice.get("message", {}),
            finish_reason=str(choice.get("finish_reason", "") or ""),
            usage=payload.get("usage"),
        )

    def _trim_tool_text(self, text: str) -> tuple[str, bool]:
        if len(text) <= self._tool_output_chars:
            return text, False
        omitted = len(text) - self._tool_output_chars
        return f"{text[:self._tool_output_chars]}\n... [truncated {omitted} chars]", True

    def _summarize_planned_actions(self, value: Any) -> Any:
        if isinstance(value, dict):
            compacted = {
                key: self._summarize_planned_actions(item)
                for key, item in value.items()
            }
            planned_actions = compacted.pop("planned_actions", None)
            if isinstance(planned_actions, list):
                compacted["planned_action_count"] = len(planned_actions)
                action_result = compacted.get("action_result")
                if isinstance(action_result, dict):
                    executed_count = action_result.get("executed_count")
                    try:
                        compacted["executed_action_count"] = int(executed_count)
                    except (TypeError, ValueError):
                        compacted["executed_action_count"] = 1 if action_result.get("executed") else 0
            return compacted
        if isinstance(value, list):
            return [self._summarize_planned_actions(item) for item in value]
        return value

    def _render_tool_payload(self, payload: dict[str, Any], *, truncate_fields: tuple[str, ...] = ()) -> str:
        result = self._summarize_planned_actions(dict(payload))
        truncated = False
        for field in truncate_fields:
            value = result.get(field)
            if isinstance(value, str):
                result[field], field_truncated = self._trim_tool_text(value)
                truncated = truncated or field_truncated
        if truncated:
            result["truncated"] = True
            result["truncation_note"] = (
                f"Tool output was cut off to stay within the ~{self._tool_output_tokens}-token response budget."
            )
        return json.dumps(result, indent=2)

    def _normalize_python_actions(self, value: Any) -> list[dict[str, Any]]:
        if isinstance(value, str):
            items = [value]
        elif isinstance(value, dict):
            items = [value]
        elif isinstance(value, (list, tuple)):
            items = list(value)
        else:
            raise TypeError(
                "action(actions) expects a string, an action object, or a list of action strings/objects."
            )
        if not items:
            raise ValueError("action(actions) requires at least one action.")

        normalized: list[dict[str, Any]] = []
        for index, item in enumerate(items, start=1):
            if isinstance(item, str):
                action_name = item.strip()
                if not action_name:
                    raise ValueError(f"Action {index} is empty.")
                normalized.append({"action": action_name})
                continue
            if isinstance(item, dict):
                action_name = str(item.get("action", "")).strip()
                if not action_name:
                    raise ValueError(f"Action {index} is missing an `action` field.")
                entry = {"action": action_name}
                if action_name.upper() == "MOUSE" and ("x" in item or "y" in item):
                    raise ValueError(f"Action {index} uses legacy MOUSE x/y fields; use row and col.")
                if "row" in item:
                    entry["row"] = item.get("row")
                if "col" in item:
                    entry["col"] = item.get("col")
                normalized.append(entry)
                continue
            raise TypeError(f"Action {index} must be a string or a dict.")
        return normalized

    def _compact_action_result(self, payload: dict[str, Any]) -> dict[str, Any]:
        compact = {
            "executed": bool(payload.get("executed")),
            "action_num": payload.get("action_num"),
            "level": payload.get("level"),
            "score": payload.get("score"),
            "reward": payload.get("reward"),
            "state": payload.get("state"),
            "valid_actions": payload.get("valid_actions", []),
            "board_changed": bool(payload.get("board_changed")),
            "done": bool(payload.get("done")),
            "level_completed": bool(payload.get("level_completed")),
            "game_over": bool(payload.get("game_over")),
            "run_complete": bool(payload.get("run_complete")),
            "action_display": payload.get("action_display") or payload.get("action_name"),
        }
        if compact["board_changed"]:
            changed_cells = payload.get("changed_cells")
            if isinstance(changed_cells, int):
                compact["changed_cells"] = changed_cells
            if payload.get("change_confined_to_edge"):
                compact["change_confined_to_edge"] = True
        # Grade what the model said it expected against what actually happened, and hand the
        # verdict straight back. Contradiction is the point: an unpredicted action teaches nothing
        # because every outcome confirms it.
        compact.update(self._grade_prediction(payload))
        if payload.get("animation_frames"):
            compact["animation_frames"] = payload.get("animation_frames")
            animation_steps = payload.get("animation_step_changes")
            if animation_steps:
                compact["animation_step_changes"] = animation_steps
        # Type-1 animation evidence (solver._ANIMATION_ENABLED). Only present when the action
        # actually animated, so ordinary turns are unaffected. The load-bearing field is
        # `board_unchanged`: without it an action that WAS consumed reads as a no-op, the agent
        # marks it dead and never retries it.
        animation = payload.get("animation")
        if isinstance(animation, dict) and animation:
            compact["animation"] = dict(animation)
        # Visited-state instrument. novel_states/level_actions go through every turn (two
        # small ints) because the ratio is the signal; the rest only when non-zero.
        for key in ("novel_states", "level_actions"):
            if isinstance(payload.get(key), int):
                compact[key] = payload.get(key)
        if payload.get("repeat_state"):
            compact["repeat_state"] = True
            if payload.get("repeat_of_action_num") is not None:
                compact["repeat_of_action_num"] = payload.get("repeat_of_action_num")
        for key in ("dead_action_streak", "repeat_states_in_batch"):
            value = payload.get(key)
            if isinstance(value, int) and value > 0:
                compact[key] = value
        # Cross-turn novelty frontier for the board the agent is now standing on. This is the
        # one part of the visited-state instrument that has to survive context trimming: the
        # transcript that used to carry "I already tried X here" is exactly what gets dropped
        # first, and at a 12288-token window it is dropped constantly. Cheap by construction
        # (a handful of short action names), and informational only — it never removes an
        # option, it just labels the ones already known to lead nowhere.
        for key in ("dead_moves_here", "untried_here", "tried_here", "click_targets_here"):
            value = payload.get(key)
            if isinstance(value, list) and value:
                compact[key] = value
        if isinstance(payload.get("clicks_tried_here"), int) and payload["clicks_tried_here"] > 0:
            compact["clicks_tried_here"] = payload["clicks_tried_here"]
        executed_actions = payload.get("executed_actions")
        if isinstance(executed_actions, list) and executed_actions:
            compact["executed_actions"] = [str(action).strip() for action in executed_actions if str(action).strip()]
        elif compact.get("action_display"):
            compact["executed_actions"] = [str(compact["action_display"]).strip()]
        batch_size = int(payload.get("requested_count") or payload.get("executed_count") or 1)
        if batch_size > 1 or bool(payload.get("stopped_early")):
            compact["requested_count"] = payload.get("requested_count", batch_size)
            compact["executed_count"] = payload.get("executed_count", batch_size)
            compact["stopped_early"] = bool(payload.get("stopped_early"))
        if payload.get("stop_reason"):
            compact["stop_reason"] = payload.get("stop_reason")
        if payload.get("stop_detail"):
            compact["stop_detail"] = payload.get("stop_detail")
        for timing_key in ("run_elapsed_seconds", "time_remaining_seconds"):
            if timing_key in payload:
                compact[timing_key] = payload.get(timing_key)
        if payload.get("error"):
            compact["error"] = payload.get("error")
        return compact

    def _run_python_tool(self, state_path: Path, arguments: dict[str, Any]) -> _ToolDispatchResult:
        self._ensure_session(state_path)
        code = str(arguments.get("code", "")).rstrip()
        if not code:
            return _ToolDispatchResult(json.dumps({"error": "python requires a non-empty `code` string."}, indent=2))
        # Read the prediction from the CODE as well as from reply text. Measured on v20: `cd82`
        # wrote `# Predict: ...` inside the tool call 84 times and in prose once, scoring 0%
        # coverage while actually predicting nearly every turn; `wa30` did the same 30 times.
        # 132 predictions across the run were invisible to the grader purely because of which
        # channel they were written in. Reply text still wins if both are present.
        if getattr(self, "_pending_prediction", None) is None:
            self._capture_prediction(code)
        try:
            compile(code, "<python_tool>", "exec")
        except SyntaxError as exc:
            return _ToolDispatchResult(json.dumps({"error": f"Python syntax error: {exc}"}, indent=2))

        current_frame, history_entries = load_runtime_state(state_path)
        valid_actions = list(_normalize_valid_actions(self._current_valid_actions))

        def _serialized_runtime_state(
            *,
            next_valid_actions: list[str] | None = None,
            last_action_result: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            refreshed_frame, refreshed_history = load_runtime_state(state_path)
            current_frame_payload = _ascii_frame_view_payload(refreshed_frame)
            if isinstance(next_valid_actions, list):
                sanitized_actions = [str(item).strip() for item in next_valid_actions if str(item).strip()]
            else:
                sanitized_actions = list(valid_actions)
            persisted_action_result = (
                last_action_result
                if isinstance(last_action_result, dict)
                else self._last_action_result
            )
            return {
                "current_frame": current_frame_payload,
                "history": _ascii_history_view_payload(refreshed_history),
                "valid_actions": sanitized_actions,
                "last_action_result": (
                    dict(persisted_action_result)
                    if isinstance(persisted_action_result, dict)
                    else {}
                ),
            }

        terminal_action_result: dict[str, Any] | None = None
        turn_actions_used = 0
        turn_clicks_used = 0

        def _handle_action(actions: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal terminal_action_result, turn_actions_used, turn_clicks_used
            if self._step_env_callback is None:
                raise RuntimeError("action(actions) is not available in this session.")
            normalized_actions = self._normalize_python_actions(actions)
            requested_count = len(normalized_actions)
            # Read the streak off the newest result, so a loop detected by action 1 of a
            # snippet already tightens the budget for action 2 of the same snippet.
            prior_result = self._last_action_result if isinstance(self._last_action_result, dict) else {}
            try:
                dead_action_streak = int(prior_result.get("dead_action_streak") or 0)
            except (TypeError, ValueError):
                dead_action_streak = 0
            normalized_actions, batch_cap_note = _apply_batch_policy(
                normalized_actions,
                actions_used=turn_actions_used,
                clicks_used=turn_clicks_used,
                dead_action_streak=dead_action_streak,
            )
            if not normalized_actions:
                compact_payload = _budget_exhausted_action_result(
                    self._last_action_result, batch_cap_note or ""
                )
                compact_payload["requested_count"] = requested_count
                self._last_action_result = dict(compact_payload)
                return {
                    "action_result": compact_payload,
                    "state": _serialized_runtime_state(
                        last_action_result=compact_payload,
                    ),
                }
            if terminal_action_result is not None:
                reason = _terminal_action_reason(terminal_action_result) or "terminal_state"
                compact_payload = {
                    "executed": False,
                    "action_num": terminal_action_result.get("action_num"),
                    "level": terminal_action_result.get("level"),
                    "score": terminal_action_result.get("score"),
                    "reward": 0.0,
                    "state": terminal_action_result.get("state"),
                    "valid_actions": [],
                    "board_changed": False,
                    "done": bool(terminal_action_result.get("done")),
                    "level_completed": bool(terminal_action_result.get("level_completed")),
                    "game_over": bool(terminal_action_result.get("game_over")),
                    "run_complete": bool(terminal_action_result.get("run_complete")),
                    "requested_count": requested_count,
                    "executed_count": 0,
                    "stopped_early": True,
                    "stop_reason": f"previous_{reason}",
                    "stop_detail": _terminal_action_stop_detail(reason),
                }
                self._last_action_result = dict(compact_payload)
                return {
                    "action_result": compact_payload,
                    "state": _serialized_runtime_state(
                        next_valid_actions=[],
                        last_action_result=compact_payload,
                    ),
                }
            turn_actions_used += len(normalized_actions)
            turn_clicks_used += sum(1 for item in normalized_actions if _is_click_action(item))
            raw_payload = self._step_env_callback({"actions": normalized_actions})
            if not isinstance(raw_payload, dict):
                raise RuntimeError("action(actions) did not return a JSON-like payload.")
            compact_payload = self._compact_action_result(raw_payload)
            if batch_cap_note:
                compact_payload["requested_count"] = requested_count
                compact_payload["executed_count"] = compact_payload.get(
                    "executed_count", len(normalized_actions)
                )
                compact_payload["batch_capped"] = True
                compact_payload["batch_cap_note"] = batch_cap_note
                compact_payload.setdefault("stop_reason", "batch_capped")
            next_valid_actions = raw_payload.get("valid_actions")
            if isinstance(next_valid_actions, list):
                self._current_valid_actions = _normalize_valid_actions(next_valid_actions)
            if compact_payload.get("executed") and _terminal_action_reason(compact_payload):
                terminal_action_result = compact_payload
            self._last_action_result = dict(compact_payload)
            return {
                "action_result": compact_payload,
                "state": _serialized_runtime_state(
                    next_valid_actions=next_valid_actions if isinstance(next_valid_actions, list) else None,
                    last_action_result=compact_payload,
                ),
            }

        sandbox_result = run_sandboxed_python(
            code=code,
            timeout_seconds=self._python_timeout,
            initial_state=_serialized_runtime_state(),
            action_handler=_handle_action,
        )

        action_results = [
            item
            for item in sandbox_result.get("action_results") or []
            if isinstance(item, dict)
        ]
        payload: dict[str, Any] = {"tool": "python"}
        rendered_stdout = str(sandbox_result.get("stdout", "") or "")
        rendered_error = str(sandbox_result.get("error", "") or "")
        if rendered_error:
            payload["error"] = rendered_error
            if rendered_stdout:
                payload["stdout"] = rendered_stdout
        else:
            payload["returncode"] = 0
            if rendered_stdout:
                payload["stdout"] = rendered_stdout
            elif sandbox_result.get("result") is not None:
                payload["result"] = sandbox_result.get("result")
            elif action_results:
                if len(action_results) == 1:
                    payload["result"] = action_results[-1]
                else:
                    payload["result"] = {
                        "action_calls": len(action_results),
                        "last_action_result": action_results[-1],
                    }

        step_executed = any(bool(item.get("executed")) for item in action_results)
        # Hoist the prediction verdict to the TOP of the tool payload. It already rides inside the
        # action result, but `bp35` wrapped the call in its own `print("Action result:", result)`,
        # which collapsed the whole dict onto one line and buried the verdict among twenty other
        # keys — it received 28 verdicts against cn04's 206, and its prediction habit died right
        # after. The runner's feedback must not depend on how the model chooses to print.
        for item in action_results:
            if isinstance(item, dict) and item.get("prediction_note"):
                payload["prediction"] = item.get("prediction")
                payload["prediction_correct"] = item.get("prediction_correct")
                payload["prediction_note"] = item.get("prediction_note")
                break
        if step_executed:
            self._last_step_summary = self._summarize_step_sequence(action_results)
            self._update_summarized_knowledge_from_step_summary()
        return _ToolDispatchResult(
            self._render_tool_payload(payload, truncate_fields=("stdout", "error", "result")),
            step_executed=step_executed,
        )

    def _dispatch_tool(self, state_path: Path, name: str, arguments: dict[str, Any]) -> _ToolDispatchResult:
        self._ensure_session(state_path)
        if name == "python":
            return self._run_python_tool(state_path, arguments)
        return _ToolDispatchResult(json.dumps({"error": f"Unknown tool: {name}"}, indent=2))

    def _estimate_request_input_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        payload: dict[str, Any] = {"messages": messages}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = _request_tool_choice(tools)
        return _estimate_tokens(payload)

    def _newest_user_index(self, history: list[dict[str, Any]]) -> int:
        for index in range(len(history) - 1, -1, -1):
            if str(history[index].get("role", "")).strip() == "user":
                return index
        return -1

    def _drop_after_anchor(self, history: list[dict[str, Any]], *, preserve_recent: int) -> bool:
        """Drop the oldest exchange that comes AFTER the anchor user message at index 0.

        Keeps `[user(board), ...most recent exchanges]` rather than dropping the board
        prompt itself. An assistant message is always removed together with the tool
        results that answer it, so no orphaned `tool` message is left behind.
        """
        # Floor is the anchor plus the preserved tail; below that there is nothing to give.
        if len(history) <= max(1, preserve_recent):
            return False
        del history[1]
        while len(history) > 1 and str(history[1].get("role", "")).strip() == "tool":
            del history[1]
        return True

    def _drop_oldest_history_block(self, history: list[dict[str, Any]], *, preserve_recent: int) -> bool:
        removable = len(history) - preserve_recent
        if removable <= 0:
            return False
        # Compaction notes sit at the front and already stand in for everything evicted before
        # them. Dropping them first would throw away the summary we just paid to build and lose
        # that history twice, so evict the oldest REAL exchange instead. The notes region is
        # bounded by _COMPACTION_MAX_NOTES, and if notes are all that is left we fall through and
        # drop one — otherwise this loop could never make progress and the request would stay
        # over budget forever.
        if _COMPACTION_ENABLED and history and _is_compaction_note(history[0]):
            first_real = 0
            while first_real < len(history) and _is_compaction_note(history[first_real]):
                first_real += 1
            if first_real < len(history) - max(0, preserve_recent):
                del history[first_real]
                while (
                    first_real < len(history)
                    and str(history[first_real].get("role", "")).strip() == "tool"
                    and len(history) > preserve_recent
                ):
                    del history[first_real]
                return True
        # The newest user message is this turn's board prompt, and a tool-calling turn has
        # exactly one user-role message: tool results come back as role="tool". Dropping it
        # leaves an all-assistant/tool history that `_drop_until_first_user_message` then
        # wipes to system-only, which Qwen's chat template rejects with
        # "No user query found in messages." (HTTP 400 -> the whole turn is lost). Trim the
        # exchanges after it instead; the board prompt is the least droppable thing here.
        if self._newest_user_index(history) == 0:
            return self._drop_after_anchor(history, preserve_recent=preserve_recent)
        first = history.pop(0)
        first_role = str(first.get("role", "")).strip()
        if first_role in {"assistant", "tool"}:
            while history and history[0].get("role") == "tool" and len(history) > preserve_recent:
                history.pop(0)
            return True
        while history and history[0].get("role") == "tool" and len(history) > preserve_recent:
            history.pop(0)
        while history and history[0].get("role") != "user" and len(history) > preserve_recent:
            history.pop(0)
        return True

    def _keep_recent_history_turns(
        self,
        messages: list[dict[str, Any]],
        *,
        max_turns: int,
    ) -> list[dict[str, Any]]:
        if max_turns <= 0 or not messages:
            return []

        kept_reversed: list[dict[str, Any]] = []
        assistant_turns = 0
        for message in reversed(messages):
            kept_reversed.append(message)
            if str(message.get("role", "")).strip() == "assistant":
                assistant_turns += 1
                if assistant_turns >= max_turns:
                    break

        kept = list(reversed(kept_reversed))
        while kept and str(kept[0].get("role", "")).strip() == "tool":
            kept.pop(0)
        return kept

    def _drop_until_first_user_message(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        trimmed = list(history)
        while trimmed and str(trimmed[0].get("role", "")).strip() != "user":
            trimmed.pop(0)
        return trimmed

    def _ensure_user_anchor(
        self,
        history: list[dict[str, Any]],
        source: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Guarantee the outgoing request still carries at least one user message.

        A system-only request makes Qwen's chat template raise
        `TemplateError: No user query found in messages.`, which the server returns as a
        400 and the harness counts as a failed turn — 1854 of them on the 2026-08-03 run,
        which scored 0.00. The anchor protection in `_drop_oldest_history_block` is the
        real fix; this is the last line of defence, and `anchor_reinjected` in the ctxtrim
        line says whether it ever had to fire.
        """
        if any(str(message.get("role", "")).strip() == "user" for message in history):
            return history
        for message in reversed(source):
            if str(message.get("role", "")).strip() == "user":
                _note_context_trim(anchor_reinjected=1)
                return [message, *history]
        return history

    def _persistent_history_messages(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        trimmed = self._trim_messages_for_context(messages, tools=tools)
        if not trimmed:
            return []
        trimmed_history = trimmed[1:]
        assistant_turns = sum(1 for message in trimmed_history if str(message.get("role", "")).strip() == "assistant")
        cut_back = assistant_turns > _PERSISTENT_HISTORY_ASSISTANT_TURNS_HIGH
        _note_context_trim(window_calls=1, window_cuts=1 if cut_back else 0)
        if not cut_back:
            # Still under the ceiling: keep everything, so the prefix is unchanged from last turn.
            return self._drop_until_first_user_message(trimmed_history)
        history = self._keep_recent_history_turns(
            trimmed_history,
            max_turns=_PERSISTENT_HISTORY_ASSISTANT_TURNS_LOW,
        )
        # The kept window can start mid-turn, i.e. with no user message at all — one long
        # tool-calling turn is `[user, assistant, tool, assistant, tool, ...]`, so the last
        # 30 assistant turns of it contain no user role. Blindly dropping to the first user
        # message then returns [], and the agent starts the next turn with ZERO memory.
        # Extend the window backwards to the nearest preceding user message instead.
        if history and not any(str(m.get("role", "")).strip() == "user" for m in history):
            start = len(trimmed_history) - len(history)
            while start > 0:
                start -= 1
                if str(trimmed_history[start].get("role", "")).strip() == "user":
                    history = trimmed_history[start:]
                    break
        return self._drop_until_first_user_message(history)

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
        if not history:
            _note_context_trim(calls=1, fits=1)
            return [system_message]
        tokens_before = self._estimate_request_input_tokens([system_message, *history], tools=tools)
        if tokens_before <= budget_tokens:
            _note_context_trim(calls=1, fits=1)
            return [
                system_message,
                *self._ensure_user_anchor(self._drop_until_first_user_message(history), messages[1:]),
            ]
        # Over budget: trim past the ceiling down to the low-water mark, so the next several
        # turns fit without dropping anything and keep the same cached prefix.
        #
        # The mark applies to the TRIMMABLE region (history), not to the whole request. The
        # system prompt plus tool schemas are ~4.5k tokens and cannot be dropped, so scaling
        # the whole budget charges the fixed prefix against a discount only history can pay.
        # That is invisible at a 31744-token budget (target 19046, of which history still
        # gets ~14.5k) and ruinous at 11264 (target 6758, leaving history ~2.2k — barely one
        # exchange). Anchoring at the fixed floor keeps "free 40% of what is actually
        # droppable" true at any window size.
        fixed_tokens = self._estimate_request_input_tokens([system_message], tools=tools)
        trimmable_budget = max(0, budget_tokens - fixed_tokens)
        target_tokens = max(1, fixed_tokens + int(trimmable_budget * _CONTEXT_TRIM_LOW_WATER))
        blocks_dropped = 0
        before_drop = list(history)
        while history and self._estimate_request_input_tokens([system_message, *history], tools=tools) > target_tokens:
            if not self._drop_oldest_history_block(history, preserve_recent=preserve_recent):
                break
            blocks_dropped += 1

        if _COMPACTION_ENABLED and blocks_dropped:
            survivors = {id(message) for message in history}
            dropped = [message for message in before_drop if id(message) not in survivors]
            # Enforce the notes cap BEFORE building the digest, so anything the cap evicts is
            # folded into the new note rather than lost. The new note has not been sent yet, so
            # composing it here is free; editing an already-sent note would not be.
            note_positions = [i for i, message in enumerate(history) if _is_compaction_note(message)]
            overflow = len(note_positions) + 1 - max(1, _COMPACTION_MAX_NOTES)
            if overflow > 0:
                for index in reversed(note_positions[:overflow]):
                    dropped.insert(0, history.pop(index))
            with _CONTEXT_TRIM_LOCK:
                next_index = _CONTEXT_TRIM_STATS["compactions"] + 1
            digest = _compaction_digest(dropped, index=next_index)
            if digest is not None:
                insert_at = 0
                while insert_at < len(history) and _is_compaction_note(history[insert_at]):
                    insert_at += 1
                history.insert(insert_at, digest)
                _note_context_trim(compactions=1)
                # The note itself costs tokens, so re-trim: inserting it after reaching the
                # target could otherwise push the request back over the ceiling, which is the
                # one thing the trimmer exists to prevent. No second digest is generated here —
                # `_drop_oldest_history_block` skips notes, so this only sheds real exchanges,
                # and the note already tells the model that history was summarised away.
                while history and self._estimate_request_input_tokens(
                    [system_message, *history], tools=tools
                ) > target_tokens:
                    if not self._drop_oldest_history_block(history, preserve_recent=preserve_recent):
                        break
                    blocks_dropped += 1

        history = self._ensure_user_anchor(self._drop_until_first_user_message(history), messages[1:])
        _note_context_trim(
            calls=1,
            trims=1,
            blocks_dropped=blocks_dropped,
            tokens_before=tokens_before,
            tokens_after=self._estimate_request_input_tokens([system_message, *history], tools=tools),
        )
        return [system_message, *history]

    def _force_reduce_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        preserve_recent: int = 1,
    ) -> list[dict[str, Any]]:
        if not messages:
            return []
        system_message = messages[0]
        history = list(messages[1:])
        if not self._drop_oldest_history_block(history, preserve_recent=max(0, preserve_recent)):
            return list(messages)
        return [system_message, *history]

    def analyze(
        self,
        state_path: Path,
        action_num: int,
        valid_actions: list[str] | None = None,
        step_env: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        transcript_path: Path | None = None,
        analysis_step: int | None = None,
        transcript_updated: Callable[[str], None] | None = None,
        request_timeout_seconds: float | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> AnalyzerTurnResult | None:
        if not state_path.exists():
            return None
        self._ensure_session(state_path)
        self._step_env_callback = step_env
        self._current_valid_actions = _normalize_valid_actions(valid_actions)

        analyzer_log = transcript_path or (state_path.parent / f"{state_path.stem}_analyzer.txt")
        prompt_log = _resolve_prompt_log_path(state_path)
        current_frame, history_entries = load_runtime_state(state_path)
        user_prompt = self._build_user_prompt(
            action_num,
            valid_actions=valid_actions,
            current_frame=current_frame,
            history_entries=history_entries,
            previous_step_summary=self._last_step_summary,
        )
        display_action_num = _display_action_number(action_num)

        with open(analyzer_log, "a", encoding="utf-8") as f:
            step_label = f"analysis_step={analysis_step} | " if analysis_step is not None else ""
            transcript_header = (
                f"\n--- {step_label}action={display_action_num} | "
                f"{time.strftime('%H:%M:%S')} | tool-agent ---\n"
            )
            f.write(transcript_header)
        transcript_parts = [transcript_header]

        def append_transcript(label: str, content: str) -> None:
            _append_transcript_section(analyzer_log, label, content)
            transcript_parts.append(_render_transcript_section(label, content))
            if transcript_updated is not None:
                transcript_updated("".join(transcript_parts))

        append_transcript("SYSTEM PROMPT", self._system_prompt)
        append_transcript("USER PROMPT", user_prompt)

        previous_history_messages = list(self._history_messages)
        preserve_history = True
        messages: list[dict[str, Any]] = self._trim_messages_for_context(
            [{"role": "system", "content": self._system_prompt}, *self._history_messages, self._build_user_message(user_prompt, current_frame)],
            tools=self._tools(state_path),
            preserve_recent=1,
        )
        step_executed = False
        captured_reasoning = ""
        latest_request_messages: list[dict[str, Any]] | None = None
        latest_request_tools: list[dict[str, Any]] | None = None
        latest_request_tool_choice: str | None = None
        latest_request_index = 0
        turn_started_at = time.monotonic()
        yielded_control_reason: str | None = None

        def control_yield_reason() -> str | None:
            if should_stop is not None:
                try:
                    if should_stop():
                        return "stop_requested"
                except Exception as exc:
                    log.warning("analyzer stop check failed at action %d: %s", display_action_num, exc)
            if self._yield_seconds is not None and (time.monotonic() - turn_started_at) >= self._yield_seconds:
                return "turn_time_budget"
            return None

        try:
            turn_count = 0
            while self._tool_steps is None or turn_count < self._tool_steps:
                yielded_control_reason = control_yield_reason()
                if yielded_control_reason is not None:
                    break
                turn_count += 1
                tools = self._tools(state_path)
                tool_choice = _request_tool_choice(tools)
                messages = self._trim_messages_for_context(messages, tools=tools)
                latest_request_messages = json.loads(json.dumps(messages))
                latest_request_tools = json.loads(json.dumps(tools))
                latest_request_tool_choice = tool_choice
                latest_request_index = turn_count
                _write_prompt_log_snapshot(
                    prompt_log,
                    model_id=self._model.model_id,
                    base_url=self._model.base_url,
                    display_action_num=display_action_num,
                    analysis_step=analysis_step,
                    request_index=turn_count,
                    messages=latest_request_messages,
                    tools=latest_request_tools,
                    tool_choice=tool_choice,
                    transcript="".join(transcript_parts),
                )
                try:
                    request_kwargs: dict[str, Any] = {"tools": tools}
                    if request_timeout_seconds is not None:
                        request_kwargs["request_timeout_seconds"] = request_timeout_seconds
                    if self._save_request_logs:
                        _append_request_snapshot(
                            _resolve_request_log_path(state_path),
                            messages=latest_request_messages,
                            tools=latest_request_tools,
                            event="request",
                            tool_choice=latest_request_tool_choice,
                            analysis_step=analysis_step,
                            action=display_action_num,
                            request_index_within_turn=latest_request_index,
                        )
                    result = self._chat_completion(messages, **request_kwargs)
                    self._accumulate_usage_tokens(result.usage)
                    if self._save_request_logs:
                        _append_request_snapshot(
                            _resolve_request_log_path(state_path),
                            messages=latest_request_messages,
                            tools=latest_request_tools,
                            event="response",
                            tool_choice=latest_request_tool_choice,
                            analysis_step=analysis_step,
                            action=display_action_num,
                            request_index_within_turn=latest_request_index,
                            finish_reason=result.finish_reason,
                        )
                except requests.RequestException as exc:
                    if not _is_context_length_error(exc):
                        raise
                    trimmed_messages = self._trim_messages_for_context(
                        messages,
                        tools=tools,
                        extra_safety_tokens=_CONTEXT_OVERFLOW_RETRY_TRIM_TOKENS,
                    )
                    if trimmed_messages == messages:
                        trimmed_messages = self._force_reduce_messages(messages)
                    if trimmed_messages == messages:
                        raise
                    append_transcript(
                        "ANALYZER STATUS",
                        "context_overflow_recovered: dropped older history after server rejected the request as too long.",
                    )
                    messages = trimmed_messages
                    continue
                raw_reasoning = _extract_reasoning_text(result.message)
                raw_content = _normalize_message_content(result.message.get("content", ""))
                tool_calls = json.loads(json.dumps(result.message.get("tool_calls") or []))
                tool_call_markup_in_text = _contains_tool_call_markup(raw_reasoning, raw_content)
                recovered_tool_calls_from_markup = False
                if not tool_calls and tool_call_markup_in_text:
                    tool_calls = _recover_tool_calls_from_markup(raw_reasoning, raw_content)
                    recovered_tool_calls_from_markup = bool(tool_calls)
                reasoning = _strip_tool_call_markup(raw_reasoning) if tool_call_markup_in_text else raw_reasoning
                content = _strip_tool_call_markup(raw_content) if tool_call_markup_in_text else raw_content
                malformed_argument_errors: list[str] = []
                for tool_call in tool_calls:
                    function = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
                    tool_name = str(function.get("name", "")).strip() or "unknown"
                    raw_arguments = function.get("arguments", "{}")
                    if isinstance(raw_arguments, str):
                        try:
                            json.loads(raw_arguments)
                        except json.JSONDecodeError as exc:
                            malformed_argument_errors.append(f"{tool_name}: invalid JSON arguments ({exc})")
                response_meta = _format_model_response_meta(
                    finish_reason=result.finish_reason,
                    reasoning=reasoning,
                    content=content,
                    tool_calls=tool_calls,
                    tool_call_markup_in_text=tool_call_markup_in_text,
                    recovered_tool_calls_from_markup=recovered_tool_calls_from_markup,
                    malformed_argument_errors=malformed_argument_errors,
                )
                append_transcript(
                    "MODEL RESPONSE META",
                    response_meta,
                )
                assistant_message: dict[str, Any] = {"role": "assistant"}

                if reasoning:
                    captured_reasoning = reasoning
                    append_transcript("THINKING", reasoning)
                    assistant_message["reasoning"] = reasoning

                if not tool_calls:
                    if content:
                        self._update_summarized_knowledge_from_assistant(content)
                        append_transcript("ASSISTANT", content)
                        assistant_message["content"] = content
                    elif reasoning:
                        assistant_message["content"] = None

                    if content or reasoning:
                        messages.append(assistant_message)
                    yielded_control_reason = control_yield_reason()
                    if yielded_control_reason is not None:
                        break
                    followup_prefix = "You have not acted yet. Investigate first. "
                    if tool_call_markup_in_text:
                        followup_prefix = (
                            "You did not call a tool. We detected `<tool_call>` markup inside your reasoning or assistant text, "
                            "so no parsed tool call was executed. On this retry, do not add a note or explanation first. "
                            "Emit exactly one `python` tool call directly as your next response. "
                            "Do not place `<tool_call>` markup inside reasoning, explanation, or notes. "
                        )
                    followup_prompt = (
                        f"{followup_prefix}"
                        "Then investigate and revise your working world model of what the level contains, what actions appear to do, what the current goal seems to be, and what plan looks best. "
                        "If helpful, include short world-model update lines such as `World model:`, `Goal model:`, `Action model:`, `Recent findings:`, `Open questions:`, `Plan:`, or `Cross-level notes:`. "
                        "Call the `python` tool with code that inspects `current_frame`, `previous_frame`, `last_transition`, `history`, or `valid_actions` -- use `current_frame.segmentation` as the primary view, and `.ascii` only for a small specific region -- "
                        "compare `previous_frame` to `current_frame` for the most recent change, "
                        "derives a compact board summary, programs a small search or scorer over candidate actions or short sequences, "
                        "then call `action(actions)` inside Python with the best valid action or ordered batch that your code selected "
                        f"(hard budget: {_MAX_ACTIONS_PER_CALL} actions per turn, at most {_MAX_CLICKS_PER_CALL} of them clicks). "
                        f"{TOOL_CALL_FORMAT_GUIDANCE}"
                    )
                    append_transcript("USER PROMPT", followup_prompt)
                    messages.append({"role": "user", "content": followup_prompt})
                    continue

                if content:
                    self._update_summarized_knowledge_from_assistant(content)
                    # This is the branch that matters for prediction: the reply carries tool calls,
                    # i.e. it is about to act. A prediction written here is graded by the very next
                    # action.
                    self._capture_prediction(content)
                    append_transcript("ASSISTANT", content)
                    assistant_message["content"] = content
                assistant_message["tool_calls"] = tool_calls
                messages.append(assistant_message)

                for tool_index, tool_call in enumerate(tool_calls):
                    function = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
                    tool_name = str(function.get("name", "")).strip()
                    raw_args = function.get("arguments", "{}")
                    try:
                        if isinstance(raw_args, str):
                            arguments = json.loads(raw_args)
                        elif isinstance(raw_args, dict):
                            arguments = json.loads(json.dumps(raw_args))
                        else:
                            arguments = {}
                    except json.JSONDecodeError:
                        arguments = {}
                    rendered_tool_call = _render_tool_call_markup(tool_name, raw_args)
                    append_transcript(
                        f"TOOL CALL: {tool_name}",
                        rendered_tool_call or (json.dumps(arguments, indent=2) if arguments else "{}"),
                    )
                    dispatch = self._dispatch_tool(state_path, tool_name, arguments)
                    if dispatch.step_executed:
                        step_executed = True
                    append_transcript(f"TOOL RESULT: {tool_name}", _render_tool_result_display(dispatch.content))
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.get("id", ""),
                            "content": dispatch.content,
                        }
                    )
                    if dispatch.step_executed:
                        if tool_index < len(tool_calls) - 1:
                            preserve_history = False
                        break
                    yielded_control_reason = control_yield_reason()
                    if yielded_control_reason is not None:
                        if tool_index < len(tool_calls) - 1:
                            preserve_history = False
                        break
                if yielded_control_reason is not None:
                    break
                if step_executed:
                    break

        except requests.RequestException as exc:
            append_transcript("ANALYZER STATUS", f"request_error: {exc}")
            preserve_history = False
            if latest_request_messages is not None:
                _write_prompt_log_snapshot(
                    prompt_log,
                    model_id=self._model.model_id,
                    base_url=self._model.base_url,
                    display_action_num=display_action_num,
                    analysis_step=analysis_step,
                    request_index=latest_request_index,
                    messages=latest_request_messages,
                    tools=latest_request_tools,
                    tool_choice=latest_request_tool_choice,
                    transcript="".join(transcript_parts),
                )
            log.warning("analyzer request failed at action %d: %s", display_action_num, exc)
            return AnalyzerTurnResult(step_executed=False, retryable_failure=True, reasoning=captured_reasoning)
        except Exception as exc:
            append_transcript("ANALYZER STATUS", f"error: {exc}")
            preserve_history = False
            if latest_request_messages is not None:
                _write_prompt_log_snapshot(
                    prompt_log,
                    model_id=self._model.model_id,
                    base_url=self._model.base_url,
                    display_action_num=display_action_num,
                    analysis_step=analysis_step,
                    request_index=latest_request_index,
                    messages=latest_request_messages,
                    tools=latest_request_tools,
                    tool_choice=latest_request_tool_choice,
                    transcript="".join(transcript_parts),
                )
            log.warning("analyzer failed at action %d: %s", display_action_num, exc)
            return None
        finally:
            if preserve_history:
                self._history_messages = self._persistent_history_messages(messages, tools=self._tools(state_path))
            else:
                self._history_messages = previous_history_messages
            self._step_env_callback = None
            self._current_valid_actions = []

        if step_executed:
            status_message = "Step executed."
        elif yielded_control_reason is not None:
            status_message = f"Yielded control to solver: {yielded_control_reason}."
        else:
            status_message = "No action(...) call was captured."

        status = (
            f"model: {self._model.model_id}\n"
            f"base_url: {self._model.base_url}\n"
            f"max_output_tokens: {self._max_output_tokens if self._max_output_tokens is not None else 'server default'}\n"
            f"reply_reserve_tokens: {self._reply_reserve_tokens}\n"
            f"context_budget_tokens: {self._context_budget_tokens}\n"
            f"request_safety_margin_tokens: {self._request_safety_margin_tokens}\n"
            f"tool_output_tokens: {self._tool_output_tokens}\n"
            f"yield_seconds: {self._yield_seconds if self._yield_seconds is not None else 'disabled'}\n"
            f"available_tools: python\n"
            f"python_timeout_seconds: {self._python_timeout}\n"
            f"history_messages: {len(self._history_messages)}\n"
            f"step_executed: {step_executed}\n"
            f"message: {status_message}"
        )
        append_transcript("ANALYZER STATUS", status)
        if latest_request_messages is not None:
            _write_prompt_log_snapshot(
                prompt_log,
                model_id=self._model.model_id,
                base_url=self._model.base_url,
                display_action_num=display_action_num,
                analysis_step=analysis_step,
                request_index=latest_request_index,
                messages=latest_request_messages,
                tools=latest_request_tools,
                tool_choice=latest_request_tool_choice,
                transcript="".join(transcript_parts),
            )
        return AnalyzerTurnResult(
            step_executed=step_executed,
            reasoning=captured_reasoning,
            yielded_control=yielded_control_reason is not None,
        )
