"""Headless Claude Code backend: calls the local `claude` CLI in print mode
instead of a paid API key, so the agent runs on an existing Claude Code
subscription's usage allowance.

Each call is a single stateless turn (tools disabled, no session persistence)
-- all game context is passed explicitly in the prompt text, similar to how
the Duck harness's Python tool starts fresh every call.
"""

import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger("claude_backend")

CLAUDE_BIN = shutil.which("claude") or "claude"

ACTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": [
                "RESET",
                "ACTION1",
                "ACTION2",
                "ACTION3",
                "ACTION4",
                "ACTION5",
                "ACTION6",
                "ACTION7",
            ],
        },
        "x": {"type": "integer", "minimum": 0, "maximum": 63},
        "y": {"type": "integer", "minimum": 0, "maximum": 63},
        "reason": {"type": "string"},
    },
    "required": ["action", "reason"],
    "additionalProperties": False,
}


@dataclass
class ClaudeTurnResult:
    action: str
    x: Optional[int] = None
    y: Optional[int] = None
    reason: str = ""
    cost_usd: float = 0.0
    duration_ms: int = 0
    raw: dict = field(default_factory=dict)
    error: Optional[str] = None


# 90 s was tuned for haiku and is too tight for the bigger models. On a 2026-08-30 opus run of
# sk48, actions took 60-75 s and lengthened as the prompt grew: two of the first eighteen burned
# all three attempts on timeouts, and the caller silently substituted a fallback action. That is
# worse than a slow run, because the resulting trace is a mix of model decisions and harness
# guesses with nothing in the output marking which is which.
#
# Scale with the model rather than picking one number: haiku is quick, opus thinks. Override with
# CLAUDE_TURN_TIMEOUT_S when a specific run needs something else.
_DEFAULT_TIMEOUT_S = {"haiku": 90.0, "sonnet": 180.0, "opus": 300.0}


def default_timeout_s(model: str) -> float:
    override = os.environ.get("CLAUDE_TURN_TIMEOUT_S", "").strip()
    if override:
        try:
            return float(override)
        except ValueError:
            pass
    key = str(model or "").strip().lower()
    for name, value in _DEFAULT_TIMEOUT_S.items():
        if name in key:
            return value
    return 180.0


def ask_claude(
    prompt: str,
    model: str = "haiku",
    system_prompt: Optional[str] = None,
    timeout_s: Optional[float] = None,
    max_retries: int = 2,
) -> ClaudeTurnResult:
    """Send one stateless prompt to headless Claude Code and parse a structured action.

    Uses stdin for the prompt (avoids Windows command-line length limits),
    `--tools ""` to disable all tool use (fast, no side effects, no permission
    prompts), and `--json-schema` to force a strictly-typed JSON response.
    The (static, identical every turn) `system_prompt` is passed separately via
    `--append-system-prompt` so its content can be cache-hit across turns.

    `timeout_s=None` picks a per-model default: a timeout that fires does not
    fail loudly, it hands the caller a fallback action that looks like a model
    decision in the log.
    """
    if timeout_s is None:
        timeout_s = default_timeout_s(model)
    cmd = [
        CLAUDE_BIN,
        "-p",
        "--output-format",
        "json",
        "--tools",
        "",
        "--no-session-persistence",
        "--model",
        model,
        "--json-schema",
        json.dumps(ACTION_JSON_SCHEMA),
    ]
    if system_prompt:
        cmd += ["--append-system-prompt", system_prompt]

    last_error = None
    for attempt in range(1, max_retries + 2):
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            last_error = f"timeout after {timeout_s}s (attempt {attempt})"
            logger.warning(last_error)
            continue

        if proc.returncode != 0:
            last_error = f"claude exited {proc.returncode}: {proc.stderr[:500]}"
            logger.warning(last_error)
            continue

        try:
            envelope = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            last_error = f"bad envelope JSON: {e}; stdout[:300]={proc.stdout[:300]!r}"
            logger.warning(last_error)
            continue

        if envelope.get("is_error"):
            last_error = f"claude reported error: {envelope.get('result')}"
            logger.warning(last_error)
            continue

        result_text = envelope.get("result", "")
        try:
            action_obj = json.loads(result_text)
        except json.JSONDecodeError as e:
            last_error = f"bad action JSON in result: {e}; result[:300]={result_text[:300]!r}"
            logger.warning(last_error)
            continue

        return ClaudeTurnResult(
            action=action_obj.get("action", "ACTION5"),
            x=action_obj.get("x"),
            y=action_obj.get("y"),
            reason=action_obj.get("reason", ""),
            cost_usd=envelope.get("total_cost_usd", 0.0),
            duration_ms=envelope.get("duration_ms", 0),
            raw=envelope,
        )

    return ClaudeTurnResult(action="ACTION5", reason="fallback: backend failed", error=last_error)
