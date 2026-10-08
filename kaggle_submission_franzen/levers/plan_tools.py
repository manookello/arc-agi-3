"""Host side of two levers (2026-10-08), from the review of Csaky's arena code and the "blueprint" ideas.

Lever `brief` (switch ARC3_BRIEF_TURNS). Csaky's adaptive thinking, made cache-safe. In our rerun-profile traces
43% of turns, and 35% of generated tokens (2,047 per turn against 2,801), come right after a turn whose actions all
changed the play area without a level change, a death or a guard stop: the plan is working. Csaky switched
reasoning_effort per request on those turns, but Flash-Next's chat template writes the effort instruction at the
very start of the system message, so any per-request switch misses the whole prefix cache (the `longhist`
failure: reuse 93% -> 72%). SGLang's thinking-budget processor is not applied on the NEXTN path we serve. What is
left is one line at the END of that turn's opener, which leaves the cached prefix intact. It is a nudge, not a
cap: the model may still think at length, and it is told to where the board surprised it. At most MAX_STREAK
nudged turns in a row, so the model gets an unprompted turn regularly. A checked plan that stopped or falsified
its goal (lever `checkplan`, below) counts as a surprise.

Lever `checkplan` (switch ARC3_CHECKED_PLANS, plus patches/checkplan.patch for the sandbox helpers). This side
only appends CHECKPLAN_PROMPT, which describes the helpers, to the system prompt when the agent is built, before any
request, so it is part of the cached prefix from the first turn.
"""
from __future__ import annotations

import threading
from typing import Any

MAX_STREAK = 3
BRIEF_LINE = (
    "\n\nThe previous actions changed the board without ending the attempt or the level. If they did what you "
    "expected, keep this turn's reasoning short and continue your plan; reason in depth only about anything that "
    "differs from what you expected."
)
# printed by the sandbox helpers (levers/checked_plans.snippet) when a checked plan meets a surprise
SURPRISE_MARKERS = ("[checked_plan] stopped", "[checked_plan] goal falsified", "[checked_plan] refused")

CHECKPLAN_PROMPT = (
    "Checked plans (optional; plain action() is unchanged and is the right tool for probes):\n"
    "- If you write a simulator `step(board, action) -> board` (board = current_frame.ascii.splitlines(), a list "
    "of row strings; action as transitions record it, e.g. 'UP' or 'MOUSE(row=8, col=53)'), two helpers use it "
    "without spending any of your tokens.\n"
    "- `assay(step)` replays every recorded move of the current level through step() and returns how many it "
    "predicts and the first mismatch. Cells within 4 of the edge and cells that change on most moves (timers, "
    "counters) are interface: they are reported separately and never count as a mismatch.\n"
    "- `checked_plan(actions, step, goal=None)` runs a plan one action at a time and stops at the first action "
    "whose board differs from step()'s prediction inside the play area, so a wrong model costs one action, not "
    "the whole plan. It refuses (and runs nothing) when assay(step) explains under 90% of this level's recorded "
    "moves.\n"
    "- Pass `goal(board) -> bool` for the board you expect to win. If every action matches step() and the final "
    "board satisfies goal() but the level does not advance, your movement rules held and the goal is what is "
    "wrong: revise the goal, not step()."
)

STATS: dict[str, Any] = {"brief_turns": 0, "full_turns": 0, "reasons": {}, "prompts_extended": 0, "errors": 0,
                         "last_error": ""}
_LOCK = threading.Lock()


def _bump(key: str, reason: str | None = None) -> None:
    with _LOCK:
        STATS[key] = STATS.get(key, 0) + 1
        if reason:
            STATS["reasons"][reason] = STATS["reasons"].get(reason, 0) + 1


def _text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    parts = [p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text"]
    return "\n".join(str(p) for p in parts)


def plan_surprised(agent: Any) -> bool:
    """A checked plan stopped, was refused or falsified its goal since the last turn's opener (tool results only)."""
    for message in reversed(getattr(agent, "_history_messages", None) or []):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user":
            break                      # the previous turn's opener: everything after it is that turn's work
        if role == "tool" and any(marker in _text(message) for marker in SURPRISE_MARKERS):
            return True
    return False


def full_reason(summary: dict[str, Any] | None, agent: Any, streak: int) -> str | None:
    """Why this turn gets no nudge, or None when the previous turn's actions all went the way of a working plan."""
    if not summary or summary.get("stale"):
        return "no_summary"
    try:
        executed = int(summary.get("executed_count") or 0)
    except (TypeError, ValueError):
        executed = 0
    if executed < 1:
        return "no_action"
    if summary.get("level_transition") or summary.get("level_completed") or summary.get("run_complete"):
        return "level_change"
    if summary.get("game_over"):
        return "game_over"
    # gameplay_changed is ANY over the turn's actions; a no-op inside a batch shows up as a no-op guard stop, and an
    # action after an ineffective one as a stale-state guard stop, so no stop + changed means every action changed
    if not summary.get("gameplay_changed"):
        return "no_change"
    if summary.get("no_op_stops") or summary.get("guard_stops"):
        return "guard_stop"
    if plan_surprised(agent):
        return "plan_surprise"
    if streak >= MAX_STREAK:
        return "streak"
    return None


def on_prompt(agent: Any, prompt: str, kwargs: dict[str, Any]) -> str:
    streak = agent.__dict__.get("_brief_streak", 0)
    reason = full_reason(kwargs.get("previous_step_summary"), agent, streak)
    if reason is None:
        agent.__dict__["_brief_streak"] = streak + 1
        _bump("brief_turns")
        return prompt + BRIEF_LINE
    agent.__dict__["_brief_streak"] = 0
    _bump("full_turns", reason)
    return prompt


def install_brief(cls: type, log: Any = None) -> None:
    """Wrap ToolAgent's prompt builder. Idempotent per class."""
    if getattr(cls, "_brief_installed", False):
        return
    inner = cls._build_user_prompt

    def _build_user_prompt(self, action_num, *args, **kwargs):
        prompt = inner(self, action_num, *args, **kwargs)
        try:
            return on_prompt(self, prompt, kwargs)
        except Exception as exc:          # a nudge is never worth breaking a turn for
            _bump("errors")
            STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return prompt

    _build_user_prompt.__qualname__ = "plan_tools._build_user_prompt"
    _build_user_prompt.__wrapped__ = inner
    cls._build_user_prompt = _build_user_prompt
    cls._brief_installed = True
    if log is not None:
        log.warning("brief: installed (ARC3_BRIEF_TURNS on, at most %d nudged turns in a row)", MAX_STREAK)


def install_checkplan_prompt(cls: type, log: Any = None) -> None:
    """Append CHECKPLAN_PROMPT to every agent's system prompt when it is built. Idempotent per class."""
    if getattr(cls, "_checkplan_installed", False):
        return
    inner = cls.__init__

    def __init__(self, *args, **kwargs):
        inner(self, *args, **kwargs)
        try:
            if CHECKPLAN_PROMPT not in self._system_prompt:
                self._system_prompt = self._system_prompt.rstrip("\n") + "\n\n" + CHECKPLAN_PROMPT
                _bump("prompts_extended")
        except Exception as exc:
            _bump("errors")
            STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]

    __init__.__qualname__ = "plan_tools.__init__"
    __init__.__wrapped__ = inner
    cls.__init__ = __init__
    cls._checkplan_installed = True
    if log is not None:
        log.warning("checkplan: installed (ARC3_CHECKED_PLANS on; assay/checked_plan described in the system prompt)")
