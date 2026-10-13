"""Lean openers: stop repeating the standing tool rules in every turn's user message.

kaggle_submission_franzen lever `lean` (2026-10-12), after the user asked for "less prompting the model". Every
opener Franzen's harness builds ends with the same ten reminder lines: the tool's globals, compact output, how to
diff frames, batch your actions, the tool-call format, MOUSE arguments. All ten restate rules the system prompt
already gives. They were in all 609 openers sampled from six sched+notes game logs, ~1,400 characters (~430
tokens) each time. Because every opener stays in history, they were 13-15% of a full late-game context
(~14-17K of ~113K tokens) in three of those games, room that would otherwise hold the model's own reasoning and
results before the trimmer drops them. The game's first opener keeps them; every later opener drops them.

Cache-safe: an opener is shortened when it is built, before it is ever sent, so no cached prefix changes. Lines
are removed only on an exact match, so an opener the harness words differently passes through untouched (the
validator checks that every line below still occurs in the patched harness's opener).

Inert unless ARC3_LEAN_OPENERS is on; tool_agent.py calls install() at import when it is.
"""
from __future__ import annotations

import threading
from typing import Any

# exact lines from Franzen's patched _build_user_prompt, as they reached the model in our sched+notes rerun4 logs
STANDING_LINES = (
    "Only tool: `python`. It receives `current_frame`, `previous_frame`, `history`, `transitions`, "
    "`last_transition`, `valid_actions`, `last_action_call_result`, `frame_diff(before, after)`, and "
    "`action(actions)`.",
    "Only letter-coded board views and lightweight metadata are exposed; raw numeric color IDs are not available.",
    "Keep tool output compact: use `current_frame.segmentation` as the primary view, and `current_frame.ascii` "
    "only for a small specific region; never print full boards.",
    "For the most recent change, compare `previous_frame` to `current_frame`, or `last_transition.before_frame` "
    "to `last_transition.after_frame`; `history[-1].frame` is the current frame, not the previous one.",
    "Use Python to inspect the evidence from the newest history, and search or score candidate actions or short "
    "sequences against the current goal as you currently understand it.",
    "Focus on what changed most recently in `history`, update the target environment change if needed, and "
    "separate gameplay-object changes from HUD-only changes.",
    "When ready, call `action(actions)` from inside the `python` tool with the best valid action or ordered batch "
    "selected by your code. If your code has found a reliable short sequence, prefer batching it in one call.",
    "You may call `action(actions)` more than once in one Python snippet if your search or control loop needs it.",
    "When calling `python`, emit exactly the tool-call format shown elsewhere in this prompt for this model. Use "
    "only that format; do not add markdown fences, prose wrappers, or alternate tool-call syntax. Do not quote or "
    "place tool-call markup inside explanatory text; when you decide to call the tool, emit the tool call itself.",
    "If you use MOUSE, include integer row and col arguments.",
)
_STANDING = frozenset(STANDING_LINES)

_LOCK = threading.Lock()
STATS = {"full_openers": 0, "lean_openers": 0, "lines_removed": 0, "chars_removed": 0, "errors": 0, "last_error": ""}
# the counters live in this process only, so the run's log carries them: one line per LOG_EVERY lean openers
LOG_EVERY = 500


def _bump(key: str, value: int = 1) -> None:
    with _LOCK:
        STATS[key] += value


def lean(prompt: str) -> tuple[str, int, int]:
    """(the opener without its standing lines, lines removed, characters removed)."""
    kept, removed, chars = [], 0, 0
    for line in prompt.split("\n"):
        if line in _STANDING:
            removed += 1
            chars += len(line) + 1
        else:
            kept.append(line)
    return "\n".join(kept), removed, chars


def install(cls: type, log: Any = None) -> None:
    """Wrap ToolAgent's opener builder. Install it before the other prompt levers, so it sees Franzen's text and the
    lines they append are never candidates. Idempotent per class."""
    if getattr(cls, "_lean_openers_installed", False):
        return
    inner = cls._build_user_prompt

    def _build_user_prompt(self, action_num, *args, **kwargs):
        prompt = inner(self, action_num, *args, **kwargs)
        # the game's first opener (action_num 0, Franzen's "Ground yourself" turn) keeps every line
        if not action_num:
            _bump("full_openers")
            return prompt
        try:
            text, removed, chars = lean(prompt)
        except Exception as exc:              # a shorter prompt is never worth breaking a turn for
            _bump("errors")
            STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return prompt
        _bump("lean_openers")
        _bump("lines_removed", removed)
        _bump("chars_removed", chars)
        # warning, not info: the run's logger drops info (the rawhist lesson)
        if log is not None and STATS["lean_openers"] % LOG_EVERY == 0:
            log.warning("lean openers: %d lean, %d full, %d lines / %d chars removed, %d errors (%s)",
                        STATS["lean_openers"], STATS["full_openers"], STATS["lines_removed"], STATS["chars_removed"],
                        STATS["errors"], STATS["last_error"] or "none")
        return text

    _build_user_prompt.__qualname__ = "lean_prompts._build_user_prompt"
    _build_user_prompt.__wrapped__ = inner
    cls._build_user_prompt = _build_user_prompt
    cls._lean_openers_installed = True
    if log is not None:
        log.warning("lean openers: installed (ARC3_LEAN_OPENERS on, %d standing lines)", len(STANDING_LINES))
