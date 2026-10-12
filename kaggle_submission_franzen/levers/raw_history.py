"""Raw history: keep the model's own reply text in the conversation, not the harness's normalized copy.

kaggle_submission_franzen lever `rawhist`, a port of history.py from amosokello451/franzen-history-screen (2026-10-10).
The harness stores each assistant reply after _normalize_message_content: think tags removed, blank lines dropped,
ends stripped. The next request then renders text that differs from the tokens the model generated, so the server's
prefix cache misses from the first changed line of the previous reply onward, and that reply's reasoning is prefilled
again. In the screen, normalization changed all 842 of the control's replies; with the raw text, prefix reuse rose
from 93.0% to 95.1% and uncached prefill fell 30% (~1,100 tokens per turn). It drew 52 vs 42 levels in its one
35-min pair (paired t ~1.8): promising, not established.

A field is restored only when the harness stored exactly the normalized form of what the server returned, so stubs
(repetition, dead reasoning), messages whose tool-call markup was stripped from the text, and anything a later
change rewrote are left alone. Only think tags are taken out of the restored text.

Inert unless ARC3_RAW_HISTORY is on; tool_agent.py calls install() at import when it is.
"""
from __future__ import annotations

import copy
import threading
from typing import Any

RAW_KEY = "_raw_history_reply"
GAME_KEY = "_raw_history_game"

_LOCK = threading.Lock()
STATS = {"replies": 0, "assistant_appends": 0, "fields_restored": 0, "markup_skipped": 0, "errors": 0,
         "last_error": ""}
# the counters live in this process only, so the run's log carries them: one line per LOG_EVERY assistant appends
LOG_EVERY = 500


def _bump(key: str, value: int = 1) -> None:
    with _LOCK:
        STATS[key] += value


def restore(message: dict[str, Any], raw: dict[str, Any], module: Any) -> tuple[dict[str, Any], int]:
    """(the message with every field the harness only normalized put back to the server's text, fields changed).
    `module` is tool_agent, whose own normalizer decides what counts as unmodified."""
    result = copy.deepcopy(message)
    reasoning = raw.get("reasoning")
    if reasoning in (None, ""):
        reasoning = raw.get("reasoning_content", "")
    content = raw.get("content", "")
    norm = module._normalize_message_content
    if module._contains_tool_call_markup(norm(reasoning), norm(content)):
        _bump("markup_skipped")
        return result, 0
    changed = 0
    for key, value in [("content", content)] + [(k, reasoning) for k in module._reasoning_history_keys()]:
        if not isinstance(value, str) or not value.strip():
            continue
        normalized = norm(value)
        if not normalized or key not in result or result[key] != normalized:
            continue
        clean = module._THINK_TAG_RE.sub("", value)
        if clean != result[key]:
            result[key] = clean
            changed += 1
    return result, changed


def install(cls: type, log: Any = None) -> None:
    """Wrap ToolAgent's chat call (keep the reply as the server sent it), the history append (restore it) and the
    session reset (forget it on a new game). Idempotent per class."""
    if getattr(cls, "_raw_history_installed", False):
        return
    import sys

    module = sys.modules[cls.__module__]
    inner_chat = cls._chat_completion
    inner_append = cls._append_context_message
    inner_session = cls._ensure_session

    def _chat_completion(self, *args, **kwargs):
        self.__dict__.pop(RAW_KEY, None)
        # the inner call is looked up on the wrapper, so the validator can put a fake server underneath
        result = _chat_completion.__wrapped__(self, *args, **kwargs)
        message = getattr(result, "message", None)
        if isinstance(message, dict):
            self.__dict__[RAW_KEY] = copy.deepcopy(message)
            _bump("replies")
        return result

    def _append_context_message(self, messages, message):
        raw = self.__dict__.pop(RAW_KEY, None) if isinstance(message, dict) and message.get("role") == "assistant" else None
        if raw is not None:
            _bump("assistant_appends")
            try:
                message, changed = restore(message, raw, module)
                if changed:
                    _bump("fields_restored", changed)
            except Exception as exc:
                _bump("errors")
                STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
            # warning, not info: the run's logger drops info, so the 10-11 richmem run printed none of these
            if log is not None and STATS["assistant_appends"] % LOG_EVERY == 0:
                log.warning("raw-history: %d assistant appends, %d fields restored, %d markup skipped, %d errors (%s)",
                         STATS["assistant_appends"], STATS["fields_restored"], STATS["markup_skipped"],
                         STATS["errors"], STATS["last_error"] or "none")
        return inner_append(self, messages, message)

    def _ensure_session(self, state_path):
        key = str(state_path)
        if self.__dict__.get(GAME_KEY) != key:
            self.__dict__.pop(RAW_KEY, None)
            self.__dict__[GAME_KEY] = key
        return inner_session(self, state_path)

    _chat_completion.__qualname__ = "raw_history._chat_completion"
    _chat_completion.__wrapped__ = inner_chat
    _append_context_message.__qualname__ = "raw_history._append_context_message"
    _append_context_message.__wrapped__ = inner_append
    _ensure_session.__qualname__ = "raw_history._ensure_session"
    _ensure_session.__wrapped__ = inner_session
    cls._chat_completion = _chat_completion
    cls._append_context_message = _append_context_message
    cls._ensure_session = _ensure_session
    cls._raw_history_installed = True
    if log is not None:
        log.warning("raw-history: installed (ARC3_RAW_HISTORY on)")
