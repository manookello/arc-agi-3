"""Eviction-time compaction: when history must be cut, cut the oldest turns' thinking before the turns.

kaggle_submission_franzen lever `compact`. Franzen's trimmer waits until the context passes ~118K tokens, then
drops the oldest messages whole until ~59K remain. In franzen_baseline_eval_v1 (dc22) that happened 6 times
in 2 h, 110K -> 50K each time, and the model's own reasoning was 53% of the context. So each eviction throws
away whole turns -- what was tried, what the code printed -- to make room, mostly, for old thinking.

At an eviction, and only then (the cached prefix is lost anyway, so this costs no extra prefill), this
lever compacts the history first:
  * the newest KEEP_REASONING_TOKENS of reasoning, and the newest KEEP_IMAGES board images, stay verbatim;
  * older assistant turns keep their tool calls (the code the model ran) and lose their thinking; a turn
    left with nothing gets a one-line stub;
  * older user openers keep their text and lose their images;
  * tool results are untouched;
then drains to the trimmer's own post-eviction target, so evictions do not become more frequent. The same
token budget then holds several times as many turns of facts. It is the compaction that OpenAI and ARC's
Astra write-up credit for large gains, done without a model-written summary (Franzen found summaries no
better). Recent reasoning stays, which Franzen found load-bearing.

Inert unless ARC3_EVICTION_COMPACTION is on; tool_agent.py calls install() at import when it is.
"""
from __future__ import annotations

import json
import threading
from typing import Any

KEEP_REASONING_TOKENS = 24_000
KEEP_IMAGES = 4
KEEP_FULL_OPENERS = 4
BOILERPLATE_SHARE = 0.5      # an opener line repeated in at least this share of openers is boilerplate
CHARS_PER_TOKEN = 3.3
STUB = "[thinking from this earlier turn omitted at a context eviction; its tool calls and results are kept]"
IMAGE_NOTE = "[board image omitted at a context eviction]"
BOILERPLATE_NOTE = "[standing instructions omitted here; they are unchanged in the newest messages]"
REPORT_SUFFIX = "_compaction.json"
STATE_SUFFIX = "_tool_runtime_state.json"

_LOCK = threading.Lock()
STATS = {"compactions": 0, "reasoning_chars_stripped": 0, "images_stripped": 0, "stubs": 0, "boilerplate_chars_stripped": 0,
         "messages_kept_plain": 0, "messages_kept_compacted": 0, "errors": 0, "last_error": ""}


def _is_image(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image")


def _reasoning(msg: dict) -> str:
    for key in ("reasoning_content", "reasoning"):
        value = msg.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _text_lines(msg: dict) -> list[str]:
    content = msg.get("content")
    if isinstance(content, str):
        return content.split("\n")
    return [ln for p in content or [] if isinstance(p, dict) and p.get("type") == "text"
            for ln in str(p.get("text", "")).split("\n")]


def boilerplate_lines(messages: list[dict]) -> set[str]:
    """Opener lines repeated verbatim in at least BOILERPLATE_SHARE of the user messages: the standing
    instructions every turn restates. Lines that carry the turn's own facts (actions, outcomes, step) vary."""
    users = [m for m in messages[1:] if m.get("role") == "user"]
    if len(users) < 4:
        return set()
    seen: dict[str, int] = {}
    for msg in users:
        for line in set(_text_lines(msg)):
            if len(line.strip()) >= 25:
                seen[line] = seen.get(line, 0) + 1
    return {line for line, n in seen.items() if n >= BOILERPLATE_SHARE * len(users)}


def _strip_boilerplate(msg: dict, boiler: set[str]) -> tuple[dict, int]:
    content = msg.get("content")
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
    removed, new_parts = 0, []
    for p in parts:
        if isinstance(p, dict) and p.get("type") == "text":
            lines = str(p.get("text", "")).split("\n")
            kept = [ln for ln in lines if ln not in boiler]
            removed += sum(len(ln) + 1 for ln in lines if ln in boiler)
            if len(kept) != len(lines):
                kept.append(BOILERPLATE_NOTE)
            new_parts.append({**p, "text": "\n".join(kept)})
        else:
            new_parts.append(p)
    if not removed:
        return msg, 0
    return {**msg, "content": new_parts[0]["text"] if isinstance(content, str) else new_parts}, removed


def compact(messages: list[dict], keep_reasoning_tokens: int = KEEP_REASONING_TOKENS,
            keep_images: int = KEEP_IMAGES, keep_full_openers: int = KEEP_FULL_OPENERS) -> tuple[list[dict], dict[str, int]]:
    """messages[0] is the system message. Returns a new list (inputs are not mutated) and what was stripped."""
    out = list(messages)
    budget = keep_reasoning_tokens * CHARS_PER_TOKEN
    kept_chars, images_seen, stripping, openers_seen = 0, 0, False, 0
    boiler = boilerplate_lines(messages)
    stats = {"reasoning_chars_stripped": 0, "images_stripped": 0, "stubs": 0, "boilerplate_chars_stripped": 0}
    for i in range(len(out) - 1, 0, -1):
        msg = out[i]
        role = msg.get("role")
        if role == "assistant":
            reasoning = _reasoning(msg)
            if not reasoning:
                continue
            if not stripping and kept_chars + len(reasoning) <= budget:
                kept_chars += len(reasoning)
                continue
            stripping = True          # everything older than the kept window loses its thinking
            new = {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}
            if not new.get("tool_calls") and not new.get("content"):
                new["content"] = STUB
                stats["stubs"] += 1
            stats["reasoning_chars_stripped"] += len(reasoning)
            out[i] = new
        elif role == "user":
            openers_seen += 1
            if openers_seen <= keep_full_openers:
                # the newest openers stay exactly as the model last saw them; their images use up the budget
                if isinstance(msg.get("content"), list):
                    images_seen += sum(1 for p in msg["content"] if _is_image(p))
                continue
            if boiler:
                msg, removed = _strip_boilerplate(msg, boiler)
                stats["boilerplate_chars_stripped"] += removed
            if isinstance(msg.get("content"), list):
                images = [p for p in msg["content"] if _is_image(p)]
                if images and images_seen + len(images) > keep_images:
                    images_seen = keep_images
                    msg = {**msg, "content": [p for p in msg["content"] if not _is_image(p)]
                           + [{"type": "text", "text": IMAGE_NOTE}]}
                    stats["images_stripped"] += len(images)
                else:
                    images_seen += len(images)
            out[i] = msg
    return out, stats


def _report(agent: Any, entry: dict[str, Any]) -> None:
    state = agent.__dict__.setdefault("_compaction", {"file": None, "events": []})
    state["events"].append(entry)
    runtime_dir = getattr(agent, "_session_runtime_dir", None)
    if runtime_dir is None or not state["file"]:
        return
    try:
        (runtime_dir / state["file"]).write_text(json.dumps({"events": state["events"], "stats": dict(STATS)}, indent=1),
                                                encoding="utf-8")
    except Exception:            # an artifact, never worth interrupting a game for
        pass


def install(cls: type, log: Any = None) -> None:
    """Wrap ToolAgent's trimmer (and session start, for the per-game report). Idempotent per class."""
    if getattr(cls, "_compaction_installed", False):
        return
    inner_trim = cls._trim_messages_for_context
    inner_session = cls._ensure_session

    def _trim_messages_for_context(self, messages, *args, **kwargs):
        result = inner_trim(self, messages, *args, **kwargs)
        if len(result) == len(messages) or len(messages) < 3:
            return result                        # nothing evicted: the prefix is intact, leave it alone
        try:
            compacted, stats = compact(messages)
            if not any(stats.values()):
                return result
            drained = inner_trim(self, compacted, *args, **{**kwargs, "force_drain": True})
            if len(drained) < 2:
                return result
            with _LOCK:
                STATS["compactions"] += 1
                STATS["reasoning_chars_stripped"] += stats["reasoning_chars_stripped"]
                STATS["images_stripped"] += stats["images_stripped"]
                STATS["stubs"] += stats["stubs"]
                STATS["boilerplate_chars_stripped"] += stats["boilerplate_chars_stripped"]
                STATS["messages_kept_plain"] += len(result)
                STATS["messages_kept_compacted"] += len(drained)
            _report(self, {"before": len(messages), "plain_trim_kept": len(result), "compacted_kept": len(drained),
                           **stats})
            if log is not None:
                log.info("compaction: eviction keeps %d messages (plain trim: %d)", len(drained), len(result))
            return drained
        except Exception as exc:
            with _LOCK:
                STATS["errors"] += 1
                STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return result

    def _ensure_session(self, state_path):
        before = getattr(self, "_session_runtime_dir", None)
        inner_session(self, state_path)
        state = self.__dict__.get("_compaction")
        if state is None or getattr(self, "_session_runtime_dir", None) != before:
            state = {"file": None, "events": []}
            self.__dict__["_compaction"] = state
        if not state["file"]:
            name = getattr(state_path, "name", str(state_path))
            stem = name[:-len(STATE_SUFFIX)] if name.endswith(STATE_SUFFIX) else name.rsplit(".", 1)[0]
            state["file"] = stem + REPORT_SUFFIX

    _trim_messages_for_context.__qualname__ = "compaction._trim_messages_for_context"
    _trim_messages_for_context.__wrapped__ = inner_trim
    _ensure_session.__qualname__ = "compaction._ensure_session"
    cls._trim_messages_for_context = _trim_messages_for_context
    cls._ensure_session = _ensure_session
    cls._compaction_installed = True
    if log is not None:
        log.info("compaction: installed (ARC3_EVICTION_COMPACTION on)")
