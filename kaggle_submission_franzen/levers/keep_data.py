"""Kept data: literal data the model types into a python snippet carries over to its later calls on the same level.

kaggle_submission_franzen lever `keepdata` (2026-10-17, the user's "persistent memory ... and tools"). Every python
call runs in a fresh sandbox. Upstream keeps the model's functions (ARC3_PERSISTENT_FUNCTIONS, game scope) but never
its data, and the model notices ("BTN and DELTA dicts were defined in a previous snippet but not inside a retained
function, so they may not persist", vc33, levelnotes rerun v1). Measured on that run's 4,468 python calls: 48
NameErrors on a name an earlier call assigned, and ~330 functions refused retention because they read snippet data
(unavailable dependencies: DIRS, G, blk, ...).

What is kept: a top-level assignment whose value is a literal (ast.literal_eval accepts the expression: a dict, list,
tuple, set, number or string written out with no computed parts), stored as its repr when that round-trips through
literal_eval, at most ITEM_CHARS each and TOTAL_CHARS in all (oldest dropped first). In-place edits to kept data are
kept too. A later top-level assignment of a computed value, a def or an import under the name, or `del`, drops it,
so a value derived from an old board is never restored. Names the harness provides are never kept. Retained
functions may read kept data. The pool is cleared at each level transition, where typed-in coordinates go stale.

The sandbox half is patches/keepdata.patch (the sandbox child sees no env switch, so it collects whenever the host
passes a pool). This module is the host half: the pool lives on the agent, and nothing is restored unless
ARC3_KEEP_DATA is on.
"""
from __future__ import annotations

import os
import re
import threading
from typing import Any

ENV = "ARC3_KEEP_DATA"
ITEM_CHARS = 1500
TOTAL_CHARS = 6000
MAX_NAMES = 24
PROMPT = (
    "Kept data: a top-level assignment of literal data in a python snippet (a dict, list, tuple, set, number or string "
    "written out with no computed parts, e.g. MOVES = {'UP': (-1, 0)}) is restored in your later python calls on the "
    "same level, and retained functions may read it. Computed values are not kept. Use it for tables you would "
    "otherwise retype, such as what each control does or the coordinates of buttons; reassign it when the board "
    "contradicts it.")
CLEARED = "Your kept data was cleared at this level transition; re-enter only what the new level confirms."
STATS: dict[str, Any] = {"calls_restored": 0, "names_kept": 0, "names_dropped": 0, "level_clears": 0,
                         "pool_names_max": 0, "pool_chars_max": 0, "prompts_extended": 0, "errors": 0, "last_error": ""}
_LOCK = threading.Lock()
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*$")


def on() -> bool:
    return os.environ.get(ENV, "").strip().lower() in {"1", "true", "on", "yes"}


def _bump(key: str, value: int = 1) -> None:
    with _LOCK:
        STATS[key] += value


def _fail(exc: Exception) -> None:
    _bump("errors")
    STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]


def _pool(agent: Any) -> dict[str, str]:
    pool = agent.__dict__.get("_kept_data")
    if not isinstance(pool, dict):
        pool = {}
        agent.__dict__["_kept_data"] = pool
    return pool


def restore(agent: Any) -> dict[str, str] | None:
    """The pool to hand to the next sandbox, or None (lever off: the sandbox then keeps nothing)."""
    if not on():
        return None
    try:
        pool = dict(_pool(agent))
        if pool:
            _bump("calls_restored")
        return pool
    except Exception as exc:
        _fail(exc)
        return None


def record(agent: Any, sandbox_result: dict[str, Any], payload: dict[str, Any]) -> None:
    """Take the sandbox's pool back and tell the model what changed (a note in the tool result, like the
    function-retention note). A sandbox that died or timed out reports no pool, and the old one stands."""
    if not on() or not isinstance(sandbox_result, dict) or sandbox_result.get("kept_data") is None:
        return
    try:
        old = _pool(agent)
        kept: dict[str, str] = {}
        for item in sandbox_result.get("kept_data") or []:
            name, text = str(item[0]), str(item[1])
            if _NAME.match(name) and len(text) <= ITEM_CHARS:
                kept[name] = text
        while kept and (len(kept) > MAX_NAMES or sum(map(len, kept.values())) > TOTAL_CHARS):
            kept.pop(next(iter(kept)))
        changed = [n for n in sandbox_result.get("kept_data_changed") or [] if n in kept]
        dropped = sorted(n for n in old if n not in kept)
        agent.__dict__["_kept_data"] = kept
        _bump("names_kept", len([n for n in changed if n not in old]))
        _bump("names_dropped", len(dropped))
        with _LOCK:
            STATS["pool_names_max"] = max(STATS["pool_names_max"], len(kept))
            STATS["pool_chars_max"] = max(STATS["pool_chars_max"], sum(map(len, kept.values())))
        notes = []
        if changed:
            notes.append("Kept your data " + ", ".join(changed) + " for later Python calls on this level.")
        if dropped:
            notes.append("Your data " + ", ".join(dropped) + " is no longer kept (reassigned to a computed value, "
                         "deleted, or over the size limit).")
        if notes:
            payload["data_retention"] = " ".join(notes)
    except Exception as exc:
        _fail(exc)


def describe(text: str) -> str:
    """'dict, 8 items' for one kept repr, without evaluating it."""
    head = text[:1]
    kind = {"{": "dict" if ":" in text else "set", "[": "list", "(": "tuple", "'": "str", '"': "str"}.get(head)
    return kind or ("number" if re.match(r"-?[\d.]", text) else "value")


def context(agent: Any) -> str:
    """Opener lines naming the kept data (and a clear notice), appended after the retained-functions line. The
    opener is the end of the context, so the cached prefix is untouched."""
    if not on():
        return ""
    try:
        parts = []
        notice = agent.__dict__.pop("_kept_data_notice", "")
        if notice:
            parts.append(notice)
        pool = _pool(agent)
        if pool:
            parts.append("Your kept data from earlier Python calls on this level (restored in every call): "
                         + ", ".join(f"{n} ({describe(t)})" for n, t in pool.items())
                         + ". Reassign any entry the board contradicts.")
        return "\n\n" + "\n".join(parts) if parts else ""
    except Exception as exc:
        _fail(exc)
        return ""


def install(cls: type, log: Any = None) -> None:
    """Describe kept data in the system prompt when an agent is built (before any request, so it is in the cached
    prefix from the first turn); clear the pool at level transitions and at a new game. Idempotent per class."""
    if getattr(cls, "_keep_data_installed", False):
        return
    inner_init = cls.__init__
    inner_prompt = cls._build_user_prompt
    inner_session = cls._ensure_session

    def __init__(self, *args, **kwargs):
        inner_init(self, *args, **kwargs)
        try:
            if PROMPT not in self._system_prompt:
                self._system_prompt = self._system_prompt.rstrip("\n") + "\n\n" + PROMPT
                _bump("prompts_extended")
        except Exception as exc:
            _fail(exc)

    def _build_user_prompt(self, action_num, *args, **kwargs):
        try:
            summary = kwargs.get("previous_step_summary") or {}
            if summary.get("level_transition") and _pool(self):
                self.__dict__["_kept_data"] = {}
                self.__dict__["_kept_data_notice"] = CLEARED
                _bump("level_clears")
        except Exception as exc:
            _fail(exc)
        return inner_prompt(self, action_num, *args, **kwargs)

    def _ensure_session(self, state_path):
        before = getattr(self, "_session_runtime_dir", None)
        inner_session(self, state_path)
        if getattr(self, "_session_runtime_dir", None) != before:
            self.__dict__["_kept_data"] = {}
            self.__dict__.pop("_kept_data_notice", None)

    __init__.__qualname__ = "keep_data.__init__"
    __init__.__wrapped__ = inner_init
    _build_user_prompt.__qualname__ = "keep_data._build_user_prompt"
    _build_user_prompt.__wrapped__ = inner_prompt
    _ensure_session.__qualname__ = "keep_data._ensure_session"
    _ensure_session.__wrapped__ = inner_session
    cls.__init__ = __init__
    cls._build_user_prompt = _build_user_prompt
    cls._ensure_session = _ensure_session
    cls._keep_data_installed = True
    if log is not None:
        log.warning("keep-data: installed (ARC3_KEEP_DATA on; literal snippet data kept per level)")
