"""Solved-level memory: the facts of every cleared level, and the model's own rule for it, stay in the prompt.

kaggle_submission_franzen lever `solvedmem`. A port of rellik13's M85 (Milestone 2 write-up: the one text
addition that helped him, 7.14 -> 9.96 on the leaderboard), which in turn answers his transcript finding that
the agent "entered the level without the rule that solved the previous one and spent 60-100+ minutes
re-deriving it".

Two changes for Franzen's stack:
  1. The block reaches the system prompt only when the history trimmer evicts, never at the level-up. Franzen
     reuses ~93% of prompt tokens from the prefix cache, and editing the system prompt re-prefills the whole
     conversation. An eviction re-prefills it anyway, and until the first eviction after a level-up the turns
     that cleared it are still in context. So the pin costs no extra prefill.
  2. The winning tail is the attempt that cleared the level (its actions after the level's last RESET), not
     a raw last-30 that can straddle a failed attempt.

Inert unless ARC3_SOLVED_LEVEL_MEMORY is on; tool_agent.py calls install() at import when it is.

Lever `notes` (ARC3_CROSS_GAME_NOTES, 2026-10-10; needs solvedmem): Csaky's cross-game notes (arena/notes.py),
rebuilt on this machinery so that it costs no extra request and no extra prefill. The level-up ask also asks for one
'General lesson:' line that would help on a DIFFERENT game; captured lessons join a notebook shared by every game in
the process (games run as threads), and each game's pin carries the other games' lessons. Lessons from the same game
code are excluded: a Save & Run plays each game twice at once, and the scored rerun plays each game only once.

Lever `richmem` (ARC3_MEMORY_EMPHASIS, 2026-10-11; needs solvedmem): more of the memory survives. In the sched+notes
rerun4 run 163 of 398 captured rules (41%) were cut at RULE_CHARS, mid-sentence, and the cut fell in the plan that
won ('Plan that won: pour orange from the right, purple from the lower-right diagonal, blue from the le').
With it on, a rule keeps up to RICH_RULE_CHARS and its following lines even when its first line is long, and the
level-up ask is the structured one from amosokello451/franzen-history-screen's memory.py: objective and controls,
the winning method, when it applies to a new layout, observed exceptions, observations kept apart from guesses.
It wants lever `rawhist` too: the harness's normalized history has no blank lines, so without the raw text a rule
would run on into whatever the model wrote next (up to five lines).

Lever `seednotes` (ARC3_SEED_NOTES_DIR, 2026-10-11; needs notes): lessons from earlier runs, read from an attached
Kaggle dataset (seed_lessons.json, built by seed_lessons.py from our notes runs). In-run notes start empty, and every
game of the scored rerun starts within its first ~2 h. The seeds are in the system prompt from a game's first
request, when there is no prefix to lose yet, and stay in the pin after that, ahead of the in-run lessons. A seed is
never shown to a game code it was written on, so on the public 25 a game cannot read its own lessons. Missing or
unreadable data leaves the lever inert (STATS seeds_loaded = 0, last_error says why).
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

ACTIONS_KEPT = 30
REASONING_CHARS = 900
RULE_CHARS = 600
FULL_LEVELS = 3
ASK_TURNS = 2
HEADER = "=== SOLVED LEVELS (facts from this game + your own conclusions; kept for the whole game) ==="
FOOTER = "=== END SOLVED LEVELS ==="
ASK = ("\n\nLEVEL {level} SOLVED. In your reply this turn, before acting, write one short paragraph that starts "
       "exactly with 'Rule for level {level}:' -- the goal, what each control/action did, and the plan that won "
       "(at most 5 lines). It is kept for the rest of the game.")
NOTES_ENV = "ARC3_CROSS_GAME_NOTES"
NOTE_ASK = (" Then add one line that starts exactly with 'General lesson:' -- something this level taught you that "
            "would help on a DIFFERENT game (a kind of mechanic, a python technique, or a mistake to avoid), with no "
            "colors, coordinates or names from this game.")
NOTE_CHARS = 240
NOTES_MAX = 12
NOTES_HEADER = ("=== LESSONS FROM OTHER GAMES IN THIS RUN (written by you while playing them; general, not about this "
                "game) ===")
NOTES_FOOTER = "=== END LESSONS ==="
RICH_ENV = "ARC3_MEMORY_EMPHASIS"
RICH_RULE_CHARS = 1500
RICH_ASK = ("\n\nLEVEL {level} SOLVED. In your reply this turn, before acting, write 'Rule for level {level}:' and at "
            "most five lines: the objective and the controls you inferred, the method that won (its moves in order), "
            "when it applies to a new layout, and any exception you observed. Separate observations from guesses; do "
            "not invent exceptions. Name a retained helper function only if you actually used it. It is kept for the "
            "rest of the game.")
SEED_ENV = "ARC3_SEED_NOTES_DIR"
SEED_FILE = "seed_lessons.json"
SEED_KEEP = 6
SEED_HEADER = ("=== LESSONS FROM EARLIER RUNS (written by you while playing other games; general, not about this "
               "game) ===")
SEED_FOOTER = "=== END LESSONS FROM EARLIER RUNS ==="
# every game's lessons, shared across the games of this process: {"text", "game", "key"}, oldest first
NOTES: list[dict[str, str]] = []
# lever `seednotes`: the dataset's lessons, best first, {"text", "games"}; None until first read
_SEEDS: list[dict[str, Any]] | None = None


def notes_on() -> bool:
    return os.environ.get(NOTES_ENV, "").strip().lower() in {"1", "true", "on", "yes"}


def rich_on() -> bool:
    return os.environ.get(RICH_ENV, "").strip().lower() in {"1", "true", "on", "yes"}


def find_lessons(text: str) -> list[str]:
    out = []
    for match in re.finditer(r"General lesson\s*:[ \t]*([^\n]+)", text or "", re.I):
        lesson = " ".join(match.group(1).split())[:NOTE_CHARS]
        if len(lesson) >= 30:
            out.append(lesson)
    return out


def add_lessons(texts: list[str], game: str) -> int:
    added = 0
    with _LOCK:
        keys = {n["key"] for n in NOTES}
        for text in texts:
            for lesson in find_lessons(text):
                key = re.sub(r"[^a-z0-9]", "", lesson.lower())
                if key and key not in keys:
                    NOTES.append({"text": lesson, "game": game, "key": key})
                    keys.add(key)
                    added += 1
        del NOTES[:-NOTES_MAX]
        STATS["lessons_added"] += added
    return added


def notes_for(game: str) -> list[str]:
    with _LOCK:
        return [n["text"] for n in NOTES if n["game"] != game]


def load_seeds() -> list[dict[str, Any]]:
    """The seed dataset's lessons, read once. [] when ARC3_SEED_NOTES_DIR is unset or the file is unreadable."""
    global _SEEDS
    with _LOCK:
        if _SEEDS is None:
            _SEEDS = []
            folder = os.environ.get(SEED_ENV, "").strip()
            if folder:
                try:
                    doc = json.loads((Path(folder) / SEED_FILE).read_text(encoding="utf-8"))
                    _SEEDS = [{"text": " ".join(str(s["text"]).split())[:NOTE_CHARS],
                               "games": [str(g)[:4] for g in s.get("games", [])]}
                              for s in doc["lessons"] if str(s.get("text", "")).strip()]
                except Exception as exc:
                    STATS["errors"] += 1
                    STATS["last_error"] = f"seed lessons: {type(exc).__name__}: {exc}"[:200]
            STATS["seeds_loaded"] = len(_SEEDS)
        return _SEEDS


def seeds_for(game: str) -> list[str]:
    """The first SEED_KEEP seeds not written on this game code."""
    return [s["text"] for s in load_seeds() if game not in s["games"]][:SEED_KEEP]


def game_code(state: dict[str, Any]) -> str:
    """The game's 4-letter code (its records file is '<code>-<hash>_p<pass>_solved_levels.json')."""
    return str(state.get("file") or "")[:4]
# Every game's runtime state shares one artifacts dir, so the file is named per game. franzen_solvedmem_eval_v1
# wrote one shared `solved_levels.json` that each game overwrote, losing the per-game picture.
RECORDS_SUFFIX = "_solved_levels.json"
STATE_SUFFIX = "_tool_runtime_state.json"


def records_file_name(state_path: Any) -> str:
    name = getattr(state_path, "name", str(state_path))
    return (name[:-len(STATE_SUFFIX)] if name.endswith(STATE_SUFFIX) else name.rsplit(".", 1)[0]) + RECORDS_SUFFIX

_LOCK = threading.Lock()
STATS = {"levels_recorded": 0, "rules_captured": 0, "rules_missing": 0, "rules_at_cap": 0, "asks": 0, "applied": 0,
         "block_chars_max": 0, "lessons_added": 0, "seeds_loaded": 0, "seed_starts": 0, "errors": 0,
         "last_error": ""}


def _bump(key: str, value: int = 1) -> None:
    with _LOCK:
        STATS[key] += value


def message_text(msg: Any) -> str:
    """Visible text plus stored reasoning of one chat message (either reasoning key spelling)."""
    if not isinstance(msg, dict):
        return ""
    parts: list[str] = []
    for key in ("content", "reasoning_content", "reasoning"):
        value = msg.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts += [p.get("text", "") for p in value if isinstance(p, dict) and isinstance(p.get("text"), str)]
    return "\n".join(p for p in parts if p)


def level_actions(history_entries: list[Any], level: int) -> tuple[int, list[str]]:
    """(all actions spent on `level`, the attempt that ended it). history[i].frame is the board AFTER
    history[i].action, so an action belongs to the level of the frame before it; the seeded first entry has
    no action. A RESET starts a new attempt, so the winning attempt is what follows the level's last RESET."""
    total, attempt, prev = 0, [], None
    for entry in history_entries or []:
        action = str(getattr(entry, "action", "") or "").strip()
        if action and prev == level:
            total += 1
            if action.upper() == "RESET":
                attempt = []
            else:
                attempt.append(action)
        frame_level = getattr(getattr(entry, "frame", None), "level", None)
        if isinstance(frame_level, int):
            prev = frame_level
    return total, attempt


def find_rule(text: str, level: int) -> str | None:
    """The model's 'Rule for level N:' statement: its own line if that carries >= 40 chars, else up to five
    following non-empty lines (a bulleted rule), stopping at a blank line. Lever `richmem`: the following lines are
    kept after a long first line too, and the cap is RICH_RULE_CHARS."""
    match = re.search(r"Rule for level\s*%d\s*:[ \t]*" % int(level), text or "", re.I)
    if not match:
        return None
    rich = rich_on()
    lines = text[match.end():].split("\n")
    first = lines[0].strip()
    if len(first) >= 40 and not rich:
        rule = first
    else:
        out = [first] if first else []
        for line in lines[1:6]:
            if not line.strip():
                if out:
                    break
                continue
            if re.match(r"\s*General lesson\s*:", line, re.I):
                break                      # lever `notes`: the lesson that follows the rule is not part of it
            out.append(line.strip())
        rule = " ".join(out)
    rule = " ".join(rule.split())[:RICH_RULE_CHARS if rich else RULE_CHARS]
    return rule if len(rule) >= 20 else None


def render_block(records: list[dict[str, Any]], notes: list[str] | None = None, seeds: list[str] | None = None) -> str:
    text = _render_levels(records)
    if seeds:
        lessons = [SEED_HEADER, *(f"- {s}" for s in seeds),
                   "Treat these as hypotheses to test on this game, not as facts about it.", SEED_FOOTER]
        text = (text + "\n" if text else "") + "\n".join(lessons)
    if notes:
        lessons = [NOTES_HEADER, *(f"- {n}" for n in notes),
                   "Treat these as hypotheses to test on this game, not as facts about it.", NOTES_FOOTER]
        text = (text + "\n" if text else "") + "\n".join(lessons)
    return text


def _render_levels(records: list[dict[str, Any]]) -> str:
    if not records:
        return ""
    lines = [HEADER]
    full_from = max(0, len(records) - FULL_LEVELS)
    for i, rec in enumerate(records):
        lines.append(f"Level {rec['level']} - cleared after {rec['n_actions']} actions.")
        lines.append(f"  Your rule: {rec['rule'] if rec.get('rule') else 'not stated'}")
        if i >= full_from:
            tail = rec["attempt"][-ACTIONS_KEPT:]
            skipped = len(rec["attempt"]) - len(tail)
            lines.append("  The attempt that cleared it" + (f" (last {len(tail)}; {skipped} earlier omitted)" if skipped else "")
                         + ": " + (", ".join(tail) if tail else "none recorded"))
            if rec.get("reasoning"):
                lines.append("  Your reasoning in the turn that cleared it: " + rec["reasoning"])
    lines.append("Reuse these where the new level has the same controls; verify with one probe before relying on them.")
    lines.append(FOOTER)
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------- wiring

def _state(agent: Any) -> dict[str, Any]:
    state = agent.__dict__.get("_solved_levels")
    if state is None:
        state = {"records": [], "base_prompt": None, "applied": "", "file": None}
        agent.__dict__["_solved_levels"] = state
    return state


def _capture_rules(agent: Any, records: list[dict[str, Any]]) -> bool:
    """Look for 'Rule for level N:' in the assistant messages (reply text or reasoning) since the ask."""
    pending = [r for r in records if not r["rule"] and r["asks"] > r["checks"]]
    if not pending:
        return False
    texts = [message_text(m) for m in (getattr(agent, "_history_messages", None) or [])
             if isinstance(m, dict) and m.get("role") == "assistant"]
    captured = False
    for rec in pending:
        rec["checks"] += 1
        for text in reversed(texts):
            rule = find_rule(text, rec["level"])
            if rule:
                rec["rule"] = rule
                captured = True
                _bump("rules_captured")
                if len(rule) >= (RICH_RULE_CHARS if rich_on() else RULE_CHARS):
                    _bump("rules_at_cap")
                break
        if not rec["rule"] and rec["checks"] >= ASK_TURNS:
            _bump("rules_missing")
    return captured


def _save(agent: Any, state: dict[str, Any]) -> None:
    runtime_dir = getattr(agent, "_session_runtime_dir", None)
    if runtime_dir is None or not state.get("file"):
        return
    try:
        doc = {"records": state["records"], "applied": state.get("applied_count", 0),
               "applied_block_chars": len(state["applied"]), "stats": dict(STATS)}
        (runtime_dir / state["file"]).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    except Exception:            # an artifact, never worth interrupting a game for
        pass


def on_prompt(agent: Any, prompt: str, kwargs: dict[str, Any]) -> str:
    """After the harness builds a turn's opening prompt: record a level just cleared, capture a rule the model
    has written since it was asked for, and ask (at most ASK_TURNS times) when the newest rule is missing."""
    state = _state(agent)
    records = state["records"]
    if (notes_on() and not state["applied"] and not getattr(agent, "_history_messages", None)
            and seeds_for(game_code(state)) and refresh_system_prompt(agent)):
        # lever `seednotes`: the game's first request carries the seeds; there is no prefix to lose yet
        _bump("seed_starts")
    changed = _capture_rules(agent, records)
    summary = kwargs.get("previous_step_summary") or {}
    level_now = getattr(kwargs.get("current_frame"), "level", None)
    if summary.get("level_transition") and not summary.get("run_complete") and isinstance(level_now, int):
        solved = level_now - 1
        if solved >= 1 and all(r["level"] != solved for r in records):
            total, attempt = level_actions(kwargs.get("history_entries") or [], solved)
            reasoning = ""
            for msg in reversed(getattr(agent, "_history_messages", None) or []):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    text = " ".join(message_text(msg).split())
                    if text:
                        reasoning = text[-REASONING_CHARS:]
                        break
            records.append({"level": solved, "n_actions": total, "attempt": attempt, "reasoning": reasoning,
                            "rule": None, "asks": 0, "checks": 0})
            _bump("levels_recorded")
            changed = True
    if records and notes_on():
        # lessons the model wrote since the ask; add_lessons drops the ones already in the notebook
        recent = [message_text(m) for m in (getattr(agent, "_history_messages", None) or [])[-6:]
                  if isinstance(m, dict) and m.get("role") == "assistant"]
        if add_lessons(recent, game_code(state)):
            changed = True
    last = records[-1] if records else None
    if last is not None and not last["rule"] and last["asks"] < ASK_TURNS:
        last["asks"] += 1
        _bump("asks")
        prompt += (RICH_ASK if rich_on() else ASK).format(level=last["level"]) + (NOTE_ASK if notes_on() else "")
        changed = True
    if changed:
        _save(agent, state)
    return prompt


def refresh_system_prompt(agent: Any) -> bool:
    """Splice the current block into the system prompt if it changed. Only called when an eviction has just
    invalidated the prefix anyway."""
    state = _state(agent)
    game = game_code(state)
    block = render_block(state["records"], notes_for(game) if notes_on() else None,
                         seeds_for(game) if notes_on() else None)
    if block == state["applied"]:
        return False
    if state["base_prompt"] is None:
        state["base_prompt"] = agent._system_prompt
    agent._system_prompt = state["base_prompt"].rstrip("\n") + ("\n\n" + block if block else "")
    state["applied"] = block
    state["applied_count"] = state.get("applied_count", 0) + 1
    _bump("applied")
    with _LOCK:
        STATS["block_chars_max"] = max(STATS["block_chars_max"], len(block))
    _save(agent, state)
    return True


def install(cls: type, log: Any = None) -> None:
    """Wrap ToolAgent's prompt builder, trimmer and session reset. Idempotent per class."""
    if getattr(cls, "_solved_levels_installed", False):
        return
    inner_prompt = cls._build_user_prompt
    inner_trim = cls._trim_messages_for_context
    inner_session = cls._ensure_session

    def _build_user_prompt(self, action_num, *args, **kwargs):
        prompt = inner_prompt(self, action_num, *args, **kwargs)
        try:
            return on_prompt(self, prompt, kwargs)
        except Exception as exc:
            _bump("errors")
            STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return prompt

    def _trim_messages_for_context(self, messages, *args, **kwargs):
        result = inner_trim(self, messages, *args, **kwargs)
        try:
            # the original's own eviction test: anything dropped invalidates the cached prefix. With compaction
            # installed underneath, an eviction can also rewrite messages without dropping any, hence `!=`.
            evicted = len(result) != len(messages) or any(a is not b for a, b in zip(result, messages))
            if evicted and result and result[0].get("role") == "system" and refresh_system_prompt(self):
                # re-run the budget with the longer system prompt; it drops more only if it no longer fits
                result = inner_trim(self, [{**result[0], "content": self._system_prompt}, *result[1:]], *args, **kwargs)
                if log is not None:
                    log.info("solved-levels: pinned %d level(s) into the system prompt (%d chars)",
                             len(_state(self)["records"]), len(_state(self)["applied"]))
        except Exception as exc:
            _bump("errors")
            STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return result

    def _ensure_session(self, state_path):
        before = getattr(self, "_session_runtime_dir", None)
        inner_session(self, state_path)
        if getattr(self, "_session_runtime_dir", None) != before:
            state = _state(self)
            if state["base_prompt"] is not None:
                self._system_prompt = state["base_prompt"]
            self.__dict__["_solved_levels"] = {"records": [], "base_prompt": None, "applied": "", "file": None}
        state = _state(self)
        if not state["file"]:
            state["file"] = records_file_name(state_path)

    _build_user_prompt.__qualname__ = "solved_levels._build_user_prompt"
    # so the validator can walk the builder's wrappers down to Franzen's own (lever `lean` sits underneath)
    _build_user_prompt.__wrapped__ = inner_prompt
    _trim_messages_for_context.__qualname__ = "solved_levels._trim_messages_for_context"
    _trim_messages_for_context.__wrapped__ = inner_trim
    _ensure_session.__qualname__ = "solved_levels._ensure_session"
    cls._build_user_prompt = _build_user_prompt
    cls._trim_messages_for_context = _trim_messages_for_context
    cls._ensure_session = _ensure_session
    cls._solved_levels_installed = True
    if log is not None:
        log.info("solved-levels: installed (ARC3_SOLVED_LEVEL_MEMORY on)")
