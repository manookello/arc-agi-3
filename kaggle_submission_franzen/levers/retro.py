"""Lever `retro` (2026-10-15): Retrodict's framework, ported onto Duck + Franzen.

Retrodict (github.com/ryanbbrown/Retrodict, read 2026-10-14) scored 99.86 on the public 25 with GPT-5.6 Sol. It
generated ~41K tokens per level, about what our runs spend on the levels they clear (3.03M for 107 levels against
3.15M at its rate), so the gap is what a token buys, not how many there are. Its method has four parts:
  - retrodiction: every hypothesis is checked against the recorded log, in code, before an action is spent on it;
  - prediction: every action the agent claims to understand carries an `expect` (cells the board must show after
    it), and the runner stops the plan at the first wrong one;
  - explore, then commit: short probes while a mechanic is uncertain, long predicted batches once it is not;
  - escalation: a level that resists gets a runner-triggered, binding directive to build, check and search a
    simulator. Its author's experiments credit this with bp35 L8 and lf52 L4-L5. Always-on advice cost him
    instead (early-level actions nearly doubled until it was cut), so every addition here is either a correction,
    a tool, or text that appears only when its trigger fires.
Its prompt also says nothing false about the game. Our 2026-10-13 prompt audit found four lines in ours that do
(C1 every death raises game_over; C3 the ascii-scan ban; C4 "ephemeral" against function retention).

This module is the agent half (switch ARC3_RETRO), installed by the hook in tool_agent.py:
  1. the system prompt, when an agent is built (so it is part of the cached prefix from the first request): the
     C1/C3/C4 corrections and a short Method section naming the new helpers;
  2. the python tool's description: the same corrections, plus `expect`;
  3. each opener: the two standing lines that carry the ascii ban and the globals list are reworded; a one-line
     FACT when the play area snaps back to the level's start without game_over (C1's detector, stated as a fact
     because an undo, a toggle or a walk back does the same: replayed on four recorded eval runs it fired in 21 of
     25 games, in m0r0/ls20/sp80 among them); and Retrodict's escalation directive once a level has taken
     ESCALATE_TOKENS generated tokens, or ESCALATE_RESETS of the model's own RESETs, without clearing;
  4. host checks for `expect`, called from the solver by the sandbox/solver half, patches/retro.patch. That patch
     also carries expect/expect_level on action dicts, PredictionMismatchError, board_objects(), cell_diff(),
     level_moves() and retrodict(step).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

# Escalation. Levels that clear take a median 21.8K generated tokens; 12% of them pass 60K and 5% pass 80K, against
# 58% and 46% of the levels games end on (four sched/solvedmem runs, 773 cleared levels; scratchpad level_tokens.py).
# Past ~4x the median a level's chance of clearing in the next median-cost unit is 5% (why-levers-fail), so tier 2
# changes the method where normal play has almost nothing left.
ESCALATE_TOKENS = 60_000
ESCALATE_TOKENS_2 = 100_000
ESCALATE_RESETS = 2
# snap-back fact: the play area is the board without its 4-cell edge band (the harness's own gameplay_changed
# border), minus cells that change on more than COUNTER_SHARE of the level's moves (timers, counters inside it)
BORDER = 4
COUNTER_SHARE = 1 / 3
COUNTER_MIN_MOVES = 6
MISMATCH_SHOW = 5
# inference.utils.grid_utils.ARC_COLOR_CHARS (the validator asserts they agree)
COLOR_CHARS = "WwgGcBMPRbSYOrNp"

# ---------------------------------------------------------------------------------- prompt text
# (old, new): exact text as our sched+notes rerun4 run sent it (data/run_traces/_prompts_sched_notes/system_prompt.txt)
SYSTEM_EDITS = (
    # C3: the ban made the model rebuild maps from boundary polygons; 15% of replies scanned the ascii anyway
    ("Use `current_frame.ascii` only to read a small, specific region; do not scan the whole board with it.",
     "Scanning `current_frame.ascii` in code is fine (`current_frame.ascii.splitlines()` gives the rows, and "
     "`board_objects()` gives every object's cells and bbox); never print the whole board."),
    ("- Use `current_frame.ascii` only to read a small, specific region of the board when `segmentation` is not "
     "enough; never use it to scan or summarize the whole board.",
     "- Do spatial work in Python: a maze, a wall map or a path search needs the whole board, and scanning "
     "`current_frame.ascii` rows, `board_objects()` or `cell_diff()` in code is fine. Never print a whole board."),
    # C4: "ephemeral" contradicted function retention (42% of retention notices were rejections)
    ("- The only tool is `python`; call it with one ephemeral `code` string.",
     "- The only tool is `python`; call it with one `code` string. Variables do not survive between calls; "
     "retained functions do (see the tool session rules below)."),
    # C1: in m0r0, ls20 and sp80 a failed attempt resets the level with game_over False, and the model argued
    # itself out of "I died" (15 replies, 4+ episodes)
    ("count remaining budget into your plans.",
     "count remaining budget into your plans. Not every game reports a failure: in some, a death or an exhausted "
     "budget silently puts the level back to its starting layout with `game_over` False. If the play area snaps "
     "back to the level's start, the attempt failed; it does not mean your moves were blocked."),
    # Retrodict's loop in place of Franzen's default loop
    ("- A strong default loop is: summarize the board, infer the desired environment change, write a small scorer or "
     "search over candidate sequences, execute the best probe or plan with `action(...)`, then inspect again until "
     "you understand exactly what changed.",
     "- A strong default loop is: check your hypotheses against the recorded `transitions` in code (free), infer the "
     "desired environment change, write a small scorer or search over candidate sequences, execute the best probe or "
     "plan with `action(...)` and an `expect` on every action you can predict, then inspect again until you "
     "understand exactly what changed."),
)
METHOD_PROMPT = (
    "Method: retrodict, predict, then commit.\n"
    "- Recorded history is free evidence; actions are not. Before spending an action to test a hypothesis, check it "
    "in Python against `transitions` (every recorded before/after board of this game). A hypothesis that any "
    "recorded transition contradicts is false: revise it without acting. Spend an action only on what the history "
    "cannot settle.\n"
    "- When the history contradicts a belief, that belief is what is wrong. Re-derive it from the history; do not "
    "invent a new mechanic to rescue it.\n"
    "- Predict before you act. An action dict may carry `expect`, cells the board must show after that action, as "
    "`[row, col, 'letter']` triples, and `expect_level`, the level number it should show: "
    "`action([{'action': 'UP', 'expect': [[30, 12, 'R'], [34, 12, 'B']]}, {'action': 'UP', 'expect': [[26, 12, "
    "'R']]}])`. The batch stops at the first action whose board differs from its `expect`, and `action()` raises "
    "PredictionMismatchError naming the cells, so a wrong belief costs one action, not the rest of the plan. "
    "Actions without `expect` run as before.\n"
    "- Explore, then commit. While an action's effect is uncertain, probe with one or a few actions that carry an "
    "`expect`. Once a mechanic is confirmed, stop re-probing and batch the whole route with an `expect` on each "
    "action you can predict, rather than one action per turn.\n"
    "- Helpers (no in-game cost): `board_objects(frame=None)` lists the 4-connected same-colour objects with "
    "`color`, `cells` [(row, col), ...], `bbox` (r0, c0, r1, c1), `size` and `center` (the most common colour is "
    "background); `cell_diff(before=None, after=None)` lists changed cells as (row, col, old, new); `level_moves()` "
    "is this level's recorded transitions (no RESETs or deaths); `retrodict(step)` replays every one of them "
    "through your simulator `step(board, action) -> board` (board = list of row strings, action as transitions "
    "record it, e.g. 'UP' or 'MOUSE(row=8, col=53)') and returns how many it explains and the first mismatch. "
    "Cells within 4 of the edge and timer or counter cells never count as a mismatch."
)
# the python tool's schema (tool_agent._PYTHON_TOOL_DESCRIPTION and the code parameter)
TOOL_EDITS = (
    ("Run one ephemeral Python snippet against preloaded ASCII game state.",
     "Run one Python snippet against preloaded ASCII game state (variables do not persist between calls; retained "
     "functions do)."),
    ("and `action(actions)` for executing one or more real environment actions.",
     "`board_objects()`, `cell_diff()`, `level_moves()`, `retrodict(step)`, and `action(actions)` for executing one "
     "or more real environment actions (an action dict may carry `expect`: cells the board must show after it; the "
     "batch stops at the first wrong one)."),
    ("Use `.segmentation` as the primary view; use `.ascii` only to read a small, specific region.",
     "Scanning `.ascii` in code is fine; never print a whole board."),
)
CODE_EDITS = (
    ("Python code to run. The snippet is ephemeral and is not saved across tool calls.",
     "Python code to run. Variables are not saved across tool calls; retained functions are."),
)
# standing lines of every opener (lever lean's STANDING_LINES 1 and 3)
OPENER_EDITS = (
    ("Only tool: `python`. It receives `current_frame`, `previous_frame`, `history`, `transitions`, "
     "`last_transition`, `valid_actions`, `last_action_call_result`, `frame_diff(before, after)`, and "
     "`action(actions)`.",
     "Only tool: `python`. It receives `current_frame`, `previous_frame`, `history`, `transitions`, "
     "`last_transition`, `valid_actions`, `last_action_call_result`, `frame_diff(before, after)`, `board_objects()`, "
     "`cell_diff()`, `level_moves()`, `retrodict(step)`, and `action(actions)` (an action dict may carry `expect`)."),
    ("Keep tool output compact: use `current_frame.segmentation` as the primary view, and `current_frame.ascii` "
     "only for a small specific region; never print full boards.",
     "Keep tool output compact: scan `current_frame.ascii` or `board_objects()` in code as much as you need, but "
     "never print full boards."),
)
SNAPBACK_LINE = (
    "Fact: the play area (edge band and timer cells ignored) now matches this level's starting layout exactly, and "
    "no `game_over` was reported. Unless you deliberately undid or walked back to the start, the attempt was reset "
    "silently: something in that sequence failed (a hazard, a collision or an exhausted budget)."
)
ESCALATION_1 = (
    "[ESCALATION] This level has taken ~{tokens}K tokens, {actions} actions and {resets} resets of yours without "
    "being cleared. Until it clears, switch to model-first play: (1) list what the recorded history leaves "
    "unexplained AND the reachable places or states you have never visited; unexplored territory outranks new "
    "mechanic hypotheses; (2) write your checked rules as a simulator `def step(board, action)` (extend one from an "
    "earlier level if you have it) and run `retrodict(step)` until it explains this level's recorded moves; (3) "
    "search the simulator (bounded) for a route to the goal, and act only with searched plans whose actions carry "
    "`expect`, or with single probes that separate your simulator's candidates."
)
ESCALATION_2 = (
    "[ESCALATION 2] Still stuck after simulating: assume a rule is wrong or a region unvisited. Enumerate the states "
    "your simulator says are reachable, prefer plans that reach board configurations never seen before, and "
    "re-derive any rule that makes the goal look unreachable."
)
# the full directive goes out once per tier; later openers on the same level carry this line instead, so a stuck level
# does not fill its own context with copies (lever lean: repeated standing text was 13-15% of a full context)
ESCALATION_REMINDER = (
    "[ESCALATION{tier}] still in force until this level clears (~{tokens}K tokens on it): unexplored territory first, "
    "rules as a simulator checked with `retrodict(step)`, bounded search, and actions that carry `expect`."
)

# ---------------------------------------------------------------------------------- counters
_LOCK = threading.Lock()
STATS: dict[str, Any] = {
    "system_edits": 0, "system_misses": 0, "method_added": 0, "tool_edits": 0, "tool_misses": 0,
    "opener_edits": 0, "opener_misses": 0, "openers": 0, "snapbacks": 0, "escalations_1": 0, "escalations_2": 0,
    "directive_openers": 0, "expect_forwarded": 0, "expect_batches": 0, "expect_checked": 0, "expect_matched": 0,
    "mismatches": 0, "expect_errors": 0, "errors": 0, "last_error": "",
}
# per game-run expect counters, keyed by the runtime state file's name (the solver and the agent share it)
PER_GAME: dict[str, dict[str, int]] = {}


def _bump(key: str, value: int = 1) -> None:
    with _LOCK:
        STATS[key] += value


def _bump_game(game: str | None, key: str) -> None:
    if not game:
        return
    with _LOCK:
        entry = PER_GAME.setdefault(game, {"batches": 0, "checked": 0, "matched": 0, "mismatches": 0})
        entry[key] += 1


def _error(exc: Exception) -> None:
    _bump("errors")
    STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]


def apply_edits(text: str, edits: tuple[tuple[str, str], ...], hit: str, miss: str) -> str:
    """Each edit replaces its old text where that occurs exactly once; anything else is counted and skipped."""
    for old, new in edits:
        if text.count(old) == 1:
            text = text.replace(old, new)
            _bump(hit)
        elif new not in text:
            _bump(miss)
    return text


# ---------------------------------------------------------------------------------- host: expect
def expects_of(arguments: dict[str, Any]) -> tuple[list[dict[str, Any] | None] | None, str | None]:
    """(per-action predictions aligned with the batch, error). (None, None) when no action carries one, so a batch
    without predictions takes exactly the path it took before."""
    raw = arguments.get("actions")
    if not isinstance(raw, list):
        return None, None
    out: list[dict[str, Any] | None] = []
    found = False
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict) or (item.get("expect") is None and item.get("expect_level") is None):
            out.append(None)
            continue
        cells = []
        for cell in item.get("expect") or []:
            try:
                row, col, value = cell
                row, col, value = int(row), int(col), str(value)
            except (TypeError, ValueError):
                _bump("expect_errors")
                return None, f"Action {index}: each `expect` entry must be [row, col, 'letter'], got {cell!r}."
            if len(value) != 1 or value not in COLOR_CHARS:
                _bump("expect_errors")
                return None, (f"Action {index}: `expect` colour {value!r} is not one of the board letters "
                              f"{COLOR_CHARS}.")
            cells.append((row, col, value))
        level = item.get("expect_level")
        if level is not None:
            try:
                level = int(level)
            except (TypeError, ValueError):
                _bump("expect_errors")
                return None, f"Action {index}: `expect_level` must be an integer level number, got {level!r}."
        out.append({"cells": cells, "level": level})
        found = True
    return (out, None) if found else (None, None)


def check(grid: Any, level: int, expect: dict[str, Any], game: str | None = None) -> list[str]:
    """Mismatches between one executed action's board and its `expect`; [] when everything predicted holds."""
    misses = []
    for row, col, value in expect["cells"]:
        if not (0 <= row < len(grid) and 0 <= col < len(grid[row])):
            misses.append(f"({row},{col}) is off the board")
            continue
        cell = grid[row][col]
        actual = COLOR_CHARS[cell] if isinstance(cell, int) and 0 <= cell < len(COLOR_CHARS) else str(cell)
        if actual != value:
            misses.append(f"({row},{col}) is '{actual}', you expected '{value}'")
    if expect["level"] is not None and int(level) != expect["level"]:
        misses.append(f"the level is {int(level)}, you expected {expect['level']}")
    _bump("expect_checked")
    _bump_game(game, "checked")
    if misses:
        _bump("mismatches")
        _bump_game(game, "mismatches")
    else:
        _bump("expect_matched")
        _bump_game(game, "matched")
    return misses


def note_batch(game: str | None) -> None:
    _bump("expect_batches")
    _bump_game(game, "batches")


def mismatch_detail(index: int, total: int, action: str, misses: list[str], skipped: list[str]) -> str:
    shown = "; ".join(misses[:MISMATCH_SHOW]) + (f"; and {len(misses) - MISMATCH_SHOW} more" if len(misses) > MISMATCH_SHOW else "")
    if len(skipped) > 1:
        skipped_text = f"Actions {index + 1}-{total} ({skipped!r}) were SKIPPED and did not execute. "
    elif skipped:
        skipped_text = f"Action {total} ({skipped[0]!r}) was SKIPPED and did not execute. "
    else:
        skipped_text = ""
    return (
        f"Action {index} of {total} ({action!r}) EXECUTED, but the board differs from its `expect`: {shown}. "
        + skipped_text
        + "The belief behind that prediction is what is wrong: check it against `transitions` (or `retrodict(step)`) "
        "before planning again, rather than inventing a new mechanic to rescue it."
    )


# ---------------------------------------------------------------------------------- agent: openers
def _grid(frame: Any) -> list[list[int]]:
    return [list(row) for row in (getattr(frame, "grid", None) or ())]


def level_start(history_entries: list[Any], level: int) -> tuple[int | None, Any]:
    """(index, frame) of the first history entry on `level`: the board the level started from."""
    for i, entry in enumerate(history_entries or []):
        if getattr(getattr(entry, "frame", None), "level", None) == level:
            return i, entry.frame
    return None, None


def counter_cells(frames: list[Any]) -> set[tuple[int, int]]:
    """Cells that change on more than COUNTER_SHARE of consecutive frame pairs (a timer or counter)."""
    counts: dict[tuple[int, int], int] = {}
    pairs = 0
    for before, after in zip(frames, frames[1:]):
        b, a = _grid(before), _grid(after)
        if len(a) != len(b):
            continue
        pairs += 1
        for r, (rb, ra) in enumerate(zip(b, a)):
            if rb != ra:
                for c, (x, y) in enumerate(zip(rb, ra)):
                    if x != y:
                        counts[(r, c)] = counts.get((r, c), 0) + 1
    if pairs < COUNTER_MIN_MOVES:
        return set()
    return {cell for cell, k in counts.items() if k > COUNTER_SHARE * pairs}


def play_area(frame: Any, mask: set[tuple[int, int]]) -> tuple:
    grid = _grid(frame)
    h = len(grid)
    return tuple(
        tuple(-1 if (r, c) in mask else grid[r][c] for c in range(BORDER, len(grid[r]) - BORDER))
        for r in range(BORDER, h - BORDER)
    )


def snapped_back(summary: dict[str, Any], current: Any, previous: Any, history_entries: list[Any]) -> bool:
    """The sequence just run put the play area back on the level's starting layout, with no game_over, level change
    or RESET of the model's own to explain it."""
    if not summary or summary.get("stale") or current is None or previous is None:
        return False
    if summary.get("game_over") or summary.get("level_transition") or summary.get("run_complete"):
        return False
    if not int(summary.get("executed_count") or 0):
        return False
    if any(str(a).strip().upper() == "RESET" for a in summary.get("executed_actions") or []):
        return False
    level = getattr(current, "level", None)
    if getattr(previous, "level", None) != level:
        return False
    i, start = level_start(history_entries, level)
    if start is None:
        return False
    mask = counter_cells([e.frame for e in history_entries[i:] if getattr(e, "frame", None) is not None])
    start_key = play_area(start, mask)
    return play_area(current, mask) == start_key and play_area(previous, mask) != start_key


def level_effort(agent: Any, level: int, history_entries: list[Any]) -> tuple[int, int, int]:
    """(generated tokens, actions, model-issued RESETs) spent on the current level so far."""
    state = agent.__dict__.setdefault("_retro", {})
    spent = int(getattr(agent, "_session_generated_tokens", 0) or 0)
    if state.get("level") != level:
        state.update(level=level, tokens_at_start=spent, tier=0)
    i, _ = level_start(history_entries, level)
    actions = resets = 0
    for entry in (history_entries or [])[(i or 0) + 1:]:
        name = str(getattr(entry, "action", "") or "").strip().upper()
        if not name:
            continue
        if name == "RESET":
            if not (getattr(entry, "result", None) or {}).get("automatic"):
                resets += 1
        else:
            actions += 1
    return spent - int(state.get("tokens_at_start", spent)), actions, resets


def directive(agent: Any, level: int, history_entries: list[Any]) -> str:
    tokens, actions, resets = level_effort(agent, level, history_entries)
    state = agent.__dict__["_retro"]
    tier = 2 if tokens >= ESCALATE_TOKENS_2 else 1 if (tokens >= ESCALATE_TOKENS or resets >= ESCALATE_RESETS) else 0
    shown = int(state.get("tier", 0))
    tier = max(tier, shown)
    if not tier:
        return ""
    _bump("directive_openers")
    if tier == shown:
        return ESCALATION_REMINDER.format(tier=" 2" if tier >= 2 else "", tokens=round(tokens / 1000))
    for t in range(shown + 1, tier + 1):
        _bump(f"escalations_{t}")
    state["tier"] = tier
    if shown:                         # tier 1 was already given in full; add only what tier 2 says
        return ESCALATION_2
    text = ESCALATION_1.format(tokens=round(tokens / 1000), actions=actions, resets=resets)
    return text + ("\n" + ESCALATION_2 if tier >= 2 else "")


def on_prompt(agent: Any, prompt: str, kwargs: dict[str, Any]) -> str:
    _bump("openers")
    prompt = apply_edits(prompt, OPENER_EDITS, "opener_edits", "opener_misses")
    current = kwargs.get("current_frame")
    history = kwargs.get("history_entries") or []
    summary = kwargs.get("previous_step_summary") or {}
    state = agent.__dict__.setdefault("_retro", {})
    extra = []
    if snapped_back(summary, current, state.get("prev_frame"), history):
        _bump("snapbacks")
        extra.append(SNAPBACK_LINE)
    state["prev_frame"] = current
    level = getattr(current, "level", None)
    if isinstance(level, int) and not summary.get("level_transition"):
        text = directive(agent, level, history)
        if text:
            extra.append(text)
    elif isinstance(level, int):
        level_effort(agent, level, history)        # a new level: restart its token count here
    if extra:
        prompt = prompt.rstrip("\n") + "\n\n" + "\n".join(extra)
    _save(agent)
    return prompt


def _save(agent: Any) -> None:
    runtime_dir = getattr(agent, "_session_runtime_dir", None)
    name = agent.__dict__.get("_retro_state_name")
    if runtime_dir is None or not name:
        return
    try:
        doc = {"stats": dict(STATS), "game": PER_GAME.get(name, {})}
        stem = name[:-len("_tool_runtime_state.json")] if name.endswith("_tool_runtime_state.json") else name
        (Path(runtime_dir) / f"{stem}_retro.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    except Exception:              # an artifact, never worth interrupting a game for
        pass


def forward_expects(value: Any, normalized: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Carry each action's `expect` / `expect_level` (validated in the sandbox) into the host's normalized copy.
    ToolAgent._normalize_python_actions rebuilds every action dict from action/row/col alone, so without this the
    sandbox's predictions never reach the solver: in sched-notes-retro-eval v1 (2026-10-16) 60 calls in two logged
    games wrote `expect` and not one was checked."""
    items = [value] if isinstance(value, (str, dict)) else list(value) if isinstance(value, (list, tuple)) else []
    if len(items) != len(normalized):
        return normalized
    for item, entry in zip(items, normalized):
        if not isinstance(item, dict):
            continue
        carried = False
        for key in ("expect", "expect_level"):
            if item.get(key) is not None:
                entry[key] = item[key]
                carried = True
        if carried:
            _bump("expect_forwarded")
    return normalized


def install(cls: type, log: Any = None) -> None:
    """Wrap ToolAgent's constructor, tool schema, opener builder, session start and the host's action normalizer.
    Idempotent per class."""
    if getattr(cls, "_retro_installed", False):
        return
    inner_init = cls.__init__
    inner_tools = cls._tools
    inner_prompt = cls._build_user_prompt
    inner_session = cls._ensure_session
    inner_normalize = cls._normalize_python_actions

    def __init__(self, *args, **kwargs):
        inner_init(self, *args, **kwargs)
        try:
            text = apply_edits(self._system_prompt, SYSTEM_EDITS, "system_edits", "system_misses")
            if METHOD_PROMPT not in text:
                text = text.rstrip("\n") + "\n\n" + METHOD_PROMPT
                _bump("method_added")
            self._system_prompt = text
        except Exception as exc:
            _error(exc)

    def _tools(self, state_path):
        tools = inner_tools(self, state_path)
        try:
            for tool in tools:
                fn = tool.get("function") or {}
                if fn.get("name") != "python":
                    continue
                fn["description"] = apply_edits(fn.get("description", ""), TOOL_EDITS, "tool_edits", "tool_misses")
                code = ((fn.get("parameters") or {}).get("properties") or {}).get("code") or {}
                if "description" in code:
                    code["description"] = apply_edits(code["description"], CODE_EDITS, "tool_edits", "tool_misses")
        except Exception as exc:
            _error(exc)
        return tools

    def _build_user_prompt(self, action_num, *args, **kwargs):
        prompt = inner_prompt(self, action_num, *args, **kwargs)
        try:
            return on_prompt(self, prompt, kwargs)
        except Exception as exc:           # a note is never worth breaking a turn for
            _error(exc)
            return prompt

    def _ensure_session(self, state_path):
        before = getattr(self, "_session_runtime_dir", None)
        inner_session(self, state_path)
        if getattr(self, "_session_runtime_dir", None) != before:
            self.__dict__["_retro"] = {}               # a new game: no carried level, frame or tier
        self.__dict__["_retro_state_name"] = getattr(state_path, "name", str(state_path))

    def _normalize_python_actions(self, value):
        normalized = inner_normalize(self, value)          # its errors are the model's, raised as before
        try:
            return forward_expects(value, normalized)
        except Exception as exc:
            _error(exc)
            return normalized

    __init__.__qualname__ = "retro.__init__"
    __init__.__wrapped__ = inner_init
    _tools.__qualname__ = "retro._tools"
    _tools.__wrapped__ = inner_tools
    _build_user_prompt.__qualname__ = "retro._build_user_prompt"
    _build_user_prompt.__wrapped__ = inner_prompt
    _ensure_session.__qualname__ = "retro._ensure_session"
    _ensure_session.__wrapped__ = inner_session
    _normalize_python_actions.__qualname__ = "retro._normalize_python_actions"
    _normalize_python_actions.__wrapped__ = inner_normalize
    cls.__init__ = __init__
    cls._tools = _tools
    cls._build_user_prompt = _build_user_prompt
    cls._ensure_session = _ensure_session
    cls._normalize_python_actions = _normalize_python_actions
    cls._retro_installed = True
    if log is not None:
        # warning, not info: the run's logger drops info (the rawhist lesson)
        log.warning("retro: installed (ARC3_RETRO on; escalation at %dK / %dK tokens or %d resets)",
                    ESCALATE_TOKENS // 1000, ESCALATE_TOKENS_2 // 1000, ESCALATE_RESETS)
