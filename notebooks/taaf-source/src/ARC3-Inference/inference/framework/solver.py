"""TAAF solver adapter for the existing tool-using harness."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import hashlib
import html
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import arcengine
import taaf.game
from taaf.solver import Solver

from inference.agent.action_names import (
    to_engine_action,
    to_model_action,
    to_model_actions,
)
from inference.agent.runtime_state import (
    Frame,
    HistoryEntry,
    RUNTIME_STATE_FILENAME,
    write_runtime_state,
)
from inference.agent.tool_agent import ToolAgent
from inference.utils.animation import (
    normalize_frames,
    pick_animation,
    summarize_animation,
)
from inference.framework.kaggle import (
    DEFAULT_QWEN_MODEL_DATASET_SOURCE,
    DEFAULT_SERVED_MODEL_NAME,
    DEFAULT_VLLM_MAX_MODEL_LEN,
    DEFAULT_VLLM_PORT,
    DEFAULT_VLLM_TENSOR_PARALLEL_SIZE,
    DEFAULT_VLLM_WHEELHOUSE_DATASET_SOURCE,
    DEFAULT_WHEELHOUSE_STAMP_TEXT,
    DuckKaggleVllmConfig,
    duck_kaggle_dataset_sources,
    duck_kaggle_setup_command,
    duck_kaggle_teardown_command,
)
from inference.utils.viewer_artifacts import (
    append_raw_events_sidecar,
    reset_raw_events_sidecar,
)

AnalyzerFactory = Callable[[taaf.game.Game, int], Any]

ANALYZER_RETRY_BACKOFF_SECONDS = 1.0
DEFAULT_CANCEL_DRAIN_TIMEOUT_SECONDS = 120.0
_LOCAL_SERVER_PROCESS_ENV_KEYS = (
    "LOCAL_ANALYZER_API_KEY",
    "OPENAI_API_KEY",
    "LOCAL_ANALYZER_BASE_URL",
    "OPENAI_BASE_URL",
    "LOCAL_ANALYZER_PROVIDER",
    "OPENAI_PROVIDER",
)


@dataclass
class _LocalServerRuntime:
    index: int
    repo_dir: Path
    api_key_file: Path
    env_overrides: dict[str, str]
    base_url: str
    api_key: str = ""


def _analyzer_reported_tokens(analyzer: Any) -> int:
    value = (
        getattr(analyzer, "generated_tokens", None)
        if hasattr(analyzer, "generated_tokens")
        else getattr(analyzer, "total_tokens", 0)
    )
    return max(0, int(value or 0))


def artifact_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _grid_from_state(state: taaf.game.GameState | None) -> tuple[tuple[int, ...], ...]:
    if state is None:
        return ()
    data = state.frame.data
    rows = data.tolist() if hasattr(data, "tolist") else data
    return tuple(tuple(int(cell) for cell in row) for row in rows)


def _describe_grid_change(
    previous_grid: tuple[tuple[int, ...], ...],
    new_grid: tuple[tuple[int, ...], ...],
) -> dict[str, Any]:
    """Cheap, non-segmentation description of how the board changed between two
    frames, so the model gets a reliable "did this action affect gameplay?" signal
    instead of having to eyeball HUD-vs-gameplay differences every turn.

    Returns:
      - ``changed_cells``: number of differing cells (``None`` when the grids differ
        in shape, e.g. across a level transition -- not a meaningful diff).
      - ``changed_bbox``: ``[min_row, min_col, max_row, max_col]`` of the changed
        region, or ``None`` when nothing changed / shapes differ.
      - ``change_confined_to_edge``: True when every changed cell lies within a
        2-cell band along a single board edge -- the tell-tale signature of a
        timer/HUD strip rather than an interior gameplay change. A hint, not a
        verdict; the raw ``changed_bbox`` is provided so the model can still judge.
    """
    empty = {"changed_cells": None, "changed_bbox": None, "change_confined_to_edge": False}
    if not previous_grid or not new_grid:
        return empty
    height = len(new_grid)
    width = len(new_grid[0]) if height else 0
    if len(previous_grid) != height or (height and len(previous_grid[0]) != width):
        return empty

    min_r = min_c = 1 << 30
    max_r = max_c = -1
    changed = 0
    for r in range(height):
        prev_row = previous_grid[r]
        cur_row = new_grid[r]
        for c in range(width):
            if prev_row[c] != cur_row[c]:
                changed += 1
                if r < min_r:
                    min_r = r
                if r > max_r:
                    max_r = r
                if c < min_c:
                    min_c = c
                if c > max_c:
                    max_c = c

    if changed == 0:
        return {"changed_cells": 0, "changed_bbox": None, "change_confined_to_edge": False}

    confined_to_edge = (
        max_r <= 1 or min_r >= height - 2 or max_c <= 1 or min_c >= width - 2
    )
    return {
        "changed_cells": changed,
        "changed_bbox": [min_r, min_c, max_r, max_c],
        "change_confined_to_edge": bool(confined_to_edge),
    }


#: Width of the border band masked out of the visited-state key. Timer/HUD strips live
#: in a thin band along an edge and tick on nearly every action, so hashing the raw grid
#: would make every position look novel. 3 matches the band width measured in the logs.
_INTERIOR_BORDER = 3


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.environ.get(name, "")).strip())
    except (TypeError, ValueError):
        return default


#: Animation awareness. ``arcengine`` renders a frame after every internal step, so one action
#: can come back as a short animation, but only ``raw.frame[-1]`` is ever shown to the agent.
#: We already reported *counts* (`animation_frames` / `animation_step_changes`), which is what
#: shipped in the 1.50. What was missing is the type-1 signal: ft09/sb26 return animations whose
#: first and last frame are IDENTICAL, so a real, consumed action is indistinguishable from a
#: no-op to anything reading the final frame -- the agent concludes "that did nothing" and stops
#: trying. `summarize_animation` reports `board_unchanged` together with the transient pixel
#: count and their bbox, which is exactly the evidence that inference needs and never had.
#:
#: Default OFF so the shipped config is unchanged until the notebook opts in.
_ANIMATION_ENABLED = _env_int("LOCAL_ANALYZER_ANIMATION", 0)


#: Mid-turn abort: stop executing the REST of a batch once this many of its own actions have
#: landed on an interior state this level has already seen. 0 disables.
#:
#: This replaces the pre-turn cap that scored 1.03 (v6/v7) and had to be neutralised. That
#: version read `dead_action_streak` at TURN START and shrank the whole turn's budget, so it
#: was punishing the turn for what happened *before* it began -- measured on the v5 stream,
#: 26.3% of the actions it suppressed were landing on NOVEL boards, i.e. it destroyed real
#: progress. Aborting mid-batch cannot do that: it only ever fires *after* an action has come
#: back a repeat, so a novel action is never suppressed. It also only truncates the batch --
#: the model gets its next turn and can continue the same plan knowing it hit a repeat.
#:
#: Threshold 1 measured on the 2026-08-02 6-game run: 44 of 379 actions reclaimed (11.6%),
#: 31.7% of all dead actions. Raising it to 2 keeps only 4.5%, so 1 is where the value is.
_BATCH_REPEAT_ABORT = _env_int("LOCAL_ANALYZER_BATCH_REPEAT_ABORT", 1)

#: Cross-turn novelty frontier. The mid-turn abort above only reclaims waste *inside* one
#: batch: replaying the 6-game stream it saved 29 actions on batch-heavy cn04 but exactly 1
#: each on bp35 and dc22, the two worst loopers (72.7% / 67.9% dead), because their cycles
#: span turns. Nothing carried "I already tried X from this exact board" across a turn
#: boundary except the raw transcript — which is the first thing context trimming drops, and
#: at a 12288-token window it is dropped constantly.
#:
#: So record it structurally instead: per level, interior-board key -> {action: outcome}.
#: These games are deterministic, so an action that led from board S to an already-seen board
#: is a *proven* dead move from S, and the untried actions at S are the exact frontier. This
#: is the same novelty-over-the-action-graph signal the zero-LLM classical solver searches on.
#:
#: Purely informational: it adds fields to the action result and never suppresses an action.
#: That is the deliberate difference from loop mode (the pre-turn budget cap that scored 1.03),
#: which suppressed actions on a stale streak and destroyed novel boards 26.3% of the time.
#: Caps keep the addition near-free in tokens — the whole point is to be cheaper than the
#: transcript it substitutes for.
_FRONTIER_MAX_TRIED = _env_int("LOCAL_ANALYZER_FRONTIER_MAX_TRIED", 12)
_FRONTIER_MAX_CLICKS = _env_int("LOCAL_ANALYZER_FRONTIER_MAX_CLICKS", 8)
#: 0 disables the whole instrument (the A/B control arm).
_FRONTIER_ENABLED = _env_int("LOCAL_ANALYZER_FRONTIER", 1)
#: The MODEL-facing label for the click action. `valid_actions` is built with
#: `to_model_actions(...)`, so it only ever carries model labels ("MOUSE"), never engine
#: names ("ACTION6"). Filtering the frontier on the engine name therefore matched nothing
#: and left "MOUSE" permanently in `untried_here` on every board. Derive it from the one
#: mapping so the two can never drift apart again.
_CLICK_MODEL_LABEL = to_model_action("ACTION6")

#: Budget-relative cut-loss, as a PERCENT of `max_runtime_s_per_game`. A game that has spent this
#: much of its clock without completing a single level is abandoned and its concurrency slot
#: released. 0 disables. See `_time_cut_loss_reached` for why the action-count cut cannot fire.
#: Conservative by default: 4 of the zero-scoring games have historically died at or barely past
#: their level-1 baseline, i.e. starved rather than stuck, so cutting too early forfeits real
#: chances. Sweep this offline before trusting any particular value.
_TIME_CUT_LOSS_PCT = _env_int("LOCAL_ANALYZER_TIME_CUT_LOSS_PCT", 75)


def _interior_state_key(grid: tuple[tuple[int, ...], ...]) -> str | None:
    """Stable hash of the *gameplay* board: the interior with the HUD band masked out.

    A repeated key means the board is in a position it has already been in on this level,
    so every action spent getting back here bought nothing. Measured on the run that
    scored 1.15, 47% of all scored actions landed on an already-seen interior state
    (cd82: 118 actions across 4 distinct states). Under ``(baseline/actions)**2`` those
    are pure loss, so the agent is told explicitly rather than left to notice.
    """
    if not grid:
        return None
    height = len(grid)
    width = len(grid[0]) if height else 0
    if height > 2 * _INTERIOR_BORDER and width > 2 * _INTERIOR_BORDER:
        rows: tuple[tuple[int, ...], ...] = tuple(
            row[_INTERIOR_BORDER : width - _INTERIOR_BORDER]
            for row in grid[_INTERIOR_BORDER : height - _INTERIOR_BORDER]
        )
    else:
        rows = grid
    digest = hashlib.md5(f"{height}x{width}|".encode("ascii"))
    for row in rows:
        digest.update(bytes(int(cell) & 0xFF for cell in row))
        digest.update(b"\n")
    return digest.hexdigest()


def _grid_from_raw_frame(frame: Any) -> tuple[tuple[int, ...], ...]:
    rows = frame.tolist() if hasattr(frame, "tolist") else frame
    return tuple(tuple(int(cell) for cell in row) for row in rows)


def _count_changed_cells(a: tuple, b: tuple) -> int | None:
    if not a or not b or len(a) != len(b) or (a and len(a[0]) != len(b[0])):
        return None
    total = 0
    for row_a, row_b in zip(a, b):
        for ca, cb in zip(row_a, row_b):
            if ca != cb:
                total += 1
    return total


def _describe_animation(
    previous_grid: tuple[tuple[int, ...], ...],
    raw_frames: Any,
    max_steps: int = 12,
) -> dict[str, Any]:
    """One engine action can return a multi-frame animation, but the agent is otherwise
    shown only the final frame -- so it never sees motion/physics (rolling, falling,
    projectiles) that happens between action and settle. Summarize that intermediate
    motion compactly: the number of animation frames plus the changed-cell count between
    each consecutive frame (previous -> f0 -> ... -> final). No raw frames or images are
    added to the context, only small integers."""
    try:
        frames = list(raw_frames or [])
    except TypeError:
        frames = []
    n_anim = max(0, len(frames) - 1)
    if n_anim <= 0:
        return {"animation_frames": 0, "animation_step_changes": None}
    grids = [_grid_from_raw_frame(f) for f in frames]
    seq = [previous_grid, *grids]
    step_changes = [_count_changed_cells(a, b) for a, b in zip(seq, seq[1:])]
    return {"animation_frames": n_anim, "animation_step_changes": step_changes[:max_steps]}


def _level_number(game: taaf.game.Game) -> int:
    state = game.current_state
    completed = int(state.levels_completed)
    if state.won:
        return max(1, int(game.number_of_levels))
    return max(1, min(int(game.number_of_levels), completed + 1))


def _engine_action_names(game: taaf.game.Game) -> list[str]:
    names: list[str] = []
    for action_id in game.current_state.available_actions:
        try:
            name = arcengine.GameAction.from_id(int(action_id)).name
        except Exception:
            continue
        if name == "RESET":
            continue
        if name not in names:
            names.append(name)
    return names


def _model_mouse_action_data(
    action_data: dict[str, Any] | None = None,
) -> dict[str, int]:
    data = action_data or {}
    return {"row": int(data.get("y", 0)), "col": int(data.get("x", 0))}


def _format_action_display(
    action_name: str, action_data: dict[str, Any] | None = None
) -> str:
    if action_name == "ACTION6":
        data = _model_mouse_action_data(action_data)
        return f"MOUSE(row={data['row']}, col={data['col']})"
    return to_model_action(action_name)


def _is_engine_game_over(game: taaf.game.Game) -> bool:
    return game.current_state.raw.state == arcengine.GameState.GAME_OVER


def _is_run_complete(game: taaf.game.Game) -> bool:
    return game.current_state.raw.state == arcengine.GameState.WIN


def _write_transcript_html(transcript_path: Path, html_path: Path, title: str) -> None:
    if not transcript_path.exists():
        return
    html_path.parent.mkdir(parents=True, exist_ok=True)
    text = transcript_path.read_text(encoding="utf-8")
    body = (
        '<!doctype html>\n<html><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title>"
        "<style>"
        "body{background:#1e1e1e;color:#e0e0e0;font-family:-apple-system,system-ui,sans-serif;"
        "padding:20px;max-width:1100px;margin:0 auto;line-height:1.4;}"
        "h1{color:#fff;}pre{white-space:pre-wrap;background:#111;padding:16px;border-radius:6px;"
        "border:1px solid #333;overflow:auto;}"
        "</style></head><body>"
        f"<h1>{html.escape(title)}</h1><pre>{html.escape(text)}</pre>"
        "</body></html>\n"
    )
    html_path.write_text(body, encoding="utf-8")


@dataclass
class _HarnessGameSession:
    solver: "HarnessSolver"
    game: taaf.game.Game
    analyzer: Any
    game_index: int
    pass_index: int
    state_path: Path
    transcript_path: Path
    analysis_html_relpath: str
    stop_event: threading.Event
    viewer_data_path: Path
    started_at: float = field(default_factory=time.monotonic)
    history_entries: list[HistoryEntry] = field(default_factory=list)
    viewer_events: list[dict[str, Any]] = field(default_factory=list)
    analysis_step: int = 0
    last_engine_action: str | None = None
    token_baseline: int = 0
    cut_loss_note: str | None = None
    _viewer_events_flushed: int = field(default=0, init=False, repr=False)
    # Visited-state instrument, per level. ``_seen_states`` maps interior board key ->
    # the action number that first reached it, so a repeat can name when it happened.
    _seen_states: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _seen_level: int = field(default=-1, init=False, repr=False)
    _level_actions: int = field(default=0, init=False, repr=False)
    _level_dead_actions: int = field(default=0, init=False, repr=False)
    _dead_streak: int = field(default=0, init=False, repr=False)
    # Cross-turn novelty frontier, per level: interior board key of the board an action was
    # taken FROM -> {action_display: "new" | "seen"}. Survives context trimming because it is
    # rebuilt into every action result rather than remembered from the transcript.
    _state_tried: dict[str, dict[str, str]] = field(default_factory=dict, init=False, repr=False)

    def current_frame(self) -> Frame:
        return Frame(
            grid=_grid_from_state(self.game.current_state),
            step=self.action_count,
            level=_level_number(self.game),
        )

    def write_runtime_state(self) -> None:
        write_runtime_state(
            self.state_path,
            current_frame=self.current_frame(),
            history=self.history_entries,
        )

    def seed_initial_history(self) -> None:
        if not self.history_entries:
            self.history_entries.append(
                HistoryEntry(action="", frame=self.current_frame())
            )

    @property
    def action_count(self) -> int:
        run = self.game.game_run
        return len(run.history) if run is not None else 0

    def runtime_limit_reached(self) -> bool:
        if self.solver.max_runtime_s_per_game is None:
            return False
        return (
            time.monotonic() - self.started_at
        ) >= self.solver.max_runtime_s_per_game

    def timing_payload(self) -> dict[str, float | None]:
        elapsed = max(0.0, time.monotonic() - self.started_at)
        if self.solver.max_runtime_s_per_game is None:
            remaining = None
        else:
            remaining = max(0.0, self.solver.max_runtime_s_per_game - elapsed)
        return {"run_elapsed_seconds": elapsed, "time_remaining_seconds": remaining}

    def request_timeout_seconds(self) -> float | None:
        candidates: list[float] = []
        configured = getattr(self.analyzer, "_timeout", None)
        try:
            if configured is not None:
                candidates.append(float(configured))
        except (TypeError, ValueError):
            pass
        if self.solver.max_runtime_s_per_game is not None:
            remaining = self.timing_payload()["time_remaining_seconds"]
            if remaining is not None:
                candidates.append(float(remaining))
        soft_remaining = self.solver.soft_time_remaining_seconds()
        if soft_remaining is not None:
            candidates.append(soft_remaining)
        if not candidates:
            return None
        return max(0.1, min(candidates))

    def _reset_visited_states(
        self,
        completed: int,
        seed_grid: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        """Start a fresh visited-state set for a level.

        Novelty only means anything within one level — a new level is a new board, so
        carrying keys across the transition would flag the fresh scene as a repeat.
        """
        self._seen_states = {}
        self._seen_level = completed
        self._level_actions = 0
        self._level_dead_actions = 0
        self._dead_streak = 0
        self._state_tried = {}
        if seed_grid:
            key = _interior_state_key(seed_grid)
            if key is not None:
                self._seen_states[key] = self.action_count

    def _note_visited_state(
        self,
        new_grid: tuple[tuple[int, ...], ...],
        completed: int,
        action_name: str,
        previous_key: str | None = None,
        action_display: str | None = None,
    ) -> dict[str, Any]:
        """Record the post-action board and report whether this level has been here before."""
        if completed != self._seen_level:
            # Level transition: the action is charged to the level it cleared, so reseed
            # from the new scene and do not count it against the new level's budget.
            self._reset_visited_states(completed, seed_grid=new_grid)
            return {
                "repeat_state": False,
                "level_actions": 0,
                "novel_states": len(self._seen_states),
                "dead_action_streak": 0,
            }

        self._level_actions += 1
        key = _interior_state_key(new_grid)
        repeat_of = None if key is None else self._seen_states.get(key)
        if key is not None and repeat_of is None:
            self._seen_states[key] = self.action_count
            self._dead_streak = 0
        elif repeat_of is not None:
            self._level_dead_actions += 1
            # RESET is *supposed* to return to the level-start board, so it is a repeat by
            # construction. Report it, but do not let it trip the loop-mode budget — the
            # model legitimately needs to replay the level right after resetting.
            if action_name != "RESET":
                self._dead_streak += 1

        # Record the edge we just traversed: from `previous_key`, `action_display` led to a
        # board that was either new or already seen. In a deterministic game a "seen" outcome
        # makes that action a proven dead move from that board, for the rest of the level.
        if _FRONTIER_ENABLED and previous_key is not None and action_display:
            edges = self._state_tried.setdefault(previous_key, {})
            if len(edges) < _FRONTIER_MAX_TRIED * 4:
                edges[str(action_display)] = "seen" if repeat_of is not None else "new"

        info: dict[str, Any] = {
            "repeat_state": repeat_of is not None,
            "level_actions": self._level_actions,
            "novel_states": len(self._seen_states),
            "dead_actions": self._level_dead_actions,
            "dead_action_streak": self._dead_streak,
        }
        if repeat_of is not None:
            info["repeat_of_action_num"] = repeat_of
        return info

    def _frontier_payload(
        self,
        current_grid: tuple[tuple[int, ...], ...],
        valid_actions: list[str],
    ) -> dict[str, Any]:
        """What has and has not been tried from the board the agent is standing on now.

        The expensive failure this addresses is cross-turn cycling: bp35 spent 33 actions on
        10 distinct boards while its naive `board_changed` rate was 0.0%, i.e. every action
        moved some pixel and nothing looked wrong. Handing back the untried actions at the
        current board turns "you are looping" (which the agent already knew and could not
        act on) into a concrete next move.
        """
        if not _FRONTIER_ENABLED:
            return {}
        key = _interior_state_key(current_grid)
        if key is None:
            return {}
        edges = self._state_tried.get(key) or {}
        # Clicks carry coordinates, so they are their own action per target and must not be
        # counted as "the click action has been tried"; a board usually has many worthwhile
        # targets. They are reported separately as clicks_tried_here / click_targets_here.
        click_prefix = f"{_CLICK_MODEL_LABEL}("
        clicks = [label for label in edges if label.startswith(click_prefix)]
        non_clicks = {label: outcome for label, outcome in edges.items() if not label.startswith(click_prefix)}
        # The click action must never be advertised as untried. Every click is recorded per
        # target (`MOUSE(row=, col=)`), so the bare label can never appear in `non_clicks`;
        # listing it here told the model, on EVERY board and for the whole run, that clicking
        # was an untouched source of new information. Combined with the prompt rule to treat
        # `untried_here` as the cheapest source of new information that is a standing order to
        # click -- quadratically expensive under (baseline/actions)^2, and exactly what the
        # per-turn click cap exists to suppress.
        untried = [
            name
            for name in valid_actions
            if name != _CLICK_MODEL_LABEL and name not in non_clicks
        ]

        payload: dict[str, Any] = {}
        if non_clicks:
            dead = sorted(label for label, outcome in non_clicks.items() if outcome == "seen")
            if dead:
                payload["dead_moves_here"] = dead[:_FRONTIER_MAX_TRIED]
            explored = sorted(label for label, outcome in non_clicks.items() if outcome == "new")
            if explored:
                payload["tried_here"] = explored[:_FRONTIER_MAX_TRIED]
        if untried:
            payload["untried_here"] = untried[:_FRONTIER_MAX_TRIED]
        if clicks:
            payload["clicks_tried_here"] = len(clicks)
            payload["click_targets_here"] = sorted(clicks)[:_FRONTIER_MAX_CLICKS]
        return payload

    def _time_cut_loss_reached(self, run: Any) -> bool:
        """Abandon a game that has burned most of its clock without clearing a single level.

        The action-count cut below CANNOT fire in practice. It abandons a level at
        ``max(2.0 * baseline, cut_loss_min_level_actions)``; a scored rerun hides baselines
        (R11.02) so only the floor binds, and the floor is 250 while games actually get 56-103
        actions each. Verified across three runs: cut_loss fired **0 times** in every shipped
        config, while 12 of 25 games ran their full 132-minute cap to score exactly 0.00,
        consuming 42-45% of the whole action budget for nothing.

        Time is the resource that is actually scarce and actually observable, so cut on that
        instead. A game that has spent this fraction of its per-game budget without completing
        ANY level is the pathological case: it is not banking score and it is holding a
        concurrency slot. Releasing the slot matters more in the scored rerun than offline —
        there are 110 games and only 28 slots, so a freed slot starts the next game early,
        whereas offline (25 games, one wave) it only hands decode bandwidth to its neighbours.

        Deliberately restricted to zero-level games. A game that has cleared level 1 is banking
        weight ``i+1`` on anything further it clears, so it earns more patience.

        ``LOCAL_ANALYZER_TIME_CUT_LOSS_PCT=0`` disables this and restores the old behaviour.
        """
        if _TIME_CUT_LOSS_PCT <= 0:
            return False
        budget = self.solver.max_runtime_s_per_game
        if not budget:
            return False
        if (run.levels_completed or 0) > 0:
            return False
        elapsed = time.monotonic() - self.started_at
        if elapsed < budget * (_TIME_CUT_LOSS_PCT / 100.0):
            return False
        if self.cut_loss_note is None:
            self.cut_loss_note = (
                f"cut_loss: abandoned after {elapsed / 60:.0f} min "
                f"({_TIME_CUT_LOSS_PCT}% of the {budget / 60:.0f} min budget) with 0 levels "
                f"completed and {self.action_count} actions spent; releasing the slot"
            )
            run.solver_note = self.cut_loss_note
        return True

    def cut_loss_reached(self) -> bool:
        """True once the current level has absorbed more actions than it can repay.

        A level scores ``(baseline/actions)**2``, so a level already far past its
        baseline is worth almost nothing even if it is eventually cleared — while
        it keeps consuming a share of the shared vLLM decode bandwidth that the
        games still making progress need. Completed levels keep their score; only
        the unfinished one is abandoned.
        """
        run = self.game.game_run
        if run is None:
            return False
        # Budget-relative cut comes first: it is the only one that can fire when the
        # per-game action count is small and baselines are hidden.
        if self._time_cut_loss_reached(run):
            return True
        multiple = self.solver.cut_loss_baseline_multiple
        if multiple is None:
            return False
        level_idx = run.levels_completed
        if level_idx >= len(run.actions_per_level):
            return False
        spent = run.actions_per_level[level_idx]
        floor = float(self.solver.cut_loss_min_level_actions)
        baselines = run.base_actions_per_level
        # Submission mode hides baselines (R11.02), so fall back to the floor alone
        # rather than disabling the cut entirely — the pathological games are the
        # ones hundreds of actions deep on a single level.
        if baselines and level_idx < len(baselines):
            baseline: int | None = baselines[level_idx]
            threshold = max(multiple * baseline, floor)
        else:
            baseline = None
            threshold = floor
        if spent < threshold:
            return False
        if self.cut_loss_note is None:
            baseline_text = "baseline hidden" if baseline is None else f"baseline {baseline}"
            self.cut_loss_note = (
                f"cut_loss: abandoned on level {level_idx + 1} after {spent} actions "
                f"({baseline_text}, threshold {int(threshold)}); "
                f"{run.levels_completed} level(s) completed"
            )
            run.solver_note = self.cut_loss_note
        return True

    def should_stop(self) -> bool:
        run = self.game.game_run
        if run is None or run.state != "playing":
            return True
        if self.stop_event.is_set():
            return True
        if _is_run_complete(self.game):
            return True
        if self.runtime_limit_reached():
            return True
        if (
            self.solver.max_actions_per_game is not None
            and self.action_count >= self.solver.max_actions_per_game
        ):
            return True
        if self.cut_loss_reached():
            return True
        return False

    def play(self) -> None:
        run = self.game.game_run
        assert run is not None, "TAAF starts games before invoking the solver."
        run.solver_analysis_html = self.analysis_html_relpath
        self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
        self.transcript_path.touch(exist_ok=True)
        self.token_baseline = _analyzer_reported_tokens(self.analyzer)
        self._reset_visited_states(
            int(self.game.current_state.levels_completed),
            seed_grid=_grid_from_state(self.game.current_state),
        )
        self.seed_initial_history()
        self.write_runtime_state()
        self._append_initial_viewer_event()
        self.write_viewer_payload()
        try:
            retry_analysis_step: int | None = None
            while not self.should_stop():
                if (
                    _is_engine_game_over(self.game)
                    and self.last_engine_action != "RESET"
                ):
                    self._execute_auto_reset()
                    continue

                if retry_analysis_step is None:
                    self.analysis_step += 1
                    analysis_step = self.analysis_step
                else:
                    analysis_step = retry_analysis_step

                self.write_runtime_state()
                transcript_before = self._read_transcript_bytes()
                try:
                    result = self.analyzer.analyze(
                        self.state_path,
                        self.action_count,
                        valid_actions=_engine_action_names(self.game),
                        step_env=self.step_env,
                        transcript_path=self.transcript_path,
                        analysis_step=analysis_step,
                        request_timeout_seconds=self.request_timeout_seconds(),
                        should_stop=self.should_stop,
                    )
                finally:
                    transcript_delta = self._transcript_delta_since(transcript_before)
                    if transcript_delta.strip():
                        self._append_analysis_viewer_event(
                            analysis_step, transcript_delta
                        )
                        self.write_viewer_payload()
                if result is None:
                    raise RuntimeError("Analyzer did not return a result.")
                if result.retryable_failure:
                    retry_analysis_step = analysis_step
                    if self.should_stop():
                        break
                    time.sleep(ANALYZER_RETRY_BACKOFF_SECONDS)
                    continue

                retry_analysis_step = None
                if getattr(result, "yielded_control", False):
                    retry_analysis_step = analysis_step
                    continue
                if not result.step_executed:
                    continue
        except Exception as exc:
            if run.final_score is None:
                run.solver_note = f"error: {type(exc).__name__}: {exc}"
                if run.state == "playing":
                    run.state = "crashed"
                self._finish_if_needed()
        finally:
            total_tokens = _analyzer_reported_tokens(self.analyzer)
            if run.solver_note is None:
                run.solver_note = f"tokens={total_tokens}"
            elif self.cut_loss_note is not None and run.solver_note == self.cut_loss_note:
                run.solver_note = f"{self.cut_loss_note}; tokens={total_tokens}"
            self._finish_if_needed()
            self.state_path.unlink(missing_ok=True)
            self._write_analysis_html()
            self.write_viewer_payload()

    def _finish_if_needed(self) -> None:
        run = self.game.game_run
        if run is not None and run.final_score is None:
            if self.stop_event.is_set() and run.state == "playing":
                run.state = "cancelled"
            self.game.finish_game()

    def _write_analysis_html(self) -> None:
        if self.solver.job_dir is None:
            return
        _write_transcript_html(
            self.transcript_path,
            self.solver.job_dir / self.analysis_html_relpath,
            f"{self.game.game_run.game_id if self.game.game_run else self.game_index} analysis",
        )

    def _read_transcript_bytes(self) -> bytes:
        try:
            return self.transcript_path.read_bytes()
        except OSError:
            return b""

    def _transcript_delta_since(self, previous_transcript: bytes) -> str:
        try:
            current_size = self.transcript_path.stat().st_size
            previous_size = len(previous_transcript)
            with self.transcript_path.open("rb") as file:
                if current_size >= previous_size:
                    current_prefix = file.read(previous_size)
                    if current_prefix == previous_transcript:
                        return file.read().decode("utf-8", errors="replace").strip()
                    file.seek(0)
                return file.read().decode("utf-8", errors="replace").strip()
        except OSError:
            return ""

    def _base_viewer_event(self, frame: Frame) -> dict[str, Any]:
        run = self.game.game_run
        raw_state = self.game.current_state.raw.state
        return {
            "board": [list(row) for row in frame.grid],
            "board_ascii": frame.ascii,
            "score": int(self.game.current_state.levels_completed),
            "state": raw_state.name,
            "level": frame.level,
            "run_status": run.state if run is not None else "playing",
        }

    def _append_initial_viewer_event(self) -> None:
        if self.viewer_events:
            return
        frame = self.current_frame()
        self.viewer_events.append(
            {
                **self._base_viewer_event(frame),
                "type": "initial",
                "title": "Initial State",
                "action_num": self.action_count,
                "analysis_step": None,
                "action_display": "RESET",
                "reward": 0.0,
            }
        )

    def _append_analysis_viewer_event(
        self, analysis_step: int, transcript: str
    ) -> None:
        frame = self.current_frame()
        self.viewer_events.append(
            {
                **self._base_viewer_event(frame),
                "type": "analysis",
                "title": f"Analysis Step {analysis_step}",
                "action_num": self.action_count,
                "analysis_step": analysis_step,
                "transcript": transcript,
            }
        )

    def _append_action_viewer_event(
        self, payload: dict[str, Any], frame: Frame
    ) -> None:
        self.viewer_events.append(
            {
                **self._base_viewer_event(frame),
                "type": "action",
                "title": f"Action {int(payload.get('action_num') or self.action_count)}",
                "action_num": int(payload.get("action_num") or self.action_count),
                "analysis_step": self.analysis_step,
                "action_name": payload.get("action_name"),
                "action_display": payload.get("action_display"),
                "reward": payload.get("reward"),
                "board_changed": payload.get("board_changed"),
                "done": payload.get("done"),
                "level_completed": payload.get("level_completed"),
                "game_over": payload.get("game_over"),
                "run_complete": payload.get("run_complete"),
                "batch_index": payload.get("batch_index"),
                "batch_size": payload.get("batch_size"),
                # Needed to grade predictions offline. `board_changed` alone cannot distinguish a
                # HUD/timer tick from real gameplay, and that distinction IS the prediction the
                # agent is being asked to make, so without these two the offline metric can only
                # report "unscorable".
                "changed_cells": payload.get("changed_cells"),
                "change_confined_to_edge": payload.get("change_confined_to_edge"),
                # The prediction target: did this land on a board this level already visited?
                "repeat_state": payload.get("repeat_state"),
            }
        )

    def write_viewer_payload(self) -> None:
        if self.solver.job_dir is None:
            return
        self.viewer_data_path.parent.mkdir(parents=True, exist_ok=True)
        run = self.game.game_run
        last_event_source = next(
            (
                event
                for event in reversed(self.viewer_events)
                if event.get("type") == "action"
            ),
            self.viewer_events[-1] if self.viewer_events else {},
        )
        last_event = dict(last_event_source)
        last_event.pop("board", None)
        last_event.pop("board_ascii", None)
        last_event.pop("transcript", None)
        payload = {
            "game_id": run.game_id if run is not None else str(self.game_index),
            "agent_name": self.solver.label,
            "status": run.state if run is not None else "playing",
            "pass_index": self.pass_index,
            "pass_label": str(self.pass_index),
            "eventCount": len(self.viewer_events),
            "lastEvent": last_event,
            "viewer_steps": [],
            "replay_url": self.analysis_html_relpath,
        }
        if run is not None:
            payload.update(
                {
                    "levels_completed": run.levels_completed,
                    "total_levels": run.number_of_levels,
                    "actions_per_level": list(run.actions_per_level),
                    "final_score": run.final_score,
                }
            )
        if self._viewer_events_flushed == 0:
            reset_raw_events_sidecar(self.viewer_data_path)
        append_raw_events_sidecar(
            self.viewer_data_path, self.viewer_events[self._viewer_events_flushed :]
        )
        self._viewer_events_flushed = len(self.viewer_events)
        tmp_path = self.viewer_data_path.with_suffix(
            f"{self.viewer_data_path.suffix}.tmp"
        )
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.viewer_data_path)

    def _normalize_actions(
        self, arguments: dict[str, Any]
    ) -> tuple[list[arcengine.ActionInput] | None, str | None]:
        has_single = bool(str(arguments.get("action", "")).strip())
        has_batch = arguments.get("actions") is not None
        if has_single and has_batch:
            return None, "Use either `action` or `actions`, not both."

        if has_batch:
            raw_actions = arguments.get("actions")
            if not isinstance(raw_actions, list):
                return None, "`actions` must be a JSON array of action objects."
            if not raw_actions:
                return None, "`actions` must contain at least one action."
        else:
            if not has_single:
                return None, "step_env requires `action` or `actions`."
            raw_actions = [
                {
                    "action": arguments.get("action"),
                    "row": arguments.get("row"),
                    "col": arguments.get("col"),
                }
            ]

        actions: list[arcengine.ActionInput] = []
        for index, raw_action in enumerate(raw_actions, start=1):
            if not isinstance(raw_action, dict):
                return None, f"Action {index} must be a JSON object."
            action_name = to_engine_action(raw_action.get("action"))
            if not action_name:
                return (
                    None,
                    f"Unknown action at index {index}: {raw_action.get('action')!r}",
                )
            action_id = arcengine.GameAction.from_name(action_name)
            data: dict[str, Any] = {}
            if action_id == arcengine.GameAction.ACTION6:
                try:
                    row = max(0, min(63, int(raw_action["row"])))
                    column = max(0, min(63, int(raw_action["col"])))
                    data = {
                        "x": column,
                        "y": row,
                    }
                except (KeyError, TypeError, ValueError):
                    return (
                        None,
                        f"MOUSE action at index {index} requires integer row and col arguments.",
                    )
            actions.append(arcengine.ActionInput(id=action_id, data=data))
        return actions, None

    def _error_payload(self, message: str) -> dict[str, Any]:
        return {
            "executed": False,
            "error": message,
            "valid_actions": to_model_actions(_engine_action_names(self.game)),
            **self.timing_payload(),
        }

    def _terminal_payload(
        self, requested_actions: list[arcengine.ActionInput]
    ) -> dict[str, Any]:
        raw_state = self.game.current_state.raw.state
        is_game_over = raw_state == arcengine.GameState.GAME_OVER
        is_win = raw_state == arcengine.GameState.WIN
        requested = [
            _format_action_display(action.id.name, dict(action.data))
            for action in requested_actions
        ]
        stop_reason = (
            "run_complete" if is_win else "game_over" if is_game_over else "stopped"
        )
        return {
            "executed": False,
            "error": "No action was executed because the current game state is terminal or stopping.",
            "action_num": self.action_count,
            "level": _level_number(self.game),
            "score": int(self.game.current_state.levels_completed),
            "state": raw_state.name,
            "valid_actions": [],
            "board_changed": False,
            "done": is_win,
            "level_completed": False,
            "game_over": is_game_over,
            "run_complete": is_win,
            "batched": len(requested_actions) > 1,
            "requested_count": len(requested_actions),
            "executed_count": 0,
            "requested_actions": requested,
            "executed_actions": [],
            "stopped_early": True,
            "stop_reason": stop_reason,
            **self.timing_payload(),
        }

    def step_env(self, arguments: dict[str, Any]) -> dict[str, Any]:
        requested_actions, error = self._normalize_actions(arguments)
        if error is not None or requested_actions is None:
            return self._error_payload(error or "Could not parse action request.")
        if self.should_stop() or _is_engine_game_over(self.game):
            return self._terminal_payload(requested_actions)

        executed_payloads: list[dict[str, Any]] = []
        total_reward = 0.0
        stop_reason: str | None = None
        batch_repeats = 0
        batch_size = len(requested_actions)
        requested_displays = [
            _format_action_display(action.id.name, dict(action.data))
            for action in requested_actions
        ]

        for batch_index, action in enumerate(requested_actions, start=1):
            if self.should_stop():
                stop_reason = "stopped"
                break
            if action.id.value not in self.game.current_state.available_actions:
                message = f"{_format_action_display(action.id.name, dict(action.data))} is not valid right now."
                if executed_payloads:
                    stop_reason = "invalid_action"
                    break
                return self._error_payload(message)

            try:
                payload = self._execute_action(
                    action,
                    batch_index=batch_index,
                    batch_size=batch_size,
                    flush_viewer_payload=False,
                )
            except Exception as exc:
                if executed_payloads:
                    stop_reason = "action_error"
                    break
                return self._error_payload(f"{type(exc).__name__}: {exc}")
            executed_payloads.append(payload)
            total_reward += float(payload.get("reward", 0.0) or 0.0)

            if payload.get("run_complete"):
                stop_reason = "run_complete"
                break
            if payload.get("game_over"):
                stop_reason = "game_over"
                break
            if payload.get("level_completed"):
                stop_reason = "level_completed"
                break
            # Mid-turn abort. Checked last so a batch that repeats a state but also completed
            # the level still reports the level, not the repeat.
            if payload.get("repeat_state"):
                batch_repeats += 1
                if _BATCH_REPEAT_ABORT > 0 and batch_repeats >= _BATCH_REPEAT_ABORT:
                    stop_reason = "repeat_state"
                    break

        if not executed_payloads:
            return self._error_payload("No action was executed.")

        final_payload = dict(executed_payloads[-1])
        final_payload["reward"] = total_reward
        final_payload["last_reward"] = executed_payloads[-1].get("reward", 0.0)
        final_payload["batched"] = batch_size > 1
        final_payload["requested_count"] = batch_size
        final_payload["executed_count"] = len(executed_payloads)
        final_payload["requested_actions"] = requested_displays
        final_payload["executed_actions"] = [
            str(item.get("action_display") or item.get("action_name") or "")
            for item in executed_payloads
        ]
        final_payload["board_changed"] = any(
            bool(item.get("board_changed")) for item in executed_payloads
        )
        # Aggregate the HUD-vs-gameplay change hint consistently with board_changed=any:
        # only call the whole sequence "edge-confined" when every board-changing action
        # in it was edge-confined; report the largest single-action changed-cell count.
        _changing = [item for item in executed_payloads if item.get("board_changed")]
        final_payload["change_confined_to_edge"] = bool(_changing) and all(
            bool(item.get("change_confined_to_edge")) for item in _changing
        )
        _changed_cells = [
            item.get("changed_cells")
            for item in _changing
            if isinstance(item.get("changed_cells"), int)
        ]
        if _changed_cells:
            final_payload["changed_cells"] = max(_changed_cells)
        # ``final_payload`` is a copy of the LAST action's payload, so a batch whose 2nd action
        # animated would silently drop the animation. Report the most informative one instead:
        # most transient pixels, then most frames. Summing would be meaningless -- the blocks
        # describe different points in time.
        final_payload["animation"] = pick_animation(
            [item.get("animation") for item in executed_payloads]
        )
        # repeat_state / novel_states / dead_action_streak already came from the last
        # executed action via ``executed_payloads[-1]``; add how much of the batch as a
        # whole was spent revisiting, so a 5-action sequence that went nowhere says so.
        final_payload["repeat_states_in_batch"] = sum(
            1 for item in executed_payloads if item.get("repeat_state")
        )
        final_payload["stopped_early"] = len(executed_payloads) < batch_size
        if stop_reason is not None:
            final_payload["stop_reason"] = stop_reason
        if stop_reason == "repeat_state":
            # Say what was skipped and why, or the model reads a short batch as an engine
            # refusal and simply re-sends the same sequence.
            final_payload["stop_detail"] = (
                f"Stopped after {len(executed_payloads)} of {batch_size} actions: that action "
                "returned the board to a position this level has already been in, so the rest "
                "of the sequence was not spent. The remaining actions were NOT rejected -- "
                "re-send them if they are still what you want. Prefer changing the plan: "
                "probe for what is gating you, or target something you have not touched."
            )
        self.write_viewer_payload()
        return final_payload

    def _execute_auto_reset(self) -> None:
        action = arcengine.ActionInput(id=arcengine.GameAction.RESET, data={})
        self._execute_action(action, batch_index=1, batch_size=1, generated_tokens=0)

    def _execute_action(
        self,
        action: arcengine.ActionInput,
        *,
        batch_index: int,
        batch_size: int,
        generated_tokens: int | None = None,
        flush_viewer_payload: bool = True,
    ) -> dict[str, Any]:
        previous_grid = _grid_from_state(self.game.current_state)
        previous_completed = int(self.game.current_state.levels_completed)
        if generated_tokens is None:
            current_tokens = _analyzer_reported_tokens(self.analyzer)
            generated_tokens = max(0, current_tokens - self.token_baseline)
            self.token_baseline = current_tokens

        new_state = self.game.execute_action(
            action, generated_tokens=generated_tokens, uncached_input_tokens=0
        )
        new_grid = _grid_from_state(new_state)
        self.last_engine_action = action.id.name
        action_display = _format_action_display(action.id.name, dict(action.data))
        current_frame = Frame(
            grid=new_grid,
            step=self.action_count,
            level=_level_number(self.game),
        )
        self.history_entries.append(
            HistoryEntry(action=action_display, frame=current_frame)
        )
        self.write_runtime_state()

        completed = int(new_state.levels_completed)
        reward = float(completed - previous_completed) / max(
            1.0, float(self.game.number_of_levels)
        )
        raw_state = new_state.raw.state
        board_changed = previous_grid != new_grid
        change_info = _describe_grid_change(previous_grid, new_grid)
        animation_info = _describe_animation(previous_grid, getattr(new_state.raw, "frame", None))
        # Type-1 detection (see _ANIMATION_ENABLED). Returns None for the ordinary single-frame
        # action, so a normal turn carries no extra tokens at all.
        animation_summary = (
            summarize_animation(
                normalize_frames(getattr(new_state.raw, "frame", None)),
                board_changed=board_changed,
            )
            if _ANIMATION_ENABLED
            else None
        )
        level_completed = bool(
            new_state.just_won_level and raw_state != arcengine.GameState.WIN
        )
        visited_info = self._note_visited_state(
            new_grid,
            completed,
            action.id.name,
            previous_key=_interior_state_key(previous_grid),
            action_display=action_display,
        )
        valid_actions = to_model_actions(_engine_action_names(self.game))
        payload = {
            "executed": True,
            "action_num": self.action_count,
            "level": _level_number(self.game),
            "score": completed,
            "reward": reward,
            "state": raw_state.name,
            "valid_actions": valid_actions,
            "board_changed": board_changed,
            "changed_cells": change_info["changed_cells"],
            "changed_bbox": change_info["changed_bbox"],
            "change_confined_to_edge": change_info["change_confined_to_edge"],
            "animation_frames": animation_info["animation_frames"],
            "animation_step_changes": animation_info["animation_step_changes"],
            "animation": animation_summary,
            "done": raw_state == arcengine.GameState.WIN,
            "level_completed": level_completed,
            "game_over": raw_state == arcengine.GameState.GAME_OVER,
            "run_complete": raw_state == arcengine.GameState.WIN,
            "action_name": action.id.name,
            "action_data": (
                _model_mouse_action_data(action.data)
                if action.id == arcengine.GameAction.ACTION6
                else dict(action.data)
            ),
            "action_display": action_display,
            "batch_index": batch_index,
            "batch_size": batch_size,
            **visited_info,
            **self._frontier_payload(new_grid, valid_actions),
            **self.timing_payload(),
        }
        self._append_action_viewer_event(payload, current_frame)
        if flush_viewer_payload:
            self.write_viewer_payload()
        return payload


@dataclass
class HarnessSolver(Solver):
    """Run the existing tool-using harness as a TAAF ``Solver``."""

    label: str = "HarnessSolver"
    model: str = ""
    analyzer_timeout: float | None = 120.0
    max_actions_per_game: int | None = None
    max_runtime_s_per_game: float | None = None
    # Cut-loss: abandon a game once one level has absorbed
    # max(cut_loss_baseline_multiple * baseline, cut_loss_min_level_actions) actions.
    # Every game shares one vLLM server at `concurrency` in parallel, so a game that
    # cannot finish its level is stealing decode bandwidth from games that can. The
    # floor keeps short-baseline levels alive: on the 2026-07-28 25-game run these
    # defaults cut 7 games and freed 884 of 3814 actions while forfeiting zero
    # levels that were actually completed. Set the multiple to None to disable.
    cut_loss_baseline_multiple: float | None = 2.0
    cut_loss_min_level_actions: int = 150
    concurrency: int = 16
    save_request_logs: bool = False
    start_local_server: bool = False
    local_server_config: str = ""
    local_server_api_key_file: str = ""
    local_server_repo_dir: str = ""
    local_server_port: int | None = None
    local_server_tensor_parallel_size: int | None = None
    local_server_count: int = 1
    kaggle_enable_vllm: bool = field(default=True, repr=False)
    kaggle_wheelhouse_dataset_source: str = field(
        default=DEFAULT_VLLM_WHEELHOUSE_DATASET_SOURCE, repr=False
    )
    kaggle_model_dataset_source: str = field(
        default=DEFAULT_QWEN_MODEL_DATASET_SOURCE, repr=False
    )
    kaggle_served_model_name: str = field(default=DEFAULT_SERVED_MODEL_NAME, repr=False)
    kaggle_vllm_port: int = field(default=DEFAULT_VLLM_PORT, repr=False)
    kaggle_vllm_max_model_len: int = field(
        default=DEFAULT_VLLM_MAX_MODEL_LEN, repr=False
    )
    kaggle_vllm_tensor_parallel_size: int = field(
        default=DEFAULT_VLLM_TENSOR_PARALLEL_SIZE, repr=False
    )
    kaggle_wheelhouse_stamp_text: str = field(
        default=DEFAULT_WHEELHOUSE_STAMP_TEXT, repr=False
    )
    cancel_drain_timeout_s: float = DEFAULT_CANCEL_DRAIN_TIMEOUT_SECONDS
    analyzer_factory: AnalyzerFactory | None = field(
        default=None, repr=False, compare=False
    )
    _stop_event: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )
    _local_server_started: bool = field(
        default=False, init=False, repr=False, compare=False
    )
    _local_server_env_overrides: dict[str, str] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _local_server_cwd: str = field(default="", init=False, repr=False, compare=False)
    _local_server_api_key: str = field(
        default="", init=False, repr=False, compare=False
    )
    _local_server_base_url: str = field(
        default="", init=False, repr=False, compare=False
    )
    _local_servers: list[_LocalServerRuntime] = field(
        default_factory=list, init=False, repr=False, compare=False
    )
    _local_server_original_env: dict[str, str | None] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    # Custom pool sized to self.concurrency: asyncio.to_thread routes onto
    # Python's default executor, capped at min(32, cpu+4) — which would
    # silently cap real concurrency below self.concurrency.
    _worker_pool: ThreadPoolExecutor | None = field(default=None, init=False, repr=False, compare=False)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["analyzer_factory"] = None
        state.pop("_stop_event", None)
        state.pop("_local_server_started", None)
        state.pop("_local_server_env_overrides", None)
        state.pop("_local_server_cwd", None)
        state.pop("_local_server_api_key", None)
        state.pop("_local_server_base_url", None)
        state.pop("_local_servers", None)
        state.pop("_local_server_original_env", None)
        state.pop("_worker_pool", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._stop_event = threading.Event()
        self._local_server_started = False
        self._local_server_env_overrides = {}
        self._local_server_cwd = ""
        self._local_server_api_key = ""
        self._local_server_base_url = ""
        self._local_servers = []
        self._local_server_original_env = {}
        self._worker_pool = None

    def __deepcopy__(self, memo: dict[int, Any]) -> "HarnessSolver":
        cls = type(self)
        new = cls.__new__(cls)
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            if key == "_stop_event":
                object.__setattr__(new, key, threading.Event())
            elif key == "analyzer_factory":
                object.__setattr__(new, key, value)
            elif key == "_local_servers":
                object.__setattr__(new, key, [])
            elif key == "_local_server_original_env":
                object.__setattr__(new, key, {})
            elif key == "_worker_pool":
                object.__setattr__(new, key, None)
            else:
                object.__setattr__(new, key, copy.deepcopy(value, memo))
        return new

    @property
    def kaggle_dataset_sources(self) -> list[str]:
        if not self.kaggle_enable_vllm:
            return []
        return duck_kaggle_dataset_sources(self._kaggle_vllm_config())

    @property
    def kaggle_setup_commands(self) -> list[str]:
        if not self.kaggle_enable_vllm:
            return []
        return [duck_kaggle_setup_command(self._kaggle_vllm_config())]

    @property
    def kaggle_teardown_commands(self) -> list[str]:
        if not self.kaggle_enable_vllm:
            return []
        return [duck_kaggle_teardown_command()]

    def _kaggle_vllm_config(self) -> DuckKaggleVllmConfig:
        return DuckKaggleVllmConfig(
            wheelhouse_dataset_source=self.kaggle_wheelhouse_dataset_source,
            model_dataset_source=self.kaggle_model_dataset_source,
            served_model_name=self.kaggle_served_model_name,
            vllm_port=self.kaggle_vllm_port,
            max_model_len=self.kaggle_vllm_max_model_len,
            tensor_parallel_size=self.kaggle_vllm_tensor_parallel_size,
            wheelhouse_stamp_text=self.kaggle_wheelhouse_stamp_text,
        )

    def _setup(self) -> None:
        if self.start_local_server:
            self._start_local_servers()
        self._worker_pool = ThreadPoolExecutor(
            max_workers=max(1, int(self.concurrency)),
            thread_name_prefix="harness-game",
        )

    def _teardown(self) -> None:
        if self._local_server_started:
            self._stop_local_servers()
        if self._worker_pool is not None:
            self._worker_pool.shutdown(wait=False)
            self._worker_pool = None

    async def _run_games(self, games: list[taaf.game.Game]) -> None:
        self._stop_event.clear()
        semaphore = asyncio.Semaphore(max(1, int(self.concurrency)))
        pass_indices_by_game_id: dict[str, int] = {}
        loop = asyncio.get_running_loop()
        pool = self._worker_pool

        async def run_one(index: int, pass_index: int, game: taaf.game.Game) -> None:
            async with semaphore:
                args = (game, index, pass_index, self._local_server_for_game_index(index))
                if pool is not None:
                    await loop.run_in_executor(pool, functools.partial(self._play_one, *args))
                else:
                    # _setup wasn't called (direct test invocation).
                    await asyncio.to_thread(self._play_one, *args)

        tasks: list[asyncio.Task[None]] = []
        for index, game in enumerate(games):
            game_id = game.game_run.game_id if game.game_run is not None else str(index)
            pass_index = pass_indices_by_game_id.get(game_id, 0)
            pass_indices_by_game_id[game_id] = pass_index + 1
            tasks.append(asyncio.create_task(run_one(index, pass_index, game)))
        try:
            await asyncio.gather(
                *(asyncio.shield(task) for task in tasks), return_exceptions=True
            )
        except asyncio.CancelledError:
            self._stop_event.set()
            await self._drain_game_tasks(tasks)
            self._finish_remaining(games)
            raise

    async def _drain_game_tasks(self, tasks: list[asyncio.Task[None]]) -> None:
        if not tasks:
            return
        timeout = max(0.0, float(self.cancel_drain_timeout_s))
        if timeout == 0.0:
            return
        done, _pending = await asyncio.wait(tasks, timeout=timeout)
        if done:
            await asyncio.gather(*done, return_exceptions=True)

    def _start_local_servers(self) -> None:
        server_count = self._resolved_local_server_count()
        started: list[_LocalServerRuntime] = []
        self._capture_local_server_process_env()
        try:
            for server_index in range(server_count):
                runtime = self._local_server_settings(
                    server_index=server_index, server_count=server_count
                )
                print(
                    "Starting local inference server inside solver setup "
                    f"(server {server_index + 1}/{server_count})"
                )
                subprocess.run(
                    ["make", "server"],
                    cwd=runtime.repo_dir,
                    env=self._local_server_env(runtime.env_overrides),
                    check=True,
                )
                if runtime.api_key_file.is_file():
                    runtime.api_key = runtime.api_key_file.read_text(
                        encoding="utf-8"
                    ).strip()
                started.append(runtime)
        except Exception:
            self._local_servers = started
            self._local_server_started = bool(started)
            with contextlib.suppress(Exception):
                self._stop_local_servers()
            raise

        self._local_servers = started
        self._local_server_started = bool(started)
        if started:
            first = started[0]
            self._local_server_cwd = str(first.repo_dir)
            self._local_server_env_overrides = first.env_overrides
            self._local_server_api_key = first.api_key
            self._local_server_base_url = first.base_url
            if first.api_key:
                os.environ["LOCAL_ANALYZER_API_KEY"] = first.api_key
                os.environ["OPENAI_API_KEY"] = first.api_key
            if first.base_url:
                os.environ["LOCAL_ANALYZER_BASE_URL"] = first.base_url
                os.environ["OPENAI_BASE_URL"] = first.base_url
                os.environ["LOCAL_ANALYZER_PROVIDER"] = "vllm"
                os.environ["OPENAI_PROVIDER"] = "vllm"

    def _stop_local_servers(self) -> None:
        runtimes = list(reversed(self._local_servers))
        if not runtimes and self._local_server_env_overrides:
            repo_dir = (
                Path(self._local_server_cwd)
                if self._local_server_cwd
                else self._local_server_repo_dir()
            )
            runtimes = [
                _LocalServerRuntime(
                    index=0,
                    repo_dir=repo_dir,
                    api_key_file=Path(
                        self._local_server_env_overrides.get("SERVER_API_KEY_FILE", "")
                    ),
                    env_overrides=self._local_server_env_overrides,
                    base_url=self._local_server_base_url,
                    api_key=self._local_server_api_key,
                )
            ]
        try:
            for runtime in runtimes:
                subprocess.run(
                    ["make", "stop-server"],
                    cwd=runtime.repo_dir,
                    env=self._local_server_env(runtime.env_overrides),
                    check=False,
                )
        finally:
            self._local_servers = []
            self._local_server_started = False
            self._restore_local_server_process_env()

    def _capture_local_server_process_env(self) -> None:
        self._local_server_original_env = {
            key: os.environ.get(key) for key in _LOCAL_SERVER_PROCESS_ENV_KEYS
        }

    def _restore_local_server_process_env(self) -> None:
        if not self._local_server_original_env:
            return
        for key, value in self._local_server_original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._local_server_original_env = {}

    def _local_server_settings(
        self, *, server_index: int, server_count: int
    ) -> _LocalServerRuntime:
        config_path = self.local_server_config.strip()
        if not config_path:
            raise ValueError(
                "local_server_config is required when start_local_server is enabled."
            )

        repo_dir = self._local_server_repo_dir()
        run_dir = (self.job_dir or Path.cwd()).resolve()
        api_key_file = self._local_server_api_key_path(
            server_index=server_index,
            server_count=server_count,
            run_dir=run_dir,
        )
        pid_path = run_dir / (
            "server.pid" if server_count <= 1 else f"server-{server_index}.pid"
        )
        log_path = run_dir / (
            "server.log" if server_count <= 1 else f"server-{server_index}.log"
        )
        port = self._local_server_port(server_index=server_index)
        base_url = f"http://127.0.0.1:{port}/v1" if port is not None else ""
        env_overrides = {
            "CONFIG_PATH": config_path,
            "SERVER_API_KEY_FILE": str(api_key_file),
            "SERVER_PID": str(pid_path),
            "SERVER_LOG": str(log_path),
            "SERVER_TAIL_ON_WAIT": "true",
            "UV_PROJECT_ENVIRONMENT": str(repo_dir / ".venv"),
        }
        venv_python = self._local_server_venv_python(repo_dir)
        if venv_python is not None:
            env_overrides["SERVER_VENV_PYTHON"] = str(venv_python)
            env_overrides["PYTHON"] = str(venv_python)
        if port is not None:
            env_overrides.update(
                {
                    "SERVER_PORT": str(port),
                    "LOCAL_ANALYZER_BASE_URL": base_url,
                    "OPENAI_BASE_URL": base_url,
                    "LOCAL_ANALYZER_PROVIDER": "vllm",
                    "OPENAI_PROVIDER": "vllm",
                }
            )
        if self.local_server_tensor_parallel_size is not None:
            env_overrides["SERVER_TENSOR_PARALLEL_SIZE"] = str(
                int(self.local_server_tensor_parallel_size)
            )
        if server_count > 1:
            env_overrides["CUDA_VISIBLE_DEVICES"] = (
                self._cuda_visible_device_for_server(server_index)
            )
        return _LocalServerRuntime(
            index=server_index,
            repo_dir=repo_dir,
            api_key_file=api_key_file,
            env_overrides=env_overrides,
            base_url=base_url,
        )

    def _resolved_local_server_count(self) -> int:
        if not self.start_local_server:
            return 0
        return max(1, int(self.local_server_count or 1))

    def _local_server_port(self, *, server_index: int) -> int | None:
        if self.local_server_port is None:
            return None
        return int(self.local_server_port) + int(server_index)

    def _local_server_api_key_path(
        self, *, server_index: int, server_count: int, run_dir: Path
    ) -> Path:
        default_name = (
            "server-api-key" if server_count <= 1 else f"server-{server_index}-api-key"
        )
        base_path = self._resolve_local_server_path(
            self.local_server_api_key_file, default=run_dir / default_name
        )
        if server_count <= 1 or not str(self.local_server_api_key_file or "").strip():
            return base_path
        suffix = base_path.suffix
        stem = base_path.name[: -len(suffix)] if suffix else base_path.name
        return base_path.with_name(f"{stem}-{server_index}{suffix}")

    def _cuda_visible_device_for_server(self, server_index: int) -> str:
        visible_devices = [
            device.strip()
            for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if device.strip()
        ]
        if server_index < len(visible_devices):
            return visible_devices[server_index]
        return str(server_index)

    def _local_server_repo_dir(self) -> Path:
        repo_dir = (
            Path(self.local_server_repo_dir).expanduser()
            if self.local_server_repo_dir
            else Path(__file__).parents[2]
        )
        repo_dir = repo_dir.resolve()
        if not repo_dir.is_dir():
            raise ValueError(f"local_server_repo_dir does not exist: {repo_dir}")
        return repo_dir

    def _local_server_venv_python(self, repo_dir: Path) -> Path | None:
        repo_venv_python = repo_dir / ".venv" / "bin" / "python"
        if repo_venv_python.is_file():
            return repo_venv_python
        return None

    def _resolve_local_server_path(self, raw_value: str, *, default: Path) -> Path:
        raw = str(raw_value or "").strip()
        if not raw:
            return default.resolve()
        path = Path(raw).expanduser()
        if path.is_absolute():
            return path
        return (self._local_server_repo_dir() / path).resolve()

    def _local_server_env(
        self, overrides: dict[str, str] | None = None
    ) -> dict[str, str]:
        env = os.environ.copy()
        env.update(overrides or self._local_server_env_overrides)
        return env

    def soft_time_remaining_seconds(self) -> float | None:
        if self.soft_end_time is None:
            return None
        now = (
            datetime.now(self.soft_end_time.tzinfo)
            if self.soft_end_time.tzinfo
            else datetime.now()
        )
        return max(0.0, (self.soft_end_time - now).total_seconds())

    def _local_server_for_game_index(
        self, game_index: int
    ) -> _LocalServerRuntime | None:
        if not self._local_servers:
            return None
        return self._local_servers[int(game_index) % len(self._local_servers)]

    def _make_analyzer(
        self,
        game: taaf.game.Game,
        index: int,
        local_server: _LocalServerRuntime | None = None,
    ) -> Any:
        if self.analyzer_factory is not None:
            return self.analyzer_factory(game, index)
        return ToolAgent(
            model=self.model,
            timeout=self.analyzer_timeout,
            save_request_logs=self.save_request_logs,
            api_key=(
                local_server.api_key
                if local_server is not None
                else self._local_server_api_key
            )
            or None,
            base_url=(
                local_server.base_url
                if local_server is not None
                else self._local_server_base_url
            )
            or None,
            provider="vllm" if local_server is not None else None,
        )

    def _play_one(
        self,
        game: taaf.game.Game,
        index: int,
        pass_index: int,
        local_server: _LocalServerRuntime | None = None,
    ) -> None:
        try:
            assert game.game_run is not None
            run = game.game_run
            run_stem = self._run_stem(run.game_id, pass_index)
            state_path = self._artifacts_dir() / f"{run_stem}_{RUNTIME_STATE_FILENAME}"
            viewer_data_path = self._artifacts_dir() / f"{run_stem}_viewer_data.json"
            transcript_path = self._transcripts_dir() / f"{run_stem}.txt"
            analysis_relpath = f"solver_analysis/{run_stem}.html"
            analyzer = self._make_analyzer(game, index, local_server)
            session = _HarnessGameSession(
                solver=self,
                game=game,
                analyzer=analyzer,
                game_index=index,
                pass_index=pass_index,
                state_path=state_path,
                transcript_path=transcript_path,
                analysis_html_relpath=analysis_relpath,
                stop_event=self._stop_event,
                viewer_data_path=viewer_data_path,
            )
            session.play()
        except Exception as exc:
            self._finish_after_error(game, exc)

    def _artifacts_dir(self) -> Path:
        root = self.job_dir or Path.cwd() / "taaf_harness_artifacts"
        path = root / "artifacts"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _transcripts_dir(self) -> Path:
        root = self.job_dir or Path.cwd() / "taaf_harness_artifacts"
        path = root / "transcripts"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _run_stem(self, game_id: str, index: int) -> str:
        return f"{artifact_stem(game_id)}_p{index}"

    def _finish_remaining(self, games: list[taaf.game.Game]) -> None:
        for game in games:
            run = game.game_run
            if run is not None and run.final_score is None:
                try:
                    if self._stop_event.is_set() and run.state == "playing":
                        run.state = "cancelled"
                    game.finish_game()
                except Exception:
                    pass

    def _finish_after_error(self, game: taaf.game.Game, exc: Exception) -> None:
        run = game.game_run
        if run is None or run.final_score is not None:
            return
        run.solver_note = f"error: {type(exc).__name__}: {exc}"
        if run.state == "playing":
            run.state = "crashed"
        with contextlib.suppress(Exception):
            game.finish_game()
        if run.final_score is None:
            with contextlib.suppress(Exception):
                run.final_score = run._compute_final_score()
