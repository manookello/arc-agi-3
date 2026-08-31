"""Drives one ARC-AGI-3 game episode end to end: arc_agi environment <-> our
board view/prompt building <-> headless Claude backend <-> action execution.

Works against any arc_agi.Arcade regardless of operation mode (OFFLINE for
local testing against bundled environment files, ONLINE/COMPETITION for the
real gateway) -- the loop itself doesn't know or care which.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from arcengine import GameAction, GameState

from .board_view import FrameView, build_frame_view, diff_text
from .claude_backend import ClaudeTurnResult, ask_claude
from .prompts import SYSTEM_PROMPT, build_turn_prompt

logger = logging.getLogger("game_loop")


@dataclass
class TurnLog:
    action: str
    reason: str
    state_after: str
    levels_completed_after: int
    cost_usd: float
    duration_ms: int
    error: Optional[str] = None


@dataclass
class GameResult:
    game_id: str
    final_state: str = "NOT_PLAYED"
    win: bool = False
    levels_completed: int = 0
    win_levels: int = 0
    actions_taken: int = 0
    total_cost_usd: float = 0.0
    elapsed_s: float = 0.0
    turns: list[TurnLog] = field(default_factory=list)
    error: Optional[str] = None


def _last_grid(frame: Any) -> list[list[int]]:
    layer = frame.frame[-1]
    return layer.tolist() if hasattr(layer, "tolist") else layer


def play_game(
    arcade: Any,
    game_id: str,
    model: str = "haiku",
    max_actions: int = 80,
    history_window: int = 8,
    seed: int = 0,
    verbose: bool = True,
    debug_dir: Optional[Path] = None,
) -> GameResult:
    result = GameResult(game_id=game_id)
    start = time.time()

    env = arcade.make(game_id, seed=seed)
    if env is None:
        result.error = "arcade.make returned None"
        return result

    frame = env.reset()
    if frame is None:
        result.error = "reset() returned None"
        return result

    prev_view: Optional[FrameView] = None
    history: list[str] = []
    best_levels_completed = 0
    best_win_levels = 0

    # A run that loses the backend keeps playing. On 2026-08-30 the Claude usage limit was
    # reached mid-run and the loop spent 77 more actions on sk48 and all 95 on tr87 emitting
    # `valid_names[0]`, at zero cost and zero information -- about 40 minutes of wall clock and
    # a log that reads like a finished game. Consecutive fallbacks mean the backend is gone, not
    # that the model has opinions; stop and say so.
    consecutive_fallbacks = 0
    MAX_CONSECUTIVE_FALLBACKS = 5

    # GAME_OVER is not final -- RESET and keep trying within the action budget,
    # same as the official starter kit's is_done() (which only stops on WIN).
    while frame.state != GameState.WIN and result.actions_taken < max_actions:
        grid = _last_grid(frame)
        cur_view = build_frame_view(grid)
        diff_summary = diff_text(prev_view, cur_view)
        valid_ids = frame.available_actions or [GameAction.RESET.value]
        valid_names = [GameAction.from_id(i).name for i in valid_ids]

        if frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            # Deterministic reset, no need to spend a model call on it.
            chosen_name, x, y, reason = "RESET", None, None, "reset (auto)"
            cost_usd, duration_ms, call_error = 0.0, 0, None
            cur_view = None  # discard the dead board so history/diff restart cleanly
        else:
            prompt = build_turn_prompt(
                game_id=game_id,
                level=getattr(frame, "levels_completed", 0),
                levels_completed=frame.levels_completed,
                step=result.actions_taken,
                action_counter=result.actions_taken,
                max_actions=max_actions,
                state=frame.state.name,
                valid_action_names=valid_names,
                frame_view=cur_view,
                diff_summary=diff_summary,
                recent_history=history[-history_window:],
            )
            if debug_dir is not None:
                debug_dir.mkdir(parents=True, exist_ok=True)
                (debug_dir / f"{game_id}_turn{result.actions_taken:03d}_prompt.txt").write_text(prompt)
            turn: ClaudeTurnResult = ask_claude(prompt, model=model, system_prompt=SYSTEM_PROMPT)
            chosen_name = turn.action if turn.action in valid_names else valid_names[0]
            x, y, reason = turn.x, turn.y, turn.reason
            cost_usd, duration_ms, call_error = turn.cost_usd, turn.duration_ms, turn.error
            if call_error:
                consecutive_fallbacks += 1
                if consecutive_fallbacks >= MAX_CONSECUTIVE_FALLBACKS:
                    result.error = (
                        f"backend unavailable: {consecutive_fallbacks} consecutive failed calls "
                        f"(last: {str(call_error)[:120]}). Stopped after "
                        f"{result.actions_taken} actions rather than spend the budget on "
                        "fallback actions."
                    )
                    logger.error("[%s] %s", game_id, result.error)
                    break
            else:
                consecutive_fallbacks = 0

        action_enum = GameAction.from_name(chosen_name)
        data: dict[str, Any] = {}
        if action_enum is GameAction.ACTION6:
            data = {"x": x if x is not None else 0, "y": y if y is not None else 0}
        action_enum.set_data(data)

        next_frame = env.step(action_enum, data=data, reasoning={"reason": reason})
        if next_frame is None:
            result.error = f"step() returned None after action {chosen_name}"
            break

        history_line = (
            f"{chosen_name}({data}) -> state={next_frame.state.name}, "
            f"levels_completed={next_frame.levels_completed} | {diff_summary}"
        )
        history.append(history_line)
        result.turns.append(
            TurnLog(
                action=chosen_name,
                reason=reason,
                state_after=next_frame.state.name,
                levels_completed_after=next_frame.levels_completed,
                cost_usd=cost_usd,
                duration_ms=duration_ms,
                error=call_error,
            )
        )
        result.total_cost_usd += cost_usd
        result.actions_taken += 1
        best_levels_completed = max(best_levels_completed, next_frame.levels_completed)
        best_win_levels = max(best_win_levels, next_frame.win_levels)

        if verbose:
            # Mark the turns the model did not actually choose. On a failed call the
            # line above falls back to `valid_names[0]`, which reads in the log exactly
            # like a decision; an opus run of sk48 had 2 of its first 18 actions
            # substituted this way and nothing said so.
            substituted = " FALLBACK(no model action: " + str(call_error)[:60] + ")" if call_error else ""
            logger.info(
                f"[{game_id}] #{result.actions_taken} {chosen_name} -> "
                f"{next_frame.state.name} lvl={next_frame.levels_completed} "
                f"(${cost_usd:.4f}, {duration_ms}ms){substituted}"
            )

        prev_view = cur_view
        frame = next_frame

    result.final_state = frame.state.name
    result.win = frame.state == GameState.WIN
    result.levels_completed = best_levels_completed
    result.win_levels = best_win_levels
    result.elapsed_s = time.time() - start
    return result
