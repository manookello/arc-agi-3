"""Drives one ARC-AGI-3 game episode using the pure classical (no-LLM) solver.
No network dependency -- this is the loop that could actually run inside a
real, internet-disabled Kaggle submission.
"""

import time
from typing import Any, Optional

from arcengine import GameAction, GameState

from .classical_solver import Candidate, ClassicalSolver
from .game_loop import GameResult, TurnLog, _last_grid


def play_game_classical(
    arcade: Any,
    game_id: str,
    max_actions: int = 80,
    seed: int = 0,
    verbose: bool = True,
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

    solver = ClassicalSolver(seed=seed)
    best_levels_completed = 0
    best_win_levels = 0

    # GAME_OVER is not final -- RESET and keep trying within the action budget,
    # same as the official starter kit's is_done() (which only stops on WIN).
    while frame.state != GameState.WIN and result.actions_taken < max_actions:
        grid = _last_grid(frame)
        valid_ids = frame.available_actions or [GameAction.RESET.value]
        valid_names = [GameAction.from_id(i).name for i in valid_ids]

        candidate: Optional[Candidate] = None
        if frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            candidate = Candidate("RESET")
        else:
            candidate = solver.choose(grid, valid_names)

        action_enum = GameAction.from_name(candidate.action_name)
        data: dict[str, Any] = {}
        if action_enum is GameAction.ACTION6:
            data = {"x": candidate.x if candidate.x is not None else 0, "y": candidate.y if candidate.y is not None else 0}
        action_enum.set_data(data)

        next_frame = env.step(action_enum, data=data)
        if next_frame is None:
            result.error = f"step() returned None after action {candidate.action_name}"
            break

        if frame.state not in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            next_grid = _last_grid(next_frame)
            solver.record(grid, candidate, next_grid)

        best_levels_completed = max(best_levels_completed, next_frame.levels_completed)
        best_win_levels = max(best_win_levels, next_frame.win_levels)

        reason = f"classical: x={candidate.x},y={candidate.y}" if action_enum is GameAction.ACTION6 else "classical"
        result.turns.append(
            TurnLog(
                action=candidate.action_name,
                reason=reason,
                state_after=next_frame.state.name,
                levels_completed_after=next_frame.levels_completed,
                cost_usd=0.0,
                duration_ms=0,
            )
        )
        result.actions_taken += 1

        if verbose:
            print(f"[{game_id}] #{result.actions_taken} {candidate.action_name} -> {next_frame.state.name} lvl={next_frame.levels_completed}")

        frame = next_frame

    result.final_state = frame.state.name
    result.win = frame.state == GameState.WIN
    result.levels_completed = best_levels_completed
    result.win_levels = best_win_levels
    result.elapsed_s = time.time() - start
    return result
