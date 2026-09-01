"""The external interface actions go through.

`EnvAdapter` is the only thing the loop knows about the world. `ArcEnvAdapter`
is the ARC-AGI-3 implementation; it is the sole place in `agent/avo/` that
imports `arcengine`, so pointing the same loop at another domain means writing
one more adapter and nothing else.
"""

import logging
from typing import Any, Optional, Protocol

from arcengine import GameAction, GameState

from .observation import Observation

logger = logging.getLogger("avo.env")

# States where the engine will not accept anything except RESET.
_DEAD_STATES = (GameState.NOT_PLAYED, GameState.GAME_OVER)


class EnvAdapter(Protocol):
    """Everything the loop is allowed to do to the world."""

    def observe(self) -> Observation: ...

    def act(self, action: str, **kwargs: Any) -> Observation: ...

    def valid_actions(self) -> list[str]: ...

    @property
    def action_count(self) -> int: ...


class ActionRejected(Exception):
    """The requested action was not something the environment would accept."""


class ArcEnvAdapter:
    """Wraps one `arc_agi` environment for one game.

    Every call to `act` spends one scored environment action, RESET included --
    the RHAE numbers only mean anything if that stays true, so there is
    deliberately no dry-run, no clone, and no way to peek at a successor state.
    """

    def __init__(self, arcade: Any, game_id: str, seed: int = 0) -> None:
        self._env = arcade.make(game_id, seed=seed)
        if self._env is None:
            raise ActionRejected(f"arcade.make({game_id!r}) returned None")

        self.game_id = game_id
        self._action_count = 0
        self._actions_per_level: dict[int, int] = {}
        self._best_levels_completed = 0
        self._best_win_levels = 0
        self._prev_grid: Optional[list[list[int]]] = None

        frame = self._env.reset()
        if frame is None:
            raise ActionRejected(f"reset() returned None for {game_id!r}")
        self._frame = frame
        self._sync_progress()

    # -- reading -------------------------------------------------------------

    @property
    def action_count(self) -> int:
        return self._action_count

    @property
    def actions_per_level(self) -> list[int]:
        """Actions spent while sitting on each level index, for the RHAE
        calculation. Index i is level i+1 in the scorecard's 1-indexed weighting."""
        if not self._actions_per_level:
            return []
        return [self._actions_per_level.get(i, 0) for i in range(max(self._actions_per_level) + 1)]

    @property
    def levels_completed(self) -> int:
        return self._best_levels_completed

    @property
    def win_levels(self) -> int:
        return self._best_win_levels

    @property
    def state(self) -> str:
        return self._frame.state.name

    @property
    def won(self) -> bool:
        return self._frame.state == GameState.WIN

    @property
    def needs_reset(self) -> bool:
        return self._frame.state in _DEAD_STATES

    def valid_actions(self) -> list[str]:
        names = []
        for i in list(self._frame.available_actions or []):
            try:
                names.append(GameAction.from_id(i).name)
            except ValueError:
                logger.warning("engine offered unknown action id %r; ignoring", i)
        # RESET is never in available_actions but is always legal, and the agent
        # is allowed to spend an action on it. Tycho exposes it the same way.
        if GameAction.RESET.name not in names:
            names.append(GameAction.RESET.name)
        return names

    def observe(self) -> Observation:
        return self._build_observation(board_changed=False, level_completed=False)

    # -- acting --------------------------------------------------------------

    def act(self, action: str, **kwargs: Any) -> Observation:
        """Execute one action. Raises `ActionRejected` rather than silently
        substituting something else -- a substituted action would corrupt both
        the evidence log and the action count."""
        name = str(action).strip().upper()
        try:
            enum = GameAction.from_name(name)
        except ValueError:
            raise ActionRejected(f"unknown action {action!r}; valid: {self.valid_actions()}")
        if name not in self.valid_actions():
            raise ActionRejected(f"{name} is not available now; valid: {self.valid_actions()}")

        data: dict[str, Any] = {}
        if enum is GameAction.ACTION6:
            try:
                x = int(kwargs["x"])
                y = int(kwargs["y"])
            except (KeyError, TypeError, ValueError):
                raise ActionRejected("ACTION6 needs integer x (column) and y (row)")
            if not (0 <= x <= 63 and 0 <= y <= 63):
                raise ActionRejected(f"ACTION6 coordinates out of range: x={x}, y={y}")
            data = {"x": x, "y": y}

        level_before = self._frame.levels_completed
        grid_before = self._last_grid()

        next_frame = self._env.step(enum, data=data, reasoning=kwargs.get("reasoning"))
        if next_frame is None:
            raise ActionRejected(f"step() returned None after {name}")

        self._action_count += 1
        self._actions_per_level[level_before] = self._actions_per_level.get(level_before, 0) + 1
        self._prev_grid = grid_before
        self._frame = next_frame
        self._sync_progress()

        grid_after = self._last_grid()
        return self._build_observation(
            board_changed=grid_after != grid_before,
            level_completed=next_frame.levels_completed > level_before,
        )

    # -- internals -----------------------------------------------------------

    def _sync_progress(self) -> None:
        self._best_levels_completed = max(self._best_levels_completed, self._frame.levels_completed)
        self._best_win_levels = max(self._best_win_levels, self._frame.win_levels)

    @staticmethod
    def _as_grid(layer: Any) -> list[list[int]]:
        return layer.tolist() if hasattr(layer, "tolist") else [list(row) for row in layer]

    def _last_grid(self) -> list[list[int]]:
        """The final layer of the frame.

        One action can return several layers (animation keyframes); the last one
        is the settled state. The engine hands back an empty list when the game
        is already over and the action was not RESET, hence the guard.
        """
        layers = getattr(self._frame, "frame", None) or []
        if not layers:
            return self._prev_grid or []
        return self._as_grid(layers[-1])

    def animation_grids(self) -> list[list[list[int]]]:
        """Every layer of the current frame *before* the settled one.

        These are the intermediate animation keyframes, and until now they were
        dropped on the floor by `_last_grid`. A mechanic is often only legible
        mid-animation -- what a block passed through, how far something travelled
        before it stopped, which of two objects moved first -- and none of that is
        recoverable from the settled board.

        VISTA keeps every returned frame in its visual memory for exactly this
        reason. They are recorded as evidence but never become the observation:
        the settled state is still the only thing the agent acts on.
        """
        layers = getattr(self._frame, "frame", None) or []
        return [self._as_grid(layer) for layer in layers[:-1]] if len(layers) > 1 else []

    def _build_observation(self, board_changed: bool, level_completed: bool) -> Observation:
        return Observation(
            grid=self._last_grid(),
            state=self._frame.state.name,
            levels_completed=self._frame.levels_completed,
            win_levels=self._frame.win_levels,
            valid_actions=self.valid_actions(),
            action_count=self._action_count,
            full_reset=bool(getattr(self._frame, "full_reset", False)),
            board_changed=board_changed,
            level_completed=level_completed,
        )

    @property
    def previous_grid(self) -> Optional[list[list[int]]]:
        return self._prev_grid
