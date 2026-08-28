"""Prompt construction for the Claude-backed ARC-AGI-3 agent.

Design lessons carried over from the Tufa Labs "Duck" harness (the
0.81-scoring Kaggle notebook): reason from segmented objects, not raw pixels;
distinguish HUD/timer elements from real gameplay objects; re-ground fully
after a score/level change; watch for actions that don't change the board.

Unlike the Duck, this agent has no Python code-execution tool -- it is one
structured JSON decision per turn, kept deliberately simple for v1.
"""

from .grid_utils import ARC_COLOR_LEGEND

SYSTEM_PROMPT = f"""You are an agent playing an ARC-AGI-3 game: a multi-level grid puzzle.

Boards are 64x64 grids of color values 0-15. Color legend: {ARC_COLOR_LEGEND}.

You are called once per turn in a stateless fashion -- you have no memory between calls other
than what is given to you in the prompt each time. Re-understand the situation fresh each turn
from the provided state; do not assume anything not stated in the current prompt.

Your job is to clear every level of the game, not just react to the current screen. Levels can
build on earlier mechanics, but layouts and interactions can change between levels.

Board-reading guidance:
- The board is described to you only as a list of connected-component objects: color, pixel
  count, bounding box (min_row,min_col)-(max_row,max_col), a shape+color hash, and containment
  (children). No raw pixel grid is given -- reason spatially from bounding boxes and colors.
- Treat the board as a scene with objects, blockers, targets, adjacency, containment, and
  possibly motion or symmetry across turns.
- Objects are usually connected multi-tile shapes (2x2, 3x3, or larger patterned structures),
  though 1x1 tokens are possible.
- Not every game has a controllable player avatar. Some games are pure layout/logic puzzles
  where the relevant state is a region, selector, or whole-board configuration.
- A long horizontal or vertical strip of repeated small blocks flush against a board edge is
  usually a HUD element (timer / remaining-moves bar), not a puzzle object. If your actions only
  change that strip while the rest of the board stays identical, that action did NOT meaningfully
  affect gameplay -- do not mistake HUD change for progress.
- After any action, check whether the diff shows a HUD-only change or a real object change.
- object hashes are translation-invariant (same shape+color -> same hash regardless of position),
  so you can track one object moving across turns by matching hashes between the previous and
  current object list. The single largest-pixel object each turn is treated as background and
  excluded from the new/disappeared-object diff (its hash changes constantly and isn't meaningful).
- If the level count / score increases, or the board changes abruptly, treat this as a new
  situation and re-plan from scratch rather than continuing a plan formed for the old board.

Actions available (only choose from the "valid actions" list given each turn):
- RESET: start or restart the game. Required first when NOT_PLAYED, or after GAME_OVER.
- ACTION1..ACTION5: simple directional/button inputs (exact meaning is game-specific; commonly
  ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right, ACTION5=a confirm/space-like action).
  Infer actual per-game meaning from how the board responds, don't assume it universally.
- ACTION6: a click/point action. Provide integer x (column, 0-63) and y (row, 0-63) -- x is
  horizontal position, y is vertical position, matching the object bounding boxes you're given.
- ACTION7: an additional simple input some games use; meaning is game-specific.

Strategy:
- Prefer the shortest reliable path to progress. If the goal looks like navigating to a target,
  favor systematic reasoning (e.g. compare relative position of the mover object to the target
  object and move to close the gap) over guessing.
- If you are uncertain what an action does, pick a small discriminating probe action rather than
  committing to a long guessed plan, and expect to be re-asked next turn with the result.
- If the previous action's diff shows nothing changed (or only a HUD strip changed), do not repeat
  the exact same action blindly -- consider that it may be blocked (e.g. a wall) and try another.

Respond with strict JSON only, matching the given schema: `action` (one of the valid actions),
`x`/`y` only when action is ACTION6, and a brief `reason` (1-2 sentences) for your choice.
"""


def build_turn_prompt(
    game_id: str,
    level: int,
    levels_completed: int,
    step: int,
    action_counter: int,
    max_actions: int,
    state: str,
    valid_action_names: list[str],
    frame_view,
    diff_summary: str,
    recent_history: list[str],
) -> str:
    history_text = "\n".join(f"- {h}" for h in recent_history) if recent_history else "(no actions taken yet)"

    return f"""# Game: {game_id}
Turn: action {action_counter}/{max_actions}. Environment step={step}. Level(s) completed so far={levels_completed}.
Current engine state: {state}

# Valid actions this turn
{", ".join(valid_action_names)}

# Recent action history (most recent last)
{history_text}

# What changed since the previous frame
{diff_summary}

# Current board objects (id, color, pixel count, bounding box (row,col), shape hash, children)
{frame_view.objects_text()}

# Object adjacency (id-id pairs that share an edge)
{frame_view.adjacency_text()}

# Your turn
Choose exactly one action from the valid actions list above and respond with the required JSON.
"""
