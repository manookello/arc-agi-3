"""Induce a goal from recorded evidence, so the agent does not have to state one.

Two local runs settled where the bottleneck is. Haiku wrote transition models
that were 97.4% accurate over 82.6% coverage -- comfortably past the Tier 3
prediction bar -- and defined **no `outcome()` and no `heuristic()` at all** both
times. Prediction was never the problem; the goal was.

That is not a model failing so much as an unfair question. Under direct
interaction the agent is never told what winning looks like, so it can only learn
a goal exists by watching `levels_completed` increment -- and reaching a level
completion is precisely what it needed the cheap actions for. Goal, completion,
cheap actions: each waits on the next.

The harness can break the cycle because it already holds the ground truth. Every
transition in `evidence/` carries `level_completed`, and every frame carries the
board. So:

* **Before any level has been completed**, the induced goal is *novelty*: prefer
  states this game has not been in. That is a real gradient from the very first
  action, it is what finding the first completion actually requires, and it is
  the same signal `agent/classical_solver.py` already searches on.
* **Once a completion has been observed**, the board immediately before it becomes
  a concrete target, and the heuristic switches to similarity to that board.

The model keeps whatever `outcome`/`heuristic` it wrote; these only fill in when
it wrote none, or when what it wrote does not discriminate between states.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger("avo.goals")

# HUD timers and progress bars live in the border band and tick on every action.
# Hashing through them makes every state look novel and the signal useless.
BORDER = 3


def stable_key(grid: Sequence[Sequence[int]], border: int = BORDER) -> str:
    """A cross-process-stable interior hash.

    Deliberately md5 rather than `hash()`: the planner runs in a subprocess, and
    a key that disagrees between processes would silently mark every state novel.
    `tools/dead_action_rate.py` uses md5 for the same reason.
    """
    if not grid:
        return ""
    h, w = len(grid), len(grid[0])
    if h > 2 * border and w > 2 * border:
        rows = [row[border : w - border] for row in grid[border : h - border]]
    else:
        rows = grid
    payload = ";".join(",".join(str(int(v)) for v in row) for row in rows)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


@dataclass
class InducedGoal:
    """What the harness knows about what 'better' means, from evidence alone."""

    visits: dict = field(default_factory=dict)      # interior key -> times seen
    targets: list = field(default_factory=list)     # boards seen just before a level completed
    completions: int = 0
    frames: int = 0

    @property
    def kind(self) -> str:
        return "target" if self.targets else ("novelty" if self.frames else "none")

    def describe(self) -> str:
        if self.targets:
            return (f"target: {len(self.targets)} board(s) seen immediately before a level "
                    f"completed, out of {self.frames} frames")
        if self.frames:
            return (f"novelty: {len(self.visits)} distinct interior states seen across "
                    f"{self.frames} frames, no level completed yet")
        return "none: no evidence yet"

    def payload(self) -> dict:
        """The form the planner subprocess consumes."""
        return {
            "kind": self.kind,
            "visits": self.visits,
            "targets": self.targets,
            "border": BORDER,
        }


def induce(evidence_dir: Path) -> InducedGoal:
    """Read `evidence/` and work out what counts as progress."""
    root = Path(evidence_dir)
    frames = _read_jsonl(root / "frames.jsonl")
    transitions = _read_jsonl(root / "transitions.jsonl")

    goal = InducedGoal(frames=len(frames))
    for f in frames:
        grid = f.get("grid")
        if grid:
            key = stable_key(grid)
            goal.visits[key] = goal.visits.get(key, 0) + 1

    # A level completion tells us the board *before* the winning action was one
    # move from success. That board is a concrete thing to steer toward; the
    # board after it belongs to the next level and is not.
    for t in transitions:
        if not t.get("level_completed"):
            continue
        goal.completions += 1
        before = t.get("before")
        if isinstance(before, int) and 0 <= before < len(frames):
            grid = frames[before].get("grid")
            if grid and grid not in goal.targets:
                goal.targets.append(grid)

    return goal


def action_candidates(
    grid: Sequence[Sequence[int]],
    valid_actions: Sequence[str],
    max_clicks: int = 12,
) -> list:
    """Which actions are worth searching, computed by the harness.

    The same principle as the induced goal: do not ask the model for what the
    harness can work out. Left to itself, haiku's `actions()` returned almost
    nothing on a click-only game and the search expanded **one node** -- while
    the raw space is 4096 `ACTION6` coordinates, far too many to branch over.

    The pruning is `ClassicalSolver._click_candidates`
    (`agent/classical_solver.py:48`), already proven in this repo: drop the
    background component, take each remaining object's bounding-box centre, and
    keep the largest few, on the grounds that big objects are likelier to be
    interactive than specks. 4096 coordinates become at most `max_clicks`.

    Returns `(name, x, y)` triples, with `x`/`y` None for simple actions --
    the shape the planner's search consumes.
    """
    out: list = []
    for name in valid_actions:
        if name in ("RESET", "ACTION6"):
            continue                     # RESET is never a search move
        out.append((name, None, None))

    if "ACTION6" not in valid_actions:
        return out

    try:
        from ..board_view import build_frame_view

        view = build_frame_view([list(row) for row in grid])
    except Exception:
        logger.exception("segmentation failed; falling back to simple actions only")
        return out

    if not view.nodes:
        return out

    background = max(view.nodes, key=lambda n: n["pixels"])["id"]
    scored = []
    for node in view.nodes:
        if node["id"] == background or not node["boundary"]:
            continue
        rows = [p[0] for p in node["boundary"]]
        cols = [p[1] for p in node["boundary"]]
        scored.append((node["pixels"],
                       (min(cols) + max(cols)) // 2,
                       (min(rows) + max(rows)) // 2))
    scored.sort(key=lambda t: t[0], reverse=True)
    out.extend(("ACTION6", x, y) for _, x, y in scored[:max_clicks])
    return out


def _read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out
