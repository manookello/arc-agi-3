"""Pure classical (no-LLM, no network) ARC-AGI-3 decision-maker.

Systematic novelty-seeking exploration over the action graph: track which
candidate actions have already been tried from each observed board state and
what state they led to. Prefer actions not yet tried from the current state;
once everything from a state has been tried, prefer whichever leads to the
least-visited resulting state; fall back to RESET to escape a dead cycle.

For the click action (ACTION6), candidates are restricted to the centers of
segmentation objects (the same connected-component view used for the Claude
agent) instead of searching the full 64x64 coordinate space -- interactive
elements are almost always at object locations, not arbitrary background
pixels.

Zero network dependency: this is the only decision-maker that can actually
run inside a real (internet-disabled) Kaggle competition rerun.
"""

import random
from dataclasses import dataclass
from typing import Optional

from .board_view import build_frame_view


def _board_hash(grid: list[list[int]]) -> int:
    return hash(tuple(tuple(row) for row in grid))


@dataclass(frozen=True)
class Candidate:
    action_name: str
    x: Optional[int] = None
    y: Optional[int] = None

    def key(self) -> tuple:
        return (self.action_name, self.x, self.y)


class ClassicalSolver:
    def __init__(self, seed: int = 0, max_click_candidates: int = 12):
        self.rng = random.Random(seed)
        self.max_click_candidates = max_click_candidates
        # cur_hash -> {candidate_key: next_hash}
        self.tried: dict[int, dict[tuple, int]] = {}
        self.visit_count: dict[int, int] = {}

    def _click_candidates(self, frame_view) -> list[Candidate]:
        if not frame_view.nodes:
            return []
        bg_id = max(frame_view.nodes, key=lambda n: n["pixels"])["id"]
        scored = []
        for n in frame_view.nodes:
            if n["id"] == bg_id or not n["boundary"]:
                continue
            rows = [p[0] for p in n["boundary"]]
            cols = [p[1] for p in n["boundary"]]
            cy = (min(rows) + max(rows)) // 2
            cx = (min(cols) + max(cols)) // 2
            scored.append((n["pixels"], Candidate("ACTION6", x=cx, y=cy)))
        # largest objects first when capping the candidate count -- more
        # likely to be meaningful interactive elements than tiny specks
        scored.sort(key=lambda t: t[0], reverse=True)
        return [c for _, c in scored[: self.max_click_candidates]]

    def choose(self, grid: list[list[int]], valid_action_names: list[str]) -> Candidate:
        frame_view = build_frame_view(grid)
        cur_hash = _board_hash(grid)
        self.visit_count[cur_hash] = self.visit_count.get(cur_hash, 0) + 1
        tried_here = self.tried.setdefault(cur_hash, {})

        candidates: list[Candidate] = []
        for name in valid_action_names:
            if name == "ACTION6":
                candidates.extend(self._click_candidates(frame_view))
            elif name != "RESET":
                candidates.append(Candidate(name))
        has_reset = "RESET" in valid_action_names

        untried = [c for c in candidates if c.key() not in tried_here]
        if untried:
            return self.rng.choice(untried)

        if candidates:
            def novelty(c: Candidate) -> int:
                nxt = tried_here.get(c.key())
                return self.visit_count.get(nxt, 0) if nxt is not None else 0

            best = min(candidates, key=novelty)
            if novelty(best) <= 1:
                return best
            if has_reset:
                return Candidate("RESET")
            return best

        if has_reset:
            return Candidate("RESET")
        return Candidate("ACTION5")

    def record(self, grid_before: list[list[int]], candidate: Candidate, grid_after: list[list[int]]) -> None:
        cur_hash = _board_hash(grid_before)
        next_hash = _board_hash(grid_after)
        self.tried.setdefault(cur_hash, {})[candidate.key()] = next_hash
