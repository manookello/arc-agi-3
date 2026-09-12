"""Pure classical (no-LLM, no network) ARC-AGI-3 decision-maker.

Systematic novelty-seeking exploration over the action graph: track which
candidate actions have already been tried from each observed board state and
what state they led to. Prefer actions not yet tried from the current state;
once everything from a state has been tried, walk the transition graph back to
the nearest state that still has an untried action; RESET only when no such
state is reachable at all.

For the click action (ACTION6), candidates are restricted to the centers of
connected components instead of searching the full 64x64 coordinate space --
interactive elements are almost always at object locations, not arbitrary
background pixels. Candidates are ordered by visual salience (rare colors
first) and interleaved across colors so the per-turn cap covers the whole
palette rather than a dozen blobs of one color.

Components come from a single O(H*W) flood fill here, NOT from
`board_view.build_frame_view` -> `segmentation.segment_layer`. That function
runs a full 64x64 flood fill per component for its containment pass, which
measures 0.53 s on a sparse board and 119 s on a busy one -- per decision. A
decision-maker whose whole point is that actions are cheap cannot pay that.
Contours, object hashes, adjacency and containment are all unused here.

Zero network dependency and stdlib only: this is the only decision-maker that
can actually run inside a real (internet-disabled) Kaggle competition rerun.
"""

import random
from collections import deque
from dataclasses import dataclass
from typing import Optional


def _board_hash(grid: list[list[int]]) -> int:
    return hash(tuple(tuple(row) for row in grid))


def _components(grid: list[list[int]]) -> list[tuple[int, int, int, int]]:
    """Every non-background component as (color, pixels, center_row, center_col).

    Background is the most common color -- cheap, and wrong only on a board with
    no clear ground, which then yields few components rather than bad ones.
    """
    if not grid or not grid[0]:
        return []
    counts: dict[int, int] = {}
    for row in grid:
        for value in row:
            counts[value] = counts.get(value, 0) + 1
    background = max(counts, key=lambda value: counts[value])
    height, width = len(grid), len(grid[0])
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, int, int]] = []
    for row_index in range(height):
        for col_index in range(width):
            color = grid[row_index][col_index]
            if color == background or (row_index, col_index) in seen:
                continue
            stack = [(row_index, col_index)]
            seen.add((row_index, col_index))
            min_row = max_row = row_index
            min_col = max_col = col_index
            pixels = 0
            while stack:
                cell_row, cell_col = stack.pop()
                pixels += 1
                if cell_row < min_row:
                    min_row = cell_row
                if cell_row > max_row:
                    max_row = cell_row
                if cell_col < min_col:
                    min_col = cell_col
                if cell_col > max_col:
                    max_col = cell_col
                for next_row, next_col in (
                    (cell_row + 1, cell_col),
                    (cell_row - 1, cell_col),
                    (cell_row, cell_col + 1),
                    (cell_row, cell_col - 1),
                ):
                    if not (0 <= next_row < height and 0 <= next_col < width):
                        continue
                    if (next_row, next_col) in seen:
                        continue
                    if grid[next_row][next_col] != color:
                        continue
                    seen.add((next_row, next_col))
                    stack.append((next_row, next_col))
            out.append((color, pixels, (min_row + max_row) // 2, (min_col + max_col) // 2))
    return out


@dataclass(frozen=True)
class Candidate:
    action_name: str
    x: Optional[int] = None
    y: Optional[int] = None

    def key(self) -> tuple:
        return (self.action_name, self.x, self.y)


class ClassicalSolver:
    def __init__(self, seed: int = 0, max_click_candidates: int = 24):
        self.rng = random.Random(seed)
        self.max_click_candidates = max_click_candidates
        # cur_hash -> {candidate_key: next_hash}
        self.tried: dict[int, dict[tuple, int]] = {}
        # cur_hash -> every candidate_key offered at that state (the union over
        # visits, since available_actions can change). A state absent from this
        # map has never been stood in, so it counts as pure frontier.
        self.offered: dict[int, set[tuple]] = {}
        self.visit_count: dict[int, int] = {}

    def _click_candidates(self, comps: list[tuple[int, int, int, int]]) -> list[Candidate]:
        if not comps:
            return []

        # Total area per color, so a color that covers little of the board
        # reads as more salient than one that covers most of it.
        color_area: dict[int, int] = {}
        for color, pixels, _, _ in comps:
            color_area[color] = color_area.get(color, 0) + pixels

        by_color: dict[int, list[tuple[int, Candidate]]] = {}
        for color, pixels, cy, cx in comps:
            by_color.setdefault(color, []).append(
                (pixels, Candidate("ACTION6", x=cx, y=cy))
            )

        # Rare colors first; largest object first within a color.
        order = sorted(by_color, key=lambda c: color_area[c])
        for c in order:
            by_color[c].sort(key=lambda t: t[0], reverse=True)

        # Round-robin across colors so the cap spends itself on palette
        # coverage instead of on one crowded color.
        out: list[Candidate] = []
        depth = 0
        while len(out) < self.max_click_candidates:
            progressed = False
            for c in order:
                if depth < len(by_color[c]):
                    out.append(by_color[c][depth][1])
                    progressed = True
                    if len(out) >= self.max_click_candidates:
                        break
            if not progressed:
                break
            depth += 1
        return out

    def _candidates(self, comps, valid_action_names: list[str]) -> list[Candidate]:
        candidates: list[Candidate] = []
        for name in valid_action_names:
            if name == "ACTION6":
                candidates.extend(self._click_candidates(comps))
            elif name != "RESET":
                candidates.append(Candidate(name))
        return candidates

    def _has_untried(self, state_hash: int) -> bool:
        offered = self.offered.get(state_hash)
        if offered is None:
            # Never stood here -- everything about it is untried.
            return True
        return len(self.tried.get(state_hash, {})) < len(offered)

    def _step_toward_frontier(self, cur_hash: int) -> Optional[Candidate]:
        """First action on the shortest known path to a state that still has an
        untried action. None when the reachable component is fully explored."""
        seen = {cur_hash}
        # (state, first action taken out of cur_hash)
        queue: deque[tuple[int, Optional[Candidate]]] = deque([(cur_hash, None)])
        while queue:
            state, first = queue.popleft()
            if first is not None and self._has_untried(state):
                return first
            for key, nxt in self.tried.get(state, {}).items():
                if nxt in seen:
                    continue
                seen.add(nxt)
                step = first if first is not None else Candidate(key[0], key[1], key[2])
                queue.append((nxt, step))
        return None

    def is_stagnating(self, grid: list[list[int]]) -> bool:
        """True once nothing here is untried and no frontier is reachable.
        The hybrid arm uses this to decide when a game is worth LLM turns."""
        cur_hash = _board_hash(grid)
        return not self._has_untried(cur_hash) and self._step_toward_frontier(cur_hash) is None

    def choose(self, grid: list[list[int]], valid_action_names: list[str]) -> Candidate:
        cur_hash = _board_hash(grid)
        self.visit_count[cur_hash] = self.visit_count.get(cur_hash, 0) + 1
        tried_here = self.tried.setdefault(cur_hash, {})

        candidates = self._candidates(_components(grid), valid_action_names)
        self.offered.setdefault(cur_hash, set()).update(c.key() for c in candidates)
        has_reset = "RESET" in valid_action_names

        # 1. Anything untried right here. The pick is RANDOM, not salience-ordered:
        # on a game where the board changes every action no state ever repeats, so
        # every state offers a full untried list and a deterministic order would
        # emit the same action forever. Salience earns its keep upstream, in which
        # clicks make the candidate cap at all.
        untried = [c for c in candidates if c.key() not in tried_here]
        if untried:
            return self.rng.choice(untried)

        # 2. Otherwise walk back to the nearest state that still has one.
        step = self._step_toward_frontier(cur_hash)
        if step is not None:
            return step

        # 3. Reachable component exhausted -- RESET is the only way out.
        if has_reset:
            return Candidate("RESET")

        if candidates:
            def novelty(c: Candidate) -> int:
                nxt = tried_here.get(c.key())
                return self.visit_count.get(nxt, 0) if nxt is not None else 0

            return min(candidates, key=novelty)

        return Candidate("ACTION5")

    def record(self, grid_before: list[list[int]], candidate: Candidate, grid_after: list[list[int]]) -> None:
        cur_hash = _board_hash(grid_before)
        next_hash = _board_hash(grid_after)
        self.tried.setdefault(cur_hash, {})[candidate.key()] = next_hash
