"""Generate actions by searching the agent's world model instead of asking it.

This is the mechanism the whole design rests on. A run delivers a fixed token
budget (~450 tok/s on a saturated GPU), so `actions = budget / tokens-per-action`
and the only way past ~1,252 tokens per action is to stop paying inference for
most actions. Once `world_model.py` predicts accurately enough to earn Tier 3
(`verifier.Report.trust`), the harness searches it directly: a twenty-action plan
costs one search and zero tokens.

Best-first, not breadth-first, because the agent supplies a `heuristic`. Where it
does not, the heuristic is constant and this degenerates to breadth-first, which
still returns shortest paths -- and shortest paths are exactly what the scoring
formula rewards, since a level's score is `min(115, (baseline/actions)^2 * 100)`.

The searched code was written by a language model, so it runs in a subprocess
with a node cap and a wall-clock cap and is assumed to hang, throw, and return
nonsense.
"""

import json
import logging
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from .observation import mask_hud

logger = logging.getLogger("avo.planner")

DEFAULT_MAX_NODES = 20000
DEFAULT_TIMEOUT_S = 25
DEFAULT_MAX_DEPTH = 40

_SEARCH = r'''
import heapq, json, sys, importlib.util
from pathlib import Path

payload = json.loads(sys.stdin.read())
root = Path(payload["root"])
sys.path.insert(0, str(root))

def out(obj):
    print(json.dumps(obj))
    sys.exit(0)

try:
    spec = importlib.util.spec_from_file_location("world_model", root / "world_model.py")
    wm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wm)
except Exception as exc:
    out({"error": f"{type(exc).__name__}: {exc}"})

init_state = getattr(wm, "init_state", lambda g: g)
transition = getattr(wm, "transition", None)
render     = getattr(wm, "render", lambda s: s)
outcome    = getattr(wm, "outcome", None)
actions_fn = getattr(wm, "actions", None)
heuristic  = getattr(wm, "heuristic", None)

if transition is None:
    out({"error": "world_model.py defines no transition()"})

# The harness's own goal, induced from evidence. It fills in when the model
# supplied no outcome/heuristic, or supplied ones that rate every state alike --
# which is what both local runs produced. See agent/avo/goals.py.
induced = payload.get("induced") or {}
ind_kind = induced.get("kind", "none")
ind_visits = induced.get("visits") or {}
ind_targets = induced.get("targets") or []
ind_border = int(induced.get("border", 3))

import hashlib

def _ikey(g):
    if not g:
        return ""
    h, w = len(g), len(g[0])
    if h > 2 * ind_border and w > 2 * ind_border:
        rows = [row[ind_border:w - ind_border] for row in g[ind_border:h - ind_border]]
    else:
        rows = g
    s = ";".join(",".join(str(int(v)) for v in row) for row in rows)
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def _mismatch(a, b):
    if a is None or b is None or len(a) != len(b):
        return 10 ** 6
    n = 0
    for ra, rb in zip(a, b):
        for x, y in zip(ra, rb):
            if x != y:
                n += 1
    return n

def induced_outcome(state):
    if not ind_targets:
        return "progress"
    g = render(state)
    for t in ind_targets:
        if _mismatch(g, t) == 0:
            return "win"
    return "progress"

def induced_heuristic(state):
    g = render(state)
    if ind_targets:
        return float(min(_mismatch(g, t) for t in ind_targets))
    # Novelty: states this game has not been in are better. This is the gradient
    # that makes the *first* level completion findable without one already
    # having happened.
    return float(ind_visits.get(_ikey(g), 0))

if outcome is None and ind_kind == "none":
    out({"error": "world_model.py defines no outcome() and no evidence to induce one from"})

grid       = payload["grid"]
fallback   = payload["valid_actions"]
max_nodes  = payload["max_nodes"]
max_depth  = payload["max_depth"]

def key_of(state):
    try:
        g = render(state)
        if g is None:
            return None
        return hash(tuple(tuple(int(v) for v in row) for row in g))
    except Exception:
        return None

harness_moves = [
    (str(a[0]).upper(), a[1], a[2]) for a in (payload.get("candidates") or [])
]

def candidates(state):
    """The model's suggestions plus the harness's, never only the model's.

    Taking the model's list alone starved the search to a single node on a
    click-only game. Union rather than either/or: the model may know something
    about which moves matter, and the harness guarantees the search can branch
    at all.
    """
    moves = []
    if actions_fn is not None:
        try:
            got = actions_fn(state)
            for a in (got or []):
                if isinstance(a, (list, tuple)) and len(a) >= 3:
                    moves.append((str(a[0]).upper(), int(a[1]), int(a[2])))
                else:
                    moves.append((str(a).upper(), None, None))
        except Exception:
            pass
    moves.extend(harness_moves)
    if not moves:
        moves = [(a, None, None) for a in fallback if a != "RESET"]

    seen_moves = set()
    unique = []
    for m in moves:
        if m in seen_moves or m[0] == "RESET":
            continue
        seen_moves.add(m)
        unique.append(m)
    return unique[:64]

def _model_scores_vary():
    """Does the model's own heuristic actually distinguish states?"""
    if heuristic is None:
        return False
    seen = set()
    try:
        s = init_state([list(r) for r in grid])
        seen.add(round(float(heuristic(s)), 6))
        for name, x, y in candidates(s):
            nxt = transition(s, name, x=x, y=y)
            if nxt is not None:
                seen.add(round(float(heuristic(nxt)), 6))
            if len(seen) > 1:
                return True
    except Exception:
        return False
    return len(seen) > 1

use_model_heuristic = _model_scores_vary()
use_model_outcome = outcome is not None

def score(state):
    if use_model_heuristic:
        try:
            v = float(heuristic(state))
            return v if v == v else 0.0      # NaN guard
        except Exception:
            return 0.0
    try:
        return float(induced_heuristic(state))
    except Exception:
        return 0.0

def verdict_of(state):
    if use_model_outcome:
        try:
            v = outcome(state)
            if v is not None:
                return v
        except Exception:
            pass
    try:
        return induced_outcome(state)
    except Exception:
        return "progress"

try:
    start = init_state([list(r) for r in grid])
except Exception as exc:
    out({"error": f"init_state failed: {type(exc).__name__}: {exc}"})

start_key = key_of(start)
start_h = score(start)
seen = {start_key} if start_key is not None else set()
# (priority, depth, counter, state, path)
frontier = [(score(start), 0, 0, start, [])]
counter = 0
expanded = 0
errors = 0
best = None          # (heuristic, path) for the most promising non-winning state
win = None

while frontier and expanded < max_nodes:
    _, depth, _, state, path = heapq.heappop(frontier)
    if depth >= max_depth:
        continue
    for name, x, y in candidates(state):
        expanded += 1
        if expanded > max_nodes:
            break
        try:
            nxt = transition(state, name, x=x, y=y)
        except Exception:
            errors += 1
            continue
        if nxt is None:
            continue
        verdict = verdict_of(nxt)
        if verdict == "lose":
            continue
        k = key_of(nxt)
        if k is not None:
            if k in seen:
                continue
            seen.add(k)
        step = path + [{"action": name, "x": x, "y": y}]
        if verdict == "win":
            win = step
            frontier = []
            break
        h = score(nxt)
        if verdict == "progress" and (best is None or h < best[0]):
            best = (h, step)
        elif best is None or h < best[0]:
            best = (h, step)
        counter += 1
        heapq.heappush(frontier, (h, depth + 1, counter, nxt, step))

if win:
    plan, goal = win, "win"
elif best is not None and best[0] < start_h - 1e-9:
    # No win reachable, but the model's own heuristic says this state is
    # strictly closer to one. That is a real gradient to follow.
    plan, goal = best[1], "progress"
else:
    # Everything looks equally good, which means the model is not actually
    # discriminating between states -- no `outcome`, a constant `heuristic`, or
    # both. Following it here produced 39 free actions of RESET/ACTION6(0,0)
    # alternation that the model rated as progress. Refuse instead: a plan with
    # no gradient is a guess, and Tier 3 spends real actions on it.
    plan, goal = [], "no gradient"

# Replay the chosen plan to record what each step is predicted to look like, so
# the harness can stop the moment reality disagrees.
predicted = []
state = start
for step in plan:
    try:
        state = transition(state, step["action"], x=step["x"], y=step["y"])
        g = render(state) if state is not None else None
        predicted.append([[int(v) for v in row] for row in g] if g is not None else None)
    except Exception:
        predicted.append(None)

out({"plan": plan, "predicted": predicted, "goal": goal,
     "expanded": expanded, "errors": errors,
     "goal_source": ("model" if (use_model_heuristic or use_model_outcome)
                     else f"induced/{ind_kind}")})
'''


@dataclass
class Plan:
    """A sequence of actions found by searching, and what it expects to see."""

    actions: list = field(default_factory=list)
    predicted: list = field(default_factory=list)
    goal: str = "none"
    expanded: int = 0
    errors: int = 0
    error: Optional[str] = None
    goal_source: str = "model"

    def __bool__(self) -> bool:
        return bool(self.actions)

    def __len__(self) -> int:
        return len(self.actions)

    def describe(self) -> str:
        if self.error:
            return f"search failed: {self.error}"
        if not self.actions:
            return f"search found nothing ({self.expanded} nodes expanded)"
        names = ", ".join(
            f"{s['action']}({s['x']},{s['y']})" if s["x"] is not None else s["action"]
            for s in self.actions[:8]
        )
        tail = "" if len(self.actions) <= 8 else f" ... +{len(self.actions) - 8} more"
        return (f"{len(self.actions)}-action plan toward {self.goal} "
                f"({self.expanded} nodes): {names}{tail}")


def plan_actions(
    workspace_root: Path,
    grid: Sequence[Sequence[int]],
    valid_actions: Sequence[str],
    max_nodes: int = DEFAULT_MAX_NODES,
    max_depth: int = DEFAULT_MAX_DEPTH,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    induced: Optional[dict] = None,
    candidates: Optional[Sequence] = None,
) -> Plan:
    """Search the workspace's `world_model.py` for a sequence worth executing.

    `induced` is the harness's own goal (see `goals.induce`), used wherever the
    model's `outcome`/`heuristic` are missing or fail to distinguish states.
    """
    payload = {
        "root": str(Path(workspace_root)),
        "grid": [list(row) for row in grid],
        "valid_actions": [a for a in valid_actions],
        "max_nodes": int(max_nodes),
        "max_depth": int(max_depth),
        "induced": induced or {},
        "candidates": [list(c) for c in (candidates or [])],
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SEARCH],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return Plan(error=f"search timed out after {timeout_s}s")

    if proc.returncode != 0:
        return Plan(error=f"search exited {proc.returncode}: {proc.stderr.strip()[:200]}")
    try:
        raw = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return Plan(error=f"search produced no result: {proc.stdout.strip()[:200]}")
    if "error" in raw:
        return Plan(error=raw["error"])

    return Plan(
        actions=raw.get("plan") or [],
        predicted=raw.get("predicted") or [],
        goal=raw.get("goal", "none"),
        expanded=int(raw.get("expanded") or 0),
        errors=int(raw.get("errors") or 0),
        goal_source=raw.get("goal_source", "model"),
    )


_PREDICT = r'''
import json, sys, importlib.util
from pathlib import Path

payload = json.loads(sys.stdin.read())
root = Path(payload["root"])
sys.path.insert(0, str(root))

def out(obj):
    print(json.dumps(obj))
    sys.exit(0)

try:
    spec = importlib.util.spec_from_file_location("world_model", root / "world_model.py")
    wm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wm)
    init_state = getattr(wm, "init_state", lambda g: g)
    render = getattr(wm, "render", lambda s: s)
    state = init_state([list(r) for r in payload["grid"]])
    nxt = wm.transition(state, payload["action"], x=payload.get("x"), y=payload.get("y"))
    g = render(nxt) if nxt is not None else None
    out({"predicted": [[int(v) for v in row] for row in g] if g is not None else None})
except Exception as exc:
    out({"error": f"{type(exc).__name__}: {exc}"})
'''


def predict_step(
    workspace_root: Path,
    grid: Sequence[Sequence[int]],
    action: str,
    x: Optional[int] = None,
    y: Optional[int] = None,
    timeout_s: int = 10,
) -> tuple[Optional[list], Optional[str]]:
    """What `world_model.py` says one action does from `grid`: `(predicted, error)`.

    The same `init_state -> transition -> render` chain the verifier replays, for
    a single step, so Tier 2 can hold each live action to the model that earned it.
    `(None, None)` means the model declined to predict, which is never a divergence.
    """
    payload = {"root": str(Path(workspace_root)), "grid": [list(r) for r in grid],
               "action": action, "x": x, "y": y}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PREDICT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None, f"prediction timed out after {timeout_s}s"
    try:
        raw = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None, f"prediction produced no result: {proc.stderr.strip()[:200]}"
    return raw.get("predicted"), raw.get("error")


def diverged(predicted: Optional[list], actual: Sequence[Sequence[int]], tolerance: int = 0) -> bool:
    """Whether reality has departed from what the plan expected.

    `None` means the model declined to predict this step, which is not a
    divergence -- it is an admission, and the plan continues on the agent's own
    terms. Anything it *did* predict is held to `tolerance` differing cells.

    Both sides are HUD-masked, because the verifier that granted this model Tier
    3 masked too. Comparing raw here made the two disagree: a model scoring 95%+
    under the verifier diverged on the first timer tick, and on vc33 -- the only
    game that ever reached Tier 3 -- 100% of observed cell changes were in the
    HUD band. That mismatch alone falsified 18 of 18 plans.
    """
    if predicted is None:
        return False
    if len(predicted) != len(actual):
        return True
    pred, act = mask_hud(predicted), mask_hud(actual)
    wrong = 0
    for prow, arow in zip(pred, act):
        if len(prow) != len(arow):
            return True
        for p, a in zip(prow, arow):
            if p != a:
                wrong += 1
                if wrong > tolerance:
                    return True
    return False
