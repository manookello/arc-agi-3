"""Benchmark the public no-LLM planner `ikevayansky/arc-planner-v1` on our offline games.

Run:
    python tools/run_planner_v1.py --src <planner_src.py> [--env-dir DIR] [--games N]
                                   [--max-actions N] [--out results.json]

Why this exists. Five arms that bought the model more actions have now failed, and the remaining
ideas all cost tokens we do not have. `arc-planner-v1` is the strongest public agent that costs
NOTHING to run: pure CPU, no LLM, no usage limit, and fully submittable under the competition's
no-internet rule. It also independently arrived at two things we identified as missing --
`MotionTracker` (cross-frame object motion) and dead-click pruning (a sharper `novelty-gate`,
pruning a proven-inert component *before* spending an action rather than after nine).

So the question worth a free CPU hour is simple: does a zero-cost agent get near our 2.18?

The notebook writes its agent to /tmp/my_agent.py via `%%writefile` and subclasses the official
starter-kit `Agent`. That base only supplies plumbing (game_id, frames, a main loop), so this
supplies a minimal stand-in and drives `choose_action` against `arc_agi` directly -- the same
arcade `run_offline_test.py` uses, so the numbers are comparable to our own runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import arc_agi  # noqa: E402
from arcengine import GameAction  # noqa: E402
from run_offline_test import game_score  # noqa: E402

ENV_DIR = REPO / "data" / "environment_files"


class _StubAgent:
    """The parts of the starter-kit Agent base that MyAgent actually touches.

    The real base (data/ARC-AGI-3-Agents/agents/agent.py) adds a gateway main loop, HTTP
    plumbing and a Recorder, none of which we want offline. What the agent's decision logic
    reads is small: `game_id`, `action_counter`, `frames`, `timer`, and the derived
    `state`/`levels_completed`. Missing `action_counter` silently routes every turn through
    MyAgent's `except BaseException` fallback, which plays legal RANDOM actions -- the run looks
    healthy and measures nothing, so these are asserted rather than assumed.
    """

    MAX_ACTIONS = float("inf")

    def __init__(self, *args, game_id: str = "offline", **kwargs):
        self.game_id = game_id
        self.card_id = "offline"
        self.guid = ""
        self.agent_name = "planner-v1"
        self.tags: list = []
        self.frames: list = []
        self.action_counter = 0
        self.timer = time.time()
        self._cleanup = False

    @property
    def state(self):
        return self.frames[-1].state

    @property
    def levels_completed(self) -> int:
        return int(self.frames[-1].levels_completed)

    @property
    def seconds(self) -> float:
        return (time.time() - self.timer) * 100 // 1 / 100

    @property
    def is_playback(self) -> bool:
        return False

    @property
    def name(self) -> str:
        return self.__class__.__name__.lower()


def _action_data(action) -> dict:
    """Read back the coordinates the agent set on a click action.

    `GameAction.set_data({"x":..,"y":..})` stores a structured `action_data` object, NOT a dict,
    and there is no `.data` attribute at all. Reading `.data` yields None, so every ACTION6 was
    dispatched with `{}` and `env.step` died on KeyError 'x' -- fatally on games like tn36 where
    `available_actions` is `[6]` and the click is the only legal move. That silently turned a
    benchmark of the planner into a benchmark of this adapter.
    """
    if not getattr(action, "is_complex", lambda: False)():
        return {}
    ad = getattr(action, "action_data", None)
    if ad is None:
        return {}
    x, y = getattr(ad, "x", None), getattr(ad, "y", None)
    return {"x": int(x), "y": int(y)} if x is not None and y is not None else {}


def load_agent_module(src_path: Path):
    """Exec the extracted agent source with the stub base injected."""
    source = src_path.read_text(encoding="utf-8")
    module = types.ModuleType("planner_v1")
    module.__dict__["Agent"] = _StubAgent
    # @dataclass resolves annotations through sys.modules[cls.__module__]; without this the
    # decorator dies on the first dataclass in the file.
    sys.modules["planner_v1"] = module
    # The generated file does `from ..agent import Agent`; strip that relative import, which
    # cannot resolve outside the starter-kit package, and rely on the injected name.
    source = "\n".join(
        line for line in source.splitlines()
        if not line.strip().startswith("from ..agent import")
    )
    exec(compile(source, str(src_path), "exec"), module.__dict__)  # noqa: S102
    return module


def play(arcade, game_id: str, agent_cls, max_actions: int, baseline: list,
         verbose: bool) -> dict:
    env = arcade.make(game_id)
    frame = env.reset()
    agent = agent_cls(game_id=game_id)
    agent.frames = [frame]
    frames = [frame]
    actions = 0
    best_levels = 0
    illegal = 0
    # RHAE needs actions PER LEVEL, and the offline env does not expose them, so count here:
    # every action lands on the level the agent was on when it played it.
    per_level: list[int] = [0] * max(1, len(baseline))
    t0 = time.time()
    error = None

    try:
        while actions < max_actions:
            if agent.is_done(frames, frame):
                break
            level_before = int(getattr(frame, "levels_completed", 0) or 0)

            # The agent never issues RESET: MyAgent._avail filters it out, because the official
            # base's main loop owns resets. Offline that loop is ours, so a dead board would be
            # played into forever and the game would score 0 for adapter reasons, not agent ones.
            state_name = getattr(getattr(frame, "state", None), "name", "")
            if state_name in ("NOT_PLAYED", "GAME_OVER"):
                action = GameAction.RESET
                action.set_data({})
            else:
                action = agent.choose_action(frames, frame)
                if action is None:
                    error = "agent returned no action"
                    break
                # An action the environment does not currently offer makes step() return None,
                # which would end the game. Keep the agent's choice when legal, else take a
                # legal one so the run measures the planner rather than this mismatch.
                legal = list(getattr(frame, "available_actions", []) or [])
                legal_ids = {int(getattr(a, "value", a)) for a in legal}
                if legal_ids and int(getattr(action, "value", -1)) not in legal_ids:
                    illegal += 1
                    action = GameAction.from_id(sorted(legal_ids)[0])
                    action.set_data({"x": 0, "y": 0} if action.is_complex() else {})

            frame = env.step(action, data=_action_data(action),
                             reasoning={"reason": "planner-v1"})
            if frame is None:
                error = "step() returned None"
                break
            frames.append(frame)
            agent.frames = frames
            actions += 1
            agent.action_counter = actions
            if level_before < len(per_level):
                per_level[level_before] += 1
            best_levels = max(best_levels, int(getattr(frame, "levels_completed", 0) or 0))
            if getattr(frame, "state", None) is not None and frame.state.name == "WIN":
                break
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"

    base = list(baseline)
    rhae = game_score(per_level, base, best_levels, len(base)) if base else 0.0
    row = {"game_id": game_id, "actions": actions, "levels": best_levels,
           "of": len(base), "rhae": rhae, "elapsed_s": round(time.time() - t0, 1), "illegal": illegal,
           "error": error}
    if verbose:
        print(f"  {game_id:22} acts={actions:4} levels={best_levels}/{len(base):<3} "
              f"rhae={rhae:6.2f} {('ERR ' + str(error)[:50]) if error else ''}", flush=True)
    return row


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extracted planner agent source")
    ap.add_argument("--env-dir", default=None)
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--max-actions", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv[1:])
    logging.basicConfig(level=logging.CRITICAL)

    env_dir = Path(args.env_dir) if args.env_dir else ENV_DIR
    module = load_agent_module(Path(args.src))
    agent_cls = getattr(module, "MyAgent", None)
    if agent_cls is None:
        print("no MyAgent in the source")
        return 1

    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                           environments_dir=str(env_dir))
    envs = arcade.get_environments()
    baselines = {e.game_id: list(getattr(e, "baseline_actions", []) or []) for e in envs}
    ids = [e.game_id for e in envs][: args.games] if args.games else [e.game_id for e in envs]
    print(f"planner-v1 on {len(ids)} games from {env_dir.name}, cap {args.max_actions}\n")

    rows = [play(arcade, g, agent_cls, args.max_actions, baselines.get(g, []), verbose=True)
            for g in ids]
    scored = [r for r in rows if r["rhae"] > 0]
    total_lv = sum(r["levels"] for r in rows)
    print(f"\nmean RHAE {sum(r['rhae'] for r in rows)/len(rows):.2f}   "
          f"scoring {len(scored)}/{len(rows)}   levels {total_lv}   "
          f"actions {sum(r['actions'] for r in rows)}   "
          f"errors {sum(1 for r in rows if r['error'])}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
