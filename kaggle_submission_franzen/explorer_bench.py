"""How many public-25 levels can a model-free explorer clear, from each level's start, on the real engine?

    python kaggle_submission_franzen/explorer_bench.py [--max-actions 20000] [--games ar25,bp35] [--out PATH]

For every (game, level): reach the level's start by replaying a recorded prefix (the actions of levels 0..k-1 from a
crowded-regime run that got at least that far), CHECK that the engine reports levels_completed == k, then run Richard
Csaky's model-free graph explorer (notebooks/milestone2/richardcsaky/runtime/src/arena/explorer.py, imported
read-only) until the engine reports the level cleared or the action budget ends. A clear counts only when the engine's
own levels_completed rises.

The point: games wait for a GPU slot most of the crowded run, and the environments step thousands of actions a second
on a CPU, so a level the explorer clears costs no tokens. Its own score is ~0 (squared action efficiency), but it
unlocks the deeper levels for the model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "notebooks" / "milestone2" / "richardcsaky" / "runtime" / "src" / "arena"))
import explorer as cx  # noqa: E402  (Csaky's module, used unchanged)

TRACES = REPO / "data" / "run_traces"
RUNS = ["franzen_own_v3_4pass", "public_anthonyxlyu", "public_hknight888", "public_lizw1233", "public_sigeward",
        "public_vladimiryakunin", "franzen_solvedmem_truth_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v1",
        "franzen_solvedmem_truth_sched_assay_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v2"]


def prefixes() -> dict[str, list[tuple[int, list[dict], list[int]]]]:
    """game -> [(levels_completed, history actions, actions_per_level)], deepest runs first."""
    out: dict[str, list] = {}
    for run in RUNS:
        path = TRACES / run / "benchmark.json"
        if not path.is_file():
            continue
        for gr in json.loads(path.read_text(encoding="utf-8"))["game_runs"]:
            out.setdefault(gr["game_id"], []).append(
                (gr["levels_completed"], [h["action"] for h in gr["history"]], gr["actions_per_level"]))
    for v in out.values():
        v.sort(key=lambda t: -t[0])
    return out


def step(env, act: dict):
    from arcengine import GameAction
    name = act["id"]
    if name == "RESET":
        return env.reset()
    data = dict(act.get("data") or {})
    return env.step(GameAction[name], data)


def reach(arcade, game_id: str, level: int, candidates) -> tuple[object, object] | None:
    """An env sitting at the start of `level`, verified by the engine, or None."""
    for done, acts, apl in candidates:
        if done < level:
            continue
        n = sum(apl[:level])
        env = arcade.make(game_id, seed=0)
        frame = env.reset()
        for act in acts[:n]:
            frame = step(env, act)
            if frame is None:
                break
        if frame is not None and int(frame.levels_completed) == level:
            return env, frame
    return None


def main() -> int:
    import arc_agi
    from arcengine import GameAction

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-actions", type=int, default=20000)
    parser.add_argument("--max-seconds", type=float, default=120.0)
    parser.add_argument("--games", default="")
    parser.add_argument("--out", type=Path, default=REPO / "data" / "run_traces" / "explorer_bench.json")
    parser.add_argument("--frontier", type=float, default=None,
                        help="only levels the model clears with probability below this, once reached (walls.py runs)")
    args = parser.parse_args()
    frontier = None
    if args.frontier is not None:
        sys.path.insert(0, str(HERE))
        import walls
        depth: dict[str, list[int]] = {}
        n_levels: dict[str, int] = {}
        for run in walls.FRANZEN + walls.SCHED + walls.OTHER:
            for p in walls.load(run):
                for r in p:
                    depth.setdefault(r["game_id"], []).append(r["levels_completed"])
                    n_levels[r["game_id"]] = r["number_of_levels"]
        frontier = set()
        for g, v in depth.items():
            for k in range(min(max(v) + 1, n_levels[g])):   # 0-based level k: reached by passes with depth >= k
                reached = sum(1 for d in v if d >= k)
                if reached and sum(1 for d in v if d >= k + 1) / reached < args.frontier:
                    frontier.add(f"{g}:{k}")
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                            environments_dir=str(REPO / "data" / "environment_files"))
    envs = {e.game_id: e for e in arcade.get_environments()}
    pref = prefixes()
    wanted = [g for g in sorted(envs) if not args.games or g[:4] in args.games.split(",")]
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    for gid in wanted:
        n_levels = len(envs[gid].baseline_actions or [])
        for level in range(n_levels):
            key = f"{gid}:{level}"
            if key in results or (frontier is not None and key not in frontier):
                continue
            got = reach(arcade, gid, level, pref.get(gid, []))
            if got is None:
                results[key] = {"reached": False}
                print(f"{gid} level {level + 1}: no recorded prefix reaches it", flush=True)
                continue
            env, frame = got
            available = [GameAction.from_id(i).name for i in (frame.available_actions or [])]
            t0 = time.monotonic()
            res = cx.explore_level(env, np.array(frame.frame[-1], dtype=np.uint8), level, available,
                                   max_actions=args.max_actions, max_seconds=args.max_seconds,
                                   should_stop=lambda: False)
            raw = res.get("raw")
            engine_cleared = bool(res["cleared"]) and raw is not None and int(raw.levels_completed) > level
            results[key] = {"reached": True, "cleared": engine_cleared, "actions": res["actions"],
                            "states": res["states"], "game_overs": res["game_overs"],
                            "path_len": len(res["path"]) if res.get("path") else None,
                            "stop": res["stop_reason"], "seconds": round(time.monotonic() - t0, 2),
                            "baseline": (envs[gid].baseline_actions or [None] * n_levels)[level]}
            r = results[key]
            print(f"{gid} level {level + 1}/{n_levels}: {'CLEARED' if engine_cleared else 'no'} after {r['actions']} "
                  f"actions, {r['states']} states, {r['seconds']}s (path {r['path_len']}, baseline {r['baseline']})",
                  flush=True)
            args.out.write_text(json.dumps(results, indent=0), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
