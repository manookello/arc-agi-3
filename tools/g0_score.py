"""Score G0: execute every committed move in the offline engine, then compute the student-teacher gaps.

Usage: `python tools/g0_score.py EPISODES.jsonl [--states data/g0/states.jsonl]`
       `python tools/g0_score.py --selftest`     # synthetic episodes; checks the scorer before GPU time

Per committed move (the first action of the first `action(...)` call), from the state's engine replay:
  valid    -- the engine accepted it
  live     -- the playfield changed (interior outside the 3-cell HUD band)
  new      -- the resulting playfield was never visited earlier in that game-run
  on_path  -- the resulting playfield lies on the ground-truth solution of this level (read on states
              that were ON that path -- off it, almost no single move gets back on)
  progress -- the playfield is strictly closer (fewer mismatched cells) to the level's goal board, the
              board one move before the ground-truth solution completes it; or the move completes it
  level    -- it completed the level
An episode that never committed a move scores 0 on every metric: not acting is a decision too.

Gap = teacher - student (student rep 0), paired by state, 90% bootstrap CI. Noise = the same statistic
for student rep 1 - student rep 0: the instrument's run-to-run floor, measured in the same run.

Verdict, pre-registered in TTT_DESIGN.md §4. A "primary read" is `progress` over all states, or
`on_path` over the on-path states; each has its own noise floor, max(5 pp, 2 x the widest end of the
student-vs-student 90% CI).
  VOID  if c3 (the oracle, the positive control) clears neither primary read with its CI excluding 0
        -- then the instrument cannot see a gap at all, and c1/c2 say nothing.
  PASS  if c1 or c2 clears a primary read's floor with its CI excluding 0.
  KILL  otherwise.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from g0_build import MODEL_TO_ENGINE, interior, mismatch  # noqa: E402

METRICS = ("valid", "live", "new", "on_path", "progress", "level")
TEACHERS = ("c1", "c2", "c3")


def engine_action(entry) -> tuple | None:
    """The harness's normalised action entry -> (engine name, x, y)."""
    if isinstance(entry, str):
        entry = {"action": entry}
    if not isinstance(entry, dict):
        return None
    name = MODEL_TO_ENGINE.get(str(entry.get("action", "")).strip().upper())
    if name is None:
        return None
    if name == "ACTION6":
        try:
            return name, int(entry["col"]), int(entry["row"])
        except (KeyError, TypeError, ValueError):
            return None
    return name, None, None


def score_move(arcade, state: dict, actions) -> dict:
    from g0_build import replay_state
    zero = {m: 0 for m in METRICS}
    if not actions:
        return {**zero, "committed": 0}
    move = engine_action(actions[0])
    if move is None:
        return {**zero, "committed": 1}
    code = state["game"].split("-")[0]
    env, frames = replay_state(arcade, code, [tuple(p) for p in state["scoring"]["prefix"]])
    before = frames[-1][1]
    name, x, y = move
    try:
        obs = env.act(name, **({"x": x, "y": y} if name == "ACTION6" else {}))
    except Exception:
        return {**zero, "committed": 1}
    after = interior(obs.grid)
    solution = set(state["scoring"]["solution"])
    goal = state["scoring"].get("goal")
    progress = 0
    if obs.level_completed:
        progress = 1
    elif goal:
        target = [[int(ch, 16) for ch in row] for row in goal]
        progress = int(mismatch(obs.grid, target) < mismatch(before, target))
    return {"committed": 1, "valid": 1, "live": int(after != interior(before)),
            "new": int(after not in set(state["scoring"]["visited"])),
            "on_path": int(bool(solution) and after in solution),
            "progress": progress, "level": int(bool(obs.level_completed))}


def paired(scores: dict, a: tuple, b: tuple, metric: str, ids: list[str], seed: int = 7):
    """mean(b - a) over states where both exist, with a 90% bootstrap CI."""
    diffs = [scores[(i, *b)][metric] - scores[(i, *a)][metric] for i in ids
             if (i, *a) in scores and (i, *b) in scores]
    if not diffs:
        return None
    rng = random.Random(seed)
    boots = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return {"n": len(diffs), "gap": statistics.mean(diffs),
            "ci": (boots[int(.05 * len(boots))], boots[int(.95 * len(boots)) - 1])}


def report(states: list[dict], episodes: list[dict]) -> dict:
    import arc_agi
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                            environments_dir=str(REPO / "data" / "environment_files"))
    by_id = {s["id"]: s for s in states}
    scores = {}
    for ep in episodes:
        if ep.get("error") or ep["id"] not in by_id:
            continue
        scores[(ep["id"], ep["cond"], ep["rep"])] = score_move(arcade, by_id[ep["id"]], ep.get("actions"))
    ids = sorted(by_id)
    on_path_ids = [i for i in ids if by_id[i].get("on_path")]

    print(f"=== G0: {len(states)} states ({len(on_path_ids)} on their level's solution path), "
          f"{len(scores)} scored episodes, {sum(1 for e in episodes if e.get('error'))} errors")
    print("  %-10s %4s  %s" % ("condition", "n", "  ".join(f"{m:>8}" for m in ("committed", *METRICS))))
    for cond, rep in (("student", 0), ("student", 1), *((c, 0) for c in TEACHERS)):
        rows = [v for (i, c, r), v in scores.items() if c == cond and r == rep]
        if rows:
            print("  %-10s %4d  %s" % (f"{cond}{rep if cond == 'student' else ''}", len(rows),
                                       "  ".join(f"{100 * statistics.mean(x[m] for x in rows):7.1f}%"
                                                 for m in ("committed", *METRICS))))

    out = {"gaps": {}}
    print("\n  paired gaps vs student rep 0 (pp, 90% CI); on_path is read on on-path states only")
    for metric in ("progress", "on_path", "live", "new", "level"):
        pool = on_path_ids if metric == "on_path" else ids
        noise = paired(scores, ("student", 0), ("student", 1), metric, pool)
        line = f"  {metric:8} noise " + (f"{100 * noise['gap']:+5.1f} [{100 * noise['ci'][0]:+5.1f},{100 * noise['ci'][1]:+5.1f}]"
                                           if noise else "   n/a")
        for c in TEACHERS:
            g = paired(scores, ("student", 0), (c, 0), metric, pool)
            out["gaps"][(c, metric)] = g
            line += (f" | {c} {100 * g['gap']:+5.1f} [{100 * g['ci'][0]:+5.1f},{100 * g['ci'][1]:+5.1f}] n={g['n']}"
                     if g else f" | {c}    n/a")
        out["gaps"][("noise", metric)] = noise
        print(line)

    def floor(metric):
        noise = out["gaps"][("noise", metric)]
        return max(0.05, 2 * max(abs(noise["ci"][0]), abs(noise["ci"][1]))) if noise else 0.05

    def clears(cond, metric, need):
        g = out["gaps"][(cond, metric)]
        return bool(g) and g["gap"] >= need and g["ci"][0] > 0

    primary = ("progress", "on_path")
    floors = {m: floor(m) for m in primary}
    out["floors"] = floors
    print("\n  floors: " + ", ".join(f"{m} {100 * f:.1f} pp" for m, f in floors.items()))
    if not any(clears("c3", m, 0.0) for m in primary):
        verdict = "VOID -- the oracle (positive control) shows no gap on either primary read"
    else:
        passing = [(c, m) for c in ("c1", "c2") for m in primary if clears(c, m, floors[m])]
        verdict = (f"PASS -- {', '.join(f'{c} on {m}' for c, m in passing)} clears its floor" if passing
                   else "KILL -- neither c1 nor c2 clears a primary floor")
    print(f"\n  VERDICT: {verdict}")
    out["verdict"] = verdict
    return out


def selftest(states: list[dict]) -> int:
    """Synthetic episodes: students take a dead or random move, the c3 teacher takes the solution's move.

    Proves the scorer can see a gap before GPU time is spent on producing one. The student reps differ
    only in random choices, so the noise row should be near zero and c3's gap clearly positive.
    """
    rng = random.Random(1)
    from g0_build import replay_state
    import arc_agi
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                            environments_dir=str(REPO / "data" / "environment_files"))
    episodes = []
    for s in states:
        valid = s["runtime"]["valid_actions"]
        simple = [a for a in valid if a not in ("MOUSE", "RESET")] or ["SPACE"]
        for rep in (0, 1):
            episodes.append({"id": s["id"], "cond": "student", "rep": rep,
                             "actions": [{"action": rng.choice(simple)}]})
        # c3 teacher: an omniscient chooser -- probe the candidate moves and take one that lands on the
        # solution or makes progress, if any does. It must produce a gap, or the scorer is broken.
        from agent.avo.goals import action_candidates
        code = s["game"].split("-")[0]
        prefix = [tuple(p) for p in s["scoring"]["prefix"]]
        _, frames = replay_state(arcade, code, prefix)
        engine_valid = [MODEL_TO_ENGINE[a] for a in valid if a in MODEL_TO_ENGINE]
        best = [{"action": simple[0]}]
        for name, x, y in action_candidates(frames[-1][1], engine_valid, max_clicks=12):
            entry = ({"action": "MOUSE", "row": y, "col": x} if name == "ACTION6"
                     else {"action": next(k for k, v in MODEL_TO_ENGINE.items() if v == name)})
            scored = score_move(arcade, s, [entry])
            if scored["on_path"] or scored["progress"]:
                best = [entry]
                break
        episodes.append({"id": s["id"], "cond": "c3", "rep": 0, "actions": best})
    report(states, episodes)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episodes", nargs="?", type=Path)
    parser.add_argument("--states", type=Path, default=REPO / "data" / "g0" / "states.jsonl")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="selftest: first N states only")
    args = parser.parse_args()
    states = [json.loads(line) for line in args.states.open(encoding="utf-8")]
    if args.selftest:
        return selftest(states[: args.limit] if args.limit else states)
    episodes = [json.loads(line) for line in args.episodes.open(encoding="utf-8")]
    report(states, episodes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
