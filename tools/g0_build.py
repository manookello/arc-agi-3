"""Build G0's state set: real harness requests, the engine state behind each, and three hindsight contexts.

Usage: `python tools/g0_build.py --out data/g0/states.jsonl [--per-game 16] [--check]`

G0 (TTT_DESIGN.md §4) measures the student-teacher gap before any training: the same model answers the
same harness request with and without privileged world feedback, and each committed move is scored by
executing it in the offline engine. This file builds everything the Kaggle notebook and the local scorer
need, and nothing is inferred that the engine can compute.

Per state:
  * `request`   -- the harness's own request at that decision (messages + tools), from the held-out corpus
                   (`nancyadhiambo/arc3-sft-data-v2`, 12 games the SFT adapters never trained on).
  * `runtime`   -- the python tool's runtime state (current frame + last HISTORY_KEEP history entries), so
                   the notebook can answer tool calls with the harness's real sandbox.
  * contexts    -- c1 consequence (what each candidate action does from here, by probing the engine),
                   c2 level hindsight (how this run actually finished this level, if it did),
                   c3 oracle (a ground-truth solution of this level; calibration only, never shipped).
  * scoring     -- the engine action prefix to this state, the interiors already visited, and the
                   interiors on the level's solution path.

Engine determinism is established by tools/engine_replay_check.py (74/75 game-runs). Every state is also
checked here: the replayed board must equal the board image in the request, or the state is dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

CORPUS = REPO / "data" / "kaggle_outputs" / "arc3-sft-data-v2" / "sft_public25_v2_heldout.jsonl"
REPLAYS = REPO / "data" / "kaggle_outputs" / "replays"
TRACES = REPO / "data" / "run_traces"
HISTORY_KEEP = 40          # the harness sends the whole history; the tail is what snippets read
HUD = 3                    # interior border, as everywhere else (observation.HUD_BORDER)

MODEL_TO_ENGINE = {"UP": "ACTION1", "DOWN": "ACTION2", "LEFT": "ACTION3", "RIGHT": "ACTION4",
                   "SPACE": "ACTION5", "MOUSE": "ACTION6", "UNDO": "ACTION7", "RESET": "RESET"}
# UNDO: Franzen's harness exposes ACTION7 under that name (G0-F, tools/g0f_build.py)
ENGINE_TO_MODEL = {v: k for k, v in MODEL_TO_ENGINE.items()}


def interior(grid) -> str:
    rows = [row[HUD:len(row) - HUD] for row in grid[HUD:len(grid) - HUD]]
    return hashlib.md5(";".join(",".join(map(str, r)) for r in rows).encode()).hexdigest()


def hex_rows(grid) -> list[str]:
    return ["".join("0123456789abcdef"[v] for v in row) for row in grid]


def display(name: str, x=None, y=None) -> str:
    """The harness's history string for an engine action."""
    label = ENGINE_TO_MODEL.get(name, name)
    return f"MOUSE(row={y}, col={x})" if label == "MOUSE" else label


def parse_display(text: str):
    """`MOUSE(row=29, col=38)` / `RIGHT` -> (engine action, x, y)."""
    import re
    text = (text or "").strip()
    m = re.match(r"MOUSE\(row=(\d+),\s*col=(\d+)\)", text)
    if m:
        return "ACTION6", int(m.group(2)), int(m.group(1))
    return MODEL_TO_ENGINE.get(text.upper(), text.upper()), None, None


# -- the run a state came from -------------------------------------------------------------------

def run_actions(run: str, stem: str) -> list[dict]:
    """Every action event of one archived game-run, in order: display, level fields, completion."""
    path = TRACES / run / "artifacts" / f"{stem}_events.jsonl"
    out = []
    for line in path.open(encoding="utf-8", errors="replace"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "action":
            out.append({"num": e["action_num"], "display": e.get("action_display") or e.get("action_name"),
                        "name": e.get("action_name"), "level": e.get("level"),
                        "completed": bool(e.get("level_completed"))})
    return out


def replay_state(arcade, code: str, prefix: list[tuple]):
    """Env after RESET + prefix, with every frame on the way (for history and visited interiors)."""
    from agent.avo.env import ArcEnvAdapter
    env = ArcEnvAdapter(arcade, code, seed=0)
    frames = [(None, env.observe().grid)]
    for name, x, y in prefix:
        obs = env.act(name, **({"x": x, "y": y} if name == "ACTION6" else {}))
        frames.append(((name, x, y), obs.grid))
    return env, frames


# -- c1: consequence ------------------------------------------------------------------------------

def describe(before, after, obs) -> str:
    """What one action did, in playfield terms. The HUD band is reported separately, never mixed in:
    a counter on row 63 otherwise stretches every bounding box to the board's edge."""
    if obs.level_completed:
        return "LEVEL COMPLETED"
    if obs.state == "GAME_OVER":
        return "game over"
    if before == after:
        return "nothing changes (dead)"
    h, w = len(after), len(after[0])
    cells = [(r, c) for r in range(HUD, h - HUD) for c in range(HUD, w - HUD) if before[r][c] != after[r][c]]
    if not cells:
        return "only the HUD/timer band changes; the playfield does not"
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    hud = any(before[r][c] != after[r][c] for r in range(h) for c in range(w)
              if r < HUD or r >= h - HUD or c < HUD or c >= w - HUD)
    return (f"{len(cells)} playfield cells change, rows {min(rows)}-{max(rows)}, cols {min(cols)}-{max(cols)}"
            + ("; the HUD also changes" if hud else ""))


def mismatch(a, b) -> int:
    """Playfield cells that differ between two boards (HUD band excluded)."""
    return sum(1 for r in range(HUD, len(a) - HUD) for c in range(HUD, len(a[r]) - HUD) if a[r][c] != b[r][c])


def consequences(arcade, code: str, prefix: list[tuple], grid, valid: list[str]) -> list[str]:
    from agent.avo.goals import action_candidates
    lines = []
    for name, x, y in action_candidates(grid, valid, max_clicks=12):
        env, _ = replay_state(arcade, code, prefix)
        obs = env.act(name, **({"x": x, "y": y} if name == "ACTION6" else {}))
        lines.append(f"- {display(name, x, y)}: {describe(grid, obs.grid, obs)}")
    return lines


# -- c2: level hindsight --------------------------------------------------------------------------

def compress(displays: list[str]) -> str:
    out, i = [], 0
    while i < len(displays):
        j = i
        while j < len(displays) and displays[j] == displays[i]:
            j += 1
        out.append(displays[i] + (f" x{j - i}" if j - i > 1 else ""))
        i = j
    return ", ".join(out)


def level_hindsight(actions: list[dict], next_num: int) -> str | None:
    """How this run finished the current level from action `next_num` on, or None if it never did."""
    ahead = [a for a in actions if a["num"] >= next_num]
    for k, a in enumerate(ahead):
        if a["completed"]:
            path = [x["display"] for x in ahead[: k + 1]]
            return (f"From exactly this board, this level was completed {len(path)} actions later, by: "
                    f"{compress(path)}.")
        if a["display"] == "RESET":
            return None
    return None


# -- c3: oracle (ground-truth replay) ------------------------------------------------------------

SOLUTION_RUNS = ("baseline3x_v23", "calib_keithtyser_fp8_LB2.18", "compaction_v23")


def load_replay(code: str) -> dict | None:
    """Per level: the solution the oracle context and the on_path/progress metrics are measured against.

    Two sources, merged per level. A ground-truth replay (`jihangli1121/arc-agi-3-replays-v1`) wins
    where one is on disk and parses. Otherwise the shortest completing attempt of that level in any of
    our own archived runs -- same engine version, and every G0 state comes from those same runs, so
    any level our agents ever cleared has one. Those are not optimal paths, which only loosens
    `on_path` (detour boards count as on it); `progress` is judged against the goal board either way.
    """
    levels = archived_levels(code)
    files = sorted(REPLAYS.glob(f"{code}-*.json"))
    if files:
        try:
            levels.update({k: {**v, "source": "replay"} for k, v in _replay_levels(files[0]).items()})
        except (json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:
            # A truncated download or an unknown format must not become a wrong oracle: skip, loudly.
            print(f"  WARNING: {files[0].name} unreadable ({type(exc).__name__}); archived solutions only")
    return levels


def archived_levels(code: str) -> dict:
    """{level: shortest completing attempt} across our archived runs, from their recorded boards."""
    best: dict = {}
    for run in SOLUTION_RUNS:
        for path in sorted((TRACES / run / "artifacts").glob(f"{code}-*_events.jsonl")):
            level, board, attempt = 0, None, None
            for line in path.open(encoding="utf-8", errors="replace"):
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("type") not in ("initial", "action") or not isinstance(e.get("board"), list):
                    continue
                after = e["board"]
                if e["type"] == "initial":
                    attempt = {"displays": [], "interiors": [interior(after)], "goal": hex_rows(after)}
                elif (e.get("action_display") or "") == "RESET":
                    attempt = {"displays": [], "interiors": [interior(after)], "goal": hex_rows(after)}
                else:
                    attempt["displays"].append(e.get("action_display") or e.get("action_name"))
                    attempt["interiors"].append(interior(after))
                    if e.get("level_completed"):
                        if level not in best or len(attempt["displays"]) < len(best[level]["displays"]):
                            best[level] = {**attempt, "source": f"{run}/{path.name.split('_events')[0]}"}
                        level += 1
                        attempt = {"displays": [], "interiors": [interior(after)], "goal": hex_rows(after)}
                    else:
                        attempt["goal"] = hex_rows(after)
                board = after
    return best


def _replay_levels(path: Path) -> dict:
    """{level: {"displays": [...], "interiors": [...]}} from a ground-truth replay.

    A record is one step: `action_input.id` (0 = RESET, 1-6 = ACTION1-6, x/y for 6), the frames it
    produced (animation, then the settled board last), and `levels_completed` after it. A RESET inside a
    level restarts that level, so a level's solution is its FINAL attempt -- the actions after the last
    RESET up to the completing one. `interiors` holds that attempt's starting board and every board it
    passed through, including the completion board, so "the move landed on the solution path" is a set
    lookup.
    """
    records = [json.loads(line)["data"] for line in path.open(encoding="utf-8") if line.strip()]
    levels: dict = {}
    board = records[0]["frame"][-1]
    level = records[0].get("levels_completed") or 0
    attempt = {"displays": [], "interiors": [interior(board)], "goal": hex_rows(board)}
    for rec in records[1:]:
        act = rec.get("action_input") or {}
        raw, data = act.get("id", 0), act.get("data") or {}
        # Replays are not uniform: ft09's ids are ints (0 = RESET), cn04's are "ACTION4" / "RESET".
        if isinstance(raw, str):
            raw = raw.strip().upper()
            ident = 0 if raw == "RESET" else int(raw.removeprefix("ACTION"))
        else:
            ident = int(raw)
        after = rec["frame"][-1] if rec.get("frame") else board
        done = rec.get("levels_completed") or 0
        if ident == 0:
            attempt = {"displays": [], "interiors": [interior(after)], "goal": hex_rows(after)}
        else:
            attempt["displays"].append(display(f"ACTION{ident}", data.get("x"), data.get("y")))
            attempt["interiors"].append(interior(after))
            if done == level:
                # The goal is the last board BEFORE the completing move: one action from done. The
                # completion frame itself already belongs to the next level.
                attempt["goal"] = hex_rows(after)
        if done > level:
            levels[level] = attempt
            level = done
            attempt = {"displays": [], "interiors": [interior(after)], "goal": hex_rows(after)}
        board = after
    return levels


def oracle_text(levels: dict, level: int, grid) -> tuple[str | None, list[str]]:
    sol = levels.get(level)
    if not sol or not sol["displays"]:
        return None, []
    here = interior(grid)
    on = [i for i, f in enumerate(sol["interiors"]) if f == here]
    text = f"A known solution of this level, from its first board, is: {compress(sol['displays'])}."
    if on:
        rest = sol["displays"][on[-1]:]
        text += f" This board is on that solution; from here the remaining actions are: {compress(rest)}."
    else:
        text += " This board is not on that solution path."
    return text, sol["interiors"]


# -- assembly -------------------------------------------------------------------------------------

def build(per_game: int, on_path_per_game: int, seed: int, check_only: bool) -> list[dict]:
    """Two passes. Pass 1 replays every corpus state once, checks it against the request's board, and
    marks whether it lies on its level's ground-truth solution. Pass 2 selects per game -- on-path
    states first, because `on_path` is only measurable there, then off-path ones where `progress` does
    the work -- and builds the full record for the selection only."""
    import arc_agi
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                            environments_dir=str(REPO / "data" / "environment_files"))
    corpus = [json.loads(line) for line in CORPUS.open(encoding="utf-8")]
    stats, replays, actions_cache, candidates = Counter(), {}, {}, defaultdict(list)

    for s in corpus:
        run, stem, _ = s["id"].split("/")
        code = stem.split("-")[0]
        if (run, stem) not in actions_cache:
            actions_cache[(run, stem)] = run_actions(run, stem)
        actions = actions_cache[(run, stem)]
        next_num = int(s["action"])
        prefix = [parse_display(a["display"]) for a in actions if a["num"] < next_num]
        try:
            env, frames = replay_state(arcade, code, prefix)
        except Exception as exc:
            stats[f"replay failed: {type(exc).__name__}"] += 1
            continue
        grid = frames[-1][1]
        user = max(i for i, m in enumerate(s["messages"]) if m["role"] == "user" and isinstance(m["content"], list))
        boards = [p["image_board"] for p in s["messages"][user]["content"] if p.get("type") == "image_board"]
        if not boards or boards[-1] != hex_rows(grid):
            stats["board mismatch (dropped)"] += 1
            continue
        stats["faithful"] += 1
        if code not in replays:
            replays[code] = load_replay(code) or {}
        sol = replays[code].get(env.observe().levels_completed)
        on_path = bool(sol and sol["displays"] and interior(grid) in set(sol["interiors"]))
        stats["on solution path"] += on_path
        candidates[s["game"]].append((on_path, s, prefix, actions, user))
    print("  pass 1: " + "  ".join(f"{k}: {v}" for k, v in sorted(stats.items())))
    if check_only:
        return []

    rng = random.Random(seed)
    out, picked = [], Counter()
    for game in sorted(candidates):
        pool = candidates[game][:]
        rng.shuffle(pool)
        on = [c for c in pool if c[0]][:on_path_per_game]
        off = [c for c in pool if not c[0]][: per_game - len(on)]
        for on_path, s, prefix, actions, user in on + off:
            code = game.split("-")[0]
            env, frames = replay_state(arcade, code, prefix)
            grid = frames[-1][1]
            obs = env.observe()
            level = obs.levels_completed
            c3, solution = oracle_text(replays[code], level, grid)
            sol = replays[code].get(level) or {}
            history = [{"action": display(*f[0]) if f[0] else "", "grid": hex_rows(f[1])} for f in frames]
            picked["on path" if on_path else "off path"] += 1
            picked["with c2"] += level_hindsight(actions, int(s["action"])) is not None
            picked["with c3"] += c3 is not None
            out.append({
                "id": s["id"], "game": s["game"], "level": level, "next_action": int(s["action"]),
                "on_path": on_path,
                "request": {"messages": s["messages"][: user + 1], "tools": s["tools"]},
                "runtime": {"history": history[-HISTORY_KEEP:], "step": len(prefix), "level": level + 1,
                            "valid_actions": [ENGINE_TO_MODEL.get(a, a) for a in obs.valid_actions]},
                "contexts": {
                    "c1": "From exactly this board, each candidate action does:\n"
                          + "\n".join(consequences(arcade, code, prefix, grid, obs.valid_actions)),
                    "c2": level_hindsight(actions, int(s["action"])), "c3": c3,
                },
                "scoring": {"prefix": prefix, "visited": sorted({interior(f[1]) for f in frames}),
                            "solution": solution, "goal": sol.get("goal")},
            })
    print("  pass 2: " + "  ".join(f"{k}: {v}" for k, v in sorted(picked.items())) + f"  total: {len(out)}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "data" / "g0" / "states.jsonl")
    parser.add_argument("--per-game", type=int, default=16)
    parser.add_argument("--on-path-per-game", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--check", action="store_true", help="pass 1 only: fidelity and on-path counts")
    args = parser.parse_args()
    states = build(args.per_game, args.on_path_per_game, args.seed, args.check)
    if args.check:
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for st in states:
            fh.write(json.dumps(st) + "\n")
    print(f"wrote {len(states)} states to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
