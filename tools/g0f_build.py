"""Build G0-F's state set: G0 (TTT_DESIGN.md §4) ported to the production stack -- Franzen's harness on
Qwen3.8-Flash-Next -- so the student-teacher gap is measured on the model we would actually train.

Usage: `python tools/g0f_build.py [--per-game 14] [--on-path-per-game 5] [--check]`

Sources (all ours, all the same engine version):
  * requests  -- `*_p0_requests.jsonl` of `franzen_solvedmem_truth_sched_rerun_v2`: the harness's real
                 requests (messages, tools, chat kwargs). Only turn starts are used (last message from the
                 user), where the model makes a fresh decision.
  * prefixes  -- that run's `benchmark.json` action history. A request at "Current state: step N, level L"
                 is rebuilt by replaying the game-run's first N actions in the offline engine, and kept only if
                 the engine is at level L AND the request's board image (640x640, 10x per cell) decodes to
                 exactly the engine's 64x64 board.
  * c1        -- consequences: what each candidate action does from this board (engine probes).
  * c2        -- level hindsight: how THIS game-run went on to finish this level from this board, if it did
                 without a RESET.
  * c3        -- oracle: the shortest completing attempt of this level across every Franzen-stack pass we
                 hold (`kaggle_submission_franzen/walls.py` runs). Calibration only; never trained on.
Output schema is tools/g0_build.py's, so `tools/g0_score.py --states` scores it unchanged.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import g0_build as g0  # noqa: E402

# Overridable so the same file runs on a Kaggle CPU kernel (kaggle_g0f/build_states_notebook.py) as here.
TRACES = Path(os.environ.get("G0F_TRACES") or REPO / "data" / "run_traces")
ENV_DIR = Path(os.environ.get("G0F_ENV_DIR") or REPO / "data" / "environment_files")
REQUEST_RUN = os.environ.get("G0F_REQUEST_RUN") or "franzen_solvedmem_truth_sched_rerun_v2"
# runs whose completing attempts feed the c3 oracle (kaggle_submission_franzen/walls.py's crowded passes)
ORACLE_RUNS = (os.environ.get("G0F_ORACLE_RUNS") or ",".join([
    "franzen_own_v3_4pass", "public_anthonyxlyu", "public_hknight888", "public_lizw1233", "public_sigeward",
    "franzen_solvedmem_truth_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v1",
    "franzen_solvedmem_truth_sched_assay_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v2",
    "public_vladimiryakunin"])).split(",")
OUT = REPO / "data" / "g0f" / "states.jsonl"
# the 12 lottery games (kaggle_submission_franzen/walls.py census); the request run holds logs for all 25
GAMES = (os.environ.get("G0F_GAMES") or "cn04,g50t,ka59,lf52,ls20,re86,s5i5,sc25,sp80,su15,tn36,wa30").split(",")
STEP_RE = re.compile(r"Current state: step (\d+), level (\d+)\.")
ENGINE_TO_MODEL = {**g0.ENGINE_TO_MODEL, "ACTION7": "UNDO"}
# The harness's board-image palette (kaggle_sft_pilot/sft_data.py ARC_COLOR_MAP; checked against request images).
PALETTE = {0: (255, 255, 255), 1: (204, 204, 204), 2: (153, 153, 153), 3: (102, 102, 102), 4: (51, 51, 51),
           5: (0, 0, 0), 6: (229, 58, 163), 7: (255, 123, 204), 8: (249, 60, 49), 9: (30, 147, 255),
           10: (136, 216, 241), 11: (255, 220, 0), 12: (255, 133, 27), 13: (146, 18, 49), 14: (79, 204, 48),
           15: (163, 86, 214)}


def palette():
    return dict(PALETTE)


def board_from_png(url: str, pal: dict) -> list[list[int]] | None:
    """The 64x64 board behind a 10x-upscaled board image: each cell's centre pixel, nearest palette colour."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    except Exception:
        return None
    if im.size != (640, 640):
        return None
    px = im.load()
    out = []
    for r in range(64):
        row = []
        for c in range(64):
            rgb = px[c * 10 + 5, r * 10 + 5]
            row.append(min(pal, key=lambda k: sum((a - b) ** 2 for a, b in zip(pal[k], rgb))))
        out.append(row)
    return out


def histories(runs: list[str], games: set[str] | None = None) -> dict[str, list[dict]]:
    """game_id -> [game-run dicts] from each run's benchmark.json, in file order (p0 first)."""
    out = defaultdict(list)
    for run in runs:
        path = TRACES / run / "benchmark.json"
        if not path.is_file():
            continue
        for gr in json.loads(path.read_text(encoding="utf-8"))["game_runs"]:
            if games is not None and gr["game_id"] not in games:
                continue
            out[gr["game_id"]].append({"run": run, "history": [h["action"] for h in gr["history"]],
                                       "apl": gr["actions_per_level"], "done": gr["levels_completed"]})
    return out


def as_prefix(actions: list[dict]) -> list[tuple]:
    out = []
    for a in actions:
        data = a.get("data") or {}
        out.append((a["id"], data.get("x"), data.get("y")) if a["id"] == "ACTION6" else (a["id"], None, None))
    return out


def disp(step) -> str:
    name, x, y = step
    if name == "ACTION7":
        return "UNDO"
    return g0.display(name, x, y)


def oracle_levels(arcade, code: str, runs: list[dict]) -> dict:
    """{level: {displays, interiors, goal}}: the shortest final attempt that completed the level, replayed."""
    best = {}
    for gr in runs:
        start = 0
        for level in range(gr["done"]):
            end = start + gr["apl"][level]
            seg = as_prefix(gr["history"][start:end])
            last_reset = max((i for i, s in enumerate(seg) if s[0] == "RESET"), default=-1)
            attempt = seg[last_reset + 1:]
            if attempt and (level not in best or len(attempt) < len(best[level]["attempt"])):
                best[level] = {"attempt": attempt, "prefix": as_prefix(gr["history"][:start]) + seg[:last_reset + 1]}
            start = end
    out = {}
    for level, b in best.items():
        env, frames = g0.replay_state(arcade, code, b["prefix"])
        interiors, boards = [g0.interior(frames[-1][1])], [frames[-1][1]]
        for name, x, y in b["attempt"]:
            obs = env.act(name, **({"x": x, "y": y} if name == "ACTION6" else {}))
            interiors.append(g0.interior(obs.grid))
            boards.append(obs.grid)
        goal = boards[-2] if len(boards) >= 2 else boards[-1]      # one move before completion
        out[level] = {"displays": [disp(s) for s in b["attempt"]], "interiors": interiors,
                      "goal": g0.hex_rows(goal)}
    return out


def turn_starts(path: Path) -> list[int]:
    """Line numbers of requests whose last message is the user's (a fresh decision)."""
    keep = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "request" and r["messages"] and r["messages"][-1]["role"] == "user":
                keep.append(i)
    return keep


def read_line(path: Path, n: int) -> dict:
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i == n:
                return json.loads(line)
    raise IndexError(n)


def build(per_game: int, on_path_per_game: int, seed: int, check_only: bool, out_path: Path | None = None) -> int:
    """Streams states to `out_path` one at a time. Candidates keep only (on_path, line, step): a candidate's
    frames (hundreds of 64x64 boards) are rebuilt for the picked ones only, so memory stays flat."""
    import arc_agi
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE, environments_dir=str(ENV_DIR))
    pal = palette()
    logs = sorted(p for p in (TRACES / REQUEST_RUN).glob("*_p0_requests.jsonl") if p.name[:4] in GAMES)
    wanted = {p.name.replace("_p0_requests.jsonl", "") for p in logs}
    hist = histories(ORACLE_RUNS, wanted)
    request_runs = histories([REQUEST_RUN], wanted)
    rng = random.Random(seed)
    stats, written = Counter(), 0
    sink = out_path.open("w", encoding="utf-8") if (out_path and not check_only) else None
    for path in logs:
        stem = path.name.replace("_requests.jsonl", "")
        game = stem.rsplit("_", 1)[0]
        code = game.split("-")[0]
        gr = request_runs[game][0]
        oracle = oracle_levels(arcade, code, hist[game])
        lines = turn_starts(path)
        rng.shuffle(lines)
        cands = []
        for n in lines:
            if len(cands) >= 4 * per_game:
                break
            r = read_line(path, n)
            user = r["messages"][-1]
            text = " ".join(p.get("text", "") for p in user["content"]) if isinstance(user["content"], list) else user["content"]
            m = STEP_RE.search(text or "")
            if not m:
                stats["no step line"] += 1
                continue
            step, level = int(m.group(1)), int(m.group(2))
            # "step N" is the 1-based number of the action about to be taken: the board is after N-1 actions
            # (checked: the request image matches the N-1 replay cell for cell, the N replay does not)
            prefix = as_prefix(gr["history"][:step - 1])
            if len(prefix) != step - 1:
                stats["history too short"] += 1
                continue
            env, frames = g0.replay_state(arcade, code, prefix)
            grid, obs = frames[-1][1], env.observe()
            if obs.levels_completed + 1 != level:
                stats["level mismatch (dropped)"] += 1
                continue
            images = [p["image_url"]["url"] for p in (user["content"] if isinstance(user["content"], list) else [])
                      if p.get("type") == "image_url"]
            seen = board_from_png(images[0], pal) if images else None
            if seen is None or seen != [list(row) for row in grid]:
                stats["board mismatch (dropped)"] += 1
                continue
            stats["faithful"] += 1
            sol = oracle.get(obs.levels_completed)
            on_path = bool(sol and g0.interior(grid) in set(sol["interiors"]))
            stats["on path"] += on_path
            cands.append((on_path, n, step))
            del r, env, frames, grid, seen, images
        on = [c for c in cands if c[0]][:on_path_per_game]
        off = [c for c in cands if not c[0]][:per_game - len(on)]
        if check_only:
            continue
        for on_path, n, step in on + off:
            r = read_line(path, n)
            prefix = as_prefix(gr["history"][:step - 1])
            env, frames = g0.replay_state(arcade, code, prefix)
            obs = env.observe()
            level = obs.levels_completed
            sol = oracle.get(level) or {}
            # c2: how this game-run went on from here to finish this level, if it did without a RESET
            end = sum(gr["apl"][:level + 1])
            c2 = None
            if gr["done"] > level:
                ahead = as_prefix(gr["history"][step - 1:end])
                if ahead and all(s[0] != "RESET" for s in ahead):
                    c2 = (f"From exactly this board, this level was completed {len(ahead)} actions later, by: "
                          f"{g0.compress([disp(s) for s in ahead])}.")
            c3, solution = g0.oracle_text(oracle, level, frames[-1][1])
            record = {
                "id": f"{REQUEST_RUN}/{path.name}/{step}", "game": game, "level": level, "next_action": step,
                "on_path": on_path,
                "request": {"messages": r["messages"], "tools": r["tools"],
                            "chat_template_kwargs": r.get("chat_template_kwargs") or {}},
                "runtime": {"history": [{"action": disp(f[0]) if f[0] else "", "grid": g0.hex_rows(f[1])}
                                        for f in frames][-g0.HISTORY_KEEP:],
                            "step": step, "level": level + 1,
                            "valid_actions": [ENGINE_TO_MODEL.get(a, a) for a in obs.valid_actions]},
                "contexts": {
                    "c1": "From exactly this board, each candidate action does:\n"
                          + "\n".join(g0.consequences(arcade, code, prefix, frames[-1][1], obs.valid_actions)),
                    "c2": c2, "c3": c3,
                },
                "scoring": {"prefix": prefix, "visited": sorted({g0.interior(f[1]) for f in frames}),
                            "solution": solution, "goal": sol.get("goal")},
            }
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            written += 1
            del record, r, frames, env
            stats["picked on path" if on_path else "picked off path"] += 1
            stats["with c2"] += c2 is not None
            stats["with c3"] += c3 is not None
        print(f"  {game}: {len(lines)} turn starts, {len(cands)} faithful candidates, picked {len(on) + len(off)}",
              flush=True)
    if sink:
        sink.close()
    print("  " + "  ".join(f"{k}: {v}" for k, v in sorted(stats.items())))
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-game", type=int, default=14)
    parser.add_argument("--on-path-per-game", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--check", action="store_true", help="fidelity and on-path counts only")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = build(args.per_game, args.on_path_per_game, args.seed, args.check, args.out)
    if not args.check:
        print(f"wrote {n} states to {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
