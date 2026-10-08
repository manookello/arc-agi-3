"""Winners vs losers on the same (game, level): are failures near misses, and does behaviour separate them?

    python kaggle_submission_franzen/winners_losers.py [run_dir ...]      (default: 4 eval + 3 rerun-profile runs)

Reads <run>/artifacts/*_events.jsonl: one `action` event per action (the full 64x64 board after it) and one
`analysis` event per model turn (its transcript: thinking, tool code, tool results, response metadata).

A level attempt is one game-run's play on one level. It WON if the run cleared the level, and it is a FAIR LOSS
if the run stopped on the level after spending at least the median winning cost there (so it had a real chance).
A LOTTERY level has at least one win and one fair loss. Cost is generated characters (thinking + reply + tool
code), ~3.3 per token.

1. Near misses. The games are deterministic, so a level's states can be matched across runs. HUD cells (any
   cell that changes on more than a third of a game's actions, plus a 3-cell border) are masked. A winner's
   state k actions before its clearing action is "k from a win". For each fair loss: the closest it came, as
   the minimum over its visited states of that distance (an upper bound on the true distance).
2. Behaviour. Features over each attempt's first X characters, where X is the level's median winning cost
   (winners that cleared sooner contribute their whole attempt, so features are rates). Compared within each
   lottery level, winners' mean against fair losses' mean, then signed across levels.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics as st
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACES = HERE.parent / "data" / "run_traces"
EVAL_RUNS = ["franzen_baseline_eval_v1", "franzen_solvedmem_eval_v1", "franzen_solvedmem_eval_v2",
             "franzen_solvedmem_compact_eval_v1"]
# rerun-profile runs; their events were pulled to <run>/events_dl/ with `kaggle kernels output --file-pattern`
CROWDED_RUNS = ["franzen_solvedmem_truth_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v2",
                "franzen_solvedmem_truth_sched_assay_rerun_v1"]
DEFAULT_RUNS = EVAL_RUNS + CROWDED_RUNS
BORDER = 3
HUD_SHARE = 1 / 3
CHARS_PER_TOKEN = 3.3
META = re.compile(r"\[MODEL RESPONSE META\]\n(.*?)(?=\n\[[A-Z][A-Z :_/-]+\]|\Z)", re.S)
RESULT = re.compile(r"\[TOOL RESULT: python\]\n(.*?)(?=\n\[[A-Z][A-Z :_/-]+\]|\Z)", re.S)


def files(runs: list[Path]) -> list[tuple[str, Path]]:
    return [(run.name, p) for run in runs for p in sorted(run.rglob("*_events.jsonl"))]


def hud_masks(paths: list[tuple[str, Path]]) -> dict[str, set[int]]:
    """Per game: cells that change on more than HUD_SHARE of its actions (counters, step bars)."""
    changes: dict[str, list[int]] = {}
    actions: dict[str, int] = defaultdict(int)
    for _, path in paths:
        game = path.name[:4]
        cnt = changes.setdefault(game, [0] * 4096)
        prev = None
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row.get("type") not in ("initial", "action"):
                continue
            flat = [v for r in row["board"] for v in r]
            if prev is not None and row["type"] == "action":
                actions[game] += 1
                for i, (a, b) in enumerate(zip(prev, flat)):
                    if a != b:
                        cnt[i] += 1
            prev = flat
    masks = {}
    for game, cnt in changes.items():
        n = max(actions[game], 1)
        masks[game] = {i for i, c in enumerate(cnt) if c > HUD_SHARE * n}
    return masks


def interior_hash(board: list[list[int]], mask: set[int]) -> str:
    h = hashlib.blake2b(digest_size=12)
    for r in range(BORDER, 64 - BORDER):
        row = board[r]
        h.update(bytes((0 if (r * 64 + c) in mask else row[c] + 1) for c in range(BORDER, 64 - BORDER)))
    return h.hexdigest()


def turn_features(transcript: str) -> dict:
    gen = code = 0
    calls = 0
    for meta in META.findall(transcript):
        m = re.search(r"content_chars: (\d+)", meta)
        r = re.search(r"reasoning_chars: (\d+)", meta)
        gen += (int(m.group(1)) if m else 0) + (int(r.group(1)) if r else 0)
        for args in re.findall(r'"arguments": "((?:[^"\\]|\\.)*)"', meta):
            calls += 1
            code += len(args)
    results = RESULT.findall(transcript)
    joined_code = "\n".join(re.findall(r'"arguments": "((?:[^"\\]|\\.)*)"', transcript))
    return {
        "chars": gen + code, "think": gen, "calls": calls,
        "errors": sum(1 for t in results if "Traceback (most recent call last)" in t or re.search(r"^\w*Error: ", t, re.M)),
        "frame_diff": int("frame_diff(" in joined_code),
        "animation": int("last_animation" in joined_code),
        "search": int(bool(re.search(r"\b(bfs|BFS|deque|heapq|astar|a_star|dijkstra)\b", joined_code))),
    }


def parse(run: str, path: Path, mask: set[int]) -> dict:
    """One game-run: its actions (level played, display name, state key, changed, death, clear) and turns."""
    acts, turns = [], []
    level, prev_key = None, None
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        kind = row.get("type")
        if kind == "initial":
            level, prev_key = int(row.get("level") or 1), interior_hash(row["board"], mask)
            acts.append({"level": level, "act": "START", "key": prev_key, "changed": False, "dead": False,
                         "clear": False})
        elif kind == "action":
            key = interior_hash(row["board"], mask)
            acts.append({"level": level, "act": str(row.get("action_display") or row.get("action_name")),
                         "key": key, "changed": key != prev_key, "dead": bool(row.get("game_over")),
                         "clear": bool(row.get("level_completed"))})
            level, prev_key = int(row.get("level") or level), key
        elif kind == "analysis":
            turns.append({"level": int(row.get("level") or 1), **turn_features(row.get("transcript") or "")})
    return {"run": run, "game": path.name[:4], "name": path.name.split("_events")[0], "acts": acts, "turns": turns}


def attempts(gr: dict) -> list[dict]:
    """Split one game-run into level attempts. A turn belongs to the level it started on."""
    out = {}
    for t in gr["turns"]:
        a = out.setdefault(t["level"], {"turns": [], "acts": []})
        a["turns"].append(t)
    for i, a in enumerate(gr["acts"]):
        if a["act"] == "START":
            continue
        out.setdefault(a["level"], {"turns": [], "acts": []})["acts"].append(a)
    start_keys = {}
    for i, a in enumerate(gr["acts"]):           # the state each level starts from
        if a["act"] == "START":
            start_keys.setdefault(a["level"], a["key"])
        elif a["clear"]:
            nxt = gr["acts"][i]["key"]
            start_keys.setdefault(a["level"] + 1, nxt)
    res = []
    for lvl, a in sorted(out.items()):
        res.append({"game": gr["game"], "run": gr["run"], "name": gr["name"], "level": lvl,
                    "won": any(x["clear"] for x in a["acts"]), "turns": a["turns"], "acts": a["acts"],
                    "cost": sum(t["chars"] for t in a["turns"]), "start": start_keys.get(lvl)})
    return res


def path_states(att: dict) -> list[str]:
    """States the attempt visited before its clearing action (or all of them), the start included."""
    seq = [att["start"]] if att["start"] else []
    for a in att["acts"]:
        if a["clear"]:
            break
        seq.append(a["key"])
    return seq


def prefix(att: dict, budget: float) -> tuple[list[dict], list[dict]]:
    """The turns within the first `budget` characters, and the actions those turns issued (in order). A win's
    clearing turn is left out: executing a found solution is many cheap actions, which would flatter every rate."""
    turns, spent = [], 0
    pool = att["turns"][:-1] if att["won"] and len(att["turns"]) > 1 else att["turns"]
    for t in pool:
        if spent >= budget:
            break
        turns.append(t)
        spent += t["chars"]
    # turns do not record which actions they issued, so actions are apportioned by the share of turns kept
    share = len(turns) / max(len(att["turns"]), 1)
    acts = att["acts"][: round(share * len(att["acts"]))] if share < 1 else att["acts"]
    return turns, acts


def features(att: dict, budget: float) -> dict:
    turns, acts = prefix(att, budget)
    chars = max(sum(t["chars"] for t in turns), 1)
    tok_k = chars / CHARS_PER_TOKEN / 1000
    n = max(len(acts), 1)
    real = [a for a in acts if a["act"] not in ("RESET",)]
    return {
        "actions/1k tok": len(acts) / tok_k,
        "new states/action": len({a["key"] for a in acts}) / n,
        "no-op share": sum(1 for a in real if not a["changed"]) / max(len(real), 1),
        "deaths/1k tok": sum(a["dead"] for a in acts) / tok_k,
        "action types": len({a["act"].split("(")[0] for a in real}),
        "UNDO+RESET share": sum(1 for a in acts if a["act"] in ("UNDO", "RESET")) / n,
        "tokens/turn": chars / CHARS_PER_TOKEN / max(len(turns), 1),
        "first-turn tokens": (turns[0]["chars"] / CHARS_PER_TOKEN) if turns else 0.0,
        "actions/turn": len(acts) / max(len(turns), 1),
        "tool errors/call": sum(t["errors"] for t in turns) / max(sum(t["calls"] for t in turns), 1),
        "frame_diff turns": sum(t["frame_diff"] for t in turns) / max(len(turns), 1),
        "search-code turns": sum(t["search"] for t in turns) / max(len(turns), 1),
    }


def sign_p(k: int, n: int) -> float:
    """Two-sided sign test."""
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    runs = [Path(a) if Path(a).is_dir() else TRACES / a for a in (sys.argv[1:] or DEFAULT_RUNS)]
    paths = files(runs)
    print(f"{len(paths)} game-runs from {len(runs)} runs")
    masks = hud_masks(paths)
    print("HUD cells masked per game:", {g: len(m) for g, m in sorted(masks.items()) if m})
    grs = [parse(run, p, masks[p.name[:4]]) for run, p in paths]
    by_level: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for gr in grs:
        for att in attempts(gr):
            by_level[(att["game"], att["level"])].append(att)

    # sanity: does each level start from the same masked state in every run that reached it?
    same = sum(1 for atts in by_level.values() if len({a["start"] for a in atts if a["start"]}) == 1)
    print(f"levels whose start state matches across runs: {same} of {len(by_level)}")

    lottery = []
    for (g, lvl), atts in sorted(by_level.items()):
        wins = [a for a in atts if a["won"]]
        if not wins:
            continue
        med = st.median(a["cost"] for a in wins)
        losses = [a for a in atts if not a["won"] and a["cost"] >= med]
        if losses:
            lottery.append(((g, lvl), wins, losses, med))
    print(f"\nlottery levels (>= 1 win and >= 1 fair loss): {len(lottery)}")
    print(f"  {sum(len(w) for _, w, _, _ in lottery)} wins, {sum(len(l) for _, _, l, _ in lottery)} fair losses")

    # 1. near misses
    print("\n1. NEAR MISSES: the closest each fair loss came to a winner's path (actions from that winner's clear)")
    buckets = defaultdict(int)
    rows = []
    for (g, lvl), wins, losses, med in lottery:
        dist: dict[str, tuple[int, int]] = {}      # state -> (actions to that winner's clear, its path length)
        for w in wins:
            seq = path_states(w)
            for i, key in enumerate(seq):
                d = len(seq) - i
                if d < dist.get(key, (10 ** 9, 0))[0]:
                    dist[key] = (d, len(seq))
        for los in losses:
            seen = set(path_states(los))
            ds = [dist[k] for k in seen if k in dist and k != los["start"]]
            best = min(ds) if ds else None
            progress = (1 - best[0] / best[1]) if best else 0.0
            b = ("never left the start on a winner's path" if best is None else
                 "at least 80% along a winner's path" if progress >= 0.8 else
                 "50-80% along" if progress >= 0.5 else "under 50% along")
            buckets[b] += 1
            rows.append((g, lvl, los["run"].replace("franzen_", "")[:24], best, progress, los["cost"] / med))
    for b in ("at least 80% along a winner's path", "50-80% along", "under 50% along",
              "never left the start on a winner's path"):
        print(f"  {b:42s} {buckets[b]:3d}")
    print(f"  {'game':5s} {'lvl':>3s} {'losing run':24s} {'closest (actions left / path)':>30s} {'progress':>8s} {'spend/x':>7s}")
    for g, lvl, run, best, progress, spend in sorted(rows, key=lambda r: -r[4]):
        where = f"{best[0]} / {best[1]}" if best else "-"
        print(f"  {g:5s} {lvl:3d} {run:24s} {where:>30s} {progress:8.0%} {spend:7.1f}")

    # 2. behaviour
    print("\n2. BEHAVIOUR over each attempt's first X (X = the level's median winning cost), within each level")
    names = list(features(lottery[0][1][0], 1e9).keys()) if lottery else []
    diffs = defaultdict(list)
    win_vals, los_vals = defaultdict(list), defaultdict(list)
    for (g, lvl), wins, losses, med in lottery:
        fw = [features(a, med) for a in wins]
        fl = [features(a, med) for a in losses]
        for k in names:
            mw, ml = st.mean(f[k] for f in fw), st.mean(f[k] for f in fl)
            diffs[k].append(mw - ml)
            win_vals[k].append(mw)
            los_vals[k].append(ml)
    print(f"  {'feature':20s} {'winners':>9s} {'losers':>9s}  {'levels W>L':>10s}  {'sign p':>6s}")
    for k in names:
        d = [x for x in diffs[k] if abs(x) > 1e-12]
        up = sum(1 for x in d if x > 0)
        print(f"  {k:20s} {st.median(win_vals[k]):9.3f} {st.median(los_vals[k]):9.3f}  {up:4d} / {len(d):<4d}  {sign_p(up, len(d)):6.3f}")

    # 3. could a scheduler use it? Within-level pairwise AUC (winner vs fair loss) from an EARLY prefix only,
    # among attempts still unsolved at that point. Within-level AUC flatters a cross-game scheduler; the stream
    # gate needs ~0.72 to break even (scheduler_replay.py --signal-value).
    print("\n3. EARLY SIGNAL: within-level AUC, winner vs fair loss, from features of the first share of X")
    for share in (0.3, 0.6):
        conc = defaultdict(float)
        pairs = 0
        for (g, lvl), wins, losses, med in lottery:
            budget = share * med
            live_w = [a for a in wins if sum(t["chars"] for t in a["turns"][:-1]) >= budget]
            if not live_w:
                continue
            fw = [features(a, budget) for a in live_w]
            fl = [features(a, budget) for a in losses]
            pairs += len(fw) * len(fl)
            for k in names:
                for x in fw:
                    for y in fl:
                        conc[k] += 1.0 if x[k] > y[k] else 0.5 if x[k] == y[k] else 0.0
        if not pairs:
            continue
        ranked = sorted(names, key=lambda k: -abs(conc[k] / pairs - 0.5))
        print(f"  first {share:.0%} of X ({pairs} winner/loser pairs, winners still unsolved there): "
              + ", ".join(f"{k} {conc[k] / pairs:.2f}" for k in ranked[:6]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
