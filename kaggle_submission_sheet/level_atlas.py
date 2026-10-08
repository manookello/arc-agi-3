"""The level atlas: every (game, level) any run reached, across the sheetu12b-family runs.

    python kaggle_submission_sheet/level_atlas.py [--json OUT] <run_dir> [<run_dir> ...]

Per (game, level): how many runs reached it, how many cleared it, the analysis steps and actions each clear
took, the human baseline and the ground-truth replay's action count for that level, and -- for every run
that STALLED on it (the clock ran out there) -- the model's last notes about the level (world / goal /
action model and plan, as carried in its final user prompt).

Levels are 1-based: level L is reached when L-1 levels are complete, cleared when L are.
Replays: data/kaggle_outputs/replays/<game>-<guid>.json (CC-BY `jihangli1121/arc-agi-3-replays-v1`),
analysis only -- nothing game-specific from them may be shipped into the solver.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from diagnose_levels import segments  # noqa: E402

REPLAYS = REPO / "data" / "kaggle_outputs" / "replays"
NOTE_RX = re.compile(r"^- (World model|Goal model|Action model|Plan|Open questions|Cross-level notes): (.*)$", re.M)
LEVELS_RX = re.compile(r"""['"]levels_completed['"]:\s*['"]?(\d+)""")


def replay_actions_per_level(game: str) -> list[int] | None:
    """Actions the ground-truth replay spent on each level (index 0 = level 1), or None if absent."""
    paths = sorted(REPLAYS.glob(f"{game}-*.json"))
    if not paths:
        return None
    per, last = [], 0
    count = 0
    with paths[0].open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            m = LEVELS_RX.search(line[:400]) or LEVELS_RX.search(line[-600:])
            if i == 0 or not m:
                continue                                    # record 0 is the initial state (RESET)
            count += 1
            done = int(m.group(1))
            while done > last:
                per.append(count)
                count = 0
                last += 1
    return per


def last_notes(transcript: str) -> dict:
    """The world-model block of the LAST user prompt in an analysis transcript."""
    cut = transcript.rfind("[USER PROMPT]")
    block = transcript[cut:] if cut >= 0 else transcript
    notes = {}
    for label, value in NOTE_RX.findall(block):
        notes[label] = value.strip()[:500]
    return notes


def run_rows(run: Path) -> list[dict]:
    bench = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    rows = []
    for r in bench["game_runs"]:
        game = r["game_id"].split("-")[0]
        L, k = int(r["number_of_levels"]), int(r.get("levels_completed") or 0)
        used = list(r.get("actions_per_level") or [])
        ev = run / "artifacts" / f"{r['game_id']}_p0_events.jsonl"
        segs = segments(ev) if ev.is_file() else []
        steps = {}
        for s in segs:                                     # segment levels are 1-based "level being played"
            steps.setdefault(s["level"], 0)
            steps[s["level"]] += len(s["steps"])
        stall_notes = {}
        if k < L and ev.is_file():
            last_an = None
            for line in ev.open(encoding="utf-8"):
                e = json.loads(line)
                if e.get("type") == "analysis":
                    last_an = e
            if last_an is not None:
                stall_notes = last_notes(last_an.get("transcript", ""))
        rows.append({"run": run.name, "game": game, "L": L, "k": k, "used": used, "steps": steps,
                     "base": list(r.get("base_actions_per_level") or []), "stall_notes": stall_notes,
                     "actions": len(r.get("history") or [])})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args()
    rows = [row for run in args.runs for row in run_rows(run)]
    n_runs = len(args.runs)
    atlas = []
    for game in sorted({r["game"] for r in rows}):
        g = [r for r in rows if r["game"] == game]
        L = g[0]["L"]
        base = g[0]["base"]
        replay = replay_actions_per_level(game)
        best = max(r["k"] for r in g)
        for level in range(1, min(L, best + 1) + 1):
            reached = [r for r in g if r["k"] >= level - 1]
            cleared = [r for r in reached if r["k"] >= level]
            stalled = [r for r in reached if r["k"] == level - 1]
            atlas.append({
                "game": game, "level": level, "L": L, "reached": len(reached), "cleared": len(cleared),
                "runs_cleared": [r["run"] for r in cleared], "runs_stalled": [r["run"] for r in stalled],
                "steps_to_clear": [r["steps"].get(level, 0) for r in cleared],
                "actions_to_clear": [r["used"][level - 1] for r in cleared if level - 1 < len(r["used"])],
                "steps_stalled": [r["steps"].get(level, 0) for r in stalled],
                "base_actions": base[level - 1] if level - 1 < len(base) else None,
                "replay_actions": replay[level - 1] if replay and level - 1 < len(replay) else None,
                "stall_notes": {r["run"]: r["stall_notes"] for r in stalled},
                "value": 100.0 * 2 * level / (L * (L + 1)) / 25,       # public-25 points this level adds
            })
    print(f"{'game':5s} {'lvl':>3s}  {'clear/reach':>11s}  {'steps to clear':>16s}  {'stalled steps':>14s}  "
          f"{'actions':>12s}  {'base':>4s} {'replay':>6s}  {'+public':>7s}  class")
    for a in atlas:
        cls = ("ALWAYS" if a["cleared"] == a["reached"] else "LOTTERY" if a["cleared"] else "NEVER")
        a["class"] = cls
        print(f"{a['game']:5s} {a['level']:3d}  {a['cleared']:4d}/{a['reached']:<6d}  {str(a['steps_to_clear'])[:16]:>16s}  "
              f"{str(a['steps_stalled'])[:14]:>14s}  {str(a['actions_to_clear'])[:12]:>12s}  "
              f"{str(a['base_actions']):>4s} {str(a['replay_actions']):>6s}  {a['value']:7.2f}  {cls}")
    lottery = [a for a in atlas if a["class"] == "LOTTERY"]
    never = [a for a in atlas if a["class"] == "NEVER"]
    print(f"\nruns: {n_runs}; levels ever cleared (best-of): "
          f"{sum(1 for a in atlas if a['cleared'])}; always cleared when reached: "
          f"{sum(1 for a in atlas if a['class'] == 'ALWAYS')}; LOTTERY (won sometimes): {len(lottery)}, worth "
          f"{sum(a['value'] for a in lottery):.2f} public if always won; NEVER cleared (next frontier): {len(never)}")
    if args.json:
        args.json.write_text(json.dumps(atlas, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
