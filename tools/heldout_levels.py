"""Levels on a fixed set of games only -- how an adapter trained on some public games must be judged.

Usage: `python tools/heldout_levels.py --split kaggle_sft_data/public25_split.json --games heldout RUN [RUN ...]`

SFT v2 trains on 13 public games and is evaluated on the other 12. Its evaluation run plays only those 12,
while the control (baseline3x_v23) played all 25, so a whole-run total compares different game sets. This
restricts every run to the named games before counting: per-pass levels, levels beyond each game-run's
first, and a per-game table of mean levels across passes, side by side for all runs given.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def per_run(run: Path, games: set[str]) -> dict:
    passes: dict[int, Counter] = defaultdict(Counter)
    by_game: dict[str, list[int]] = defaultdict(list)
    for path in sorted(run.rglob("*_events.jsonl")):
        stem = path.name.removesuffix("_events.jsonl")
        game, _, tag = stem.rpartition("_p")
        if game not in games:
            continue
        levels = 0
        for line in path.open(encoding="utf-8", errors="replace"):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "action" and event.get("level_completed"):
                levels += 1
        p = int(tag) if re.fullmatch(r"\d+", tag) else 0
        passes[p]["levels"] += levels
        passes[p]["beyond_first"] += max(0, levels - 1)
        passes[p]["game_runs"] += 1
        by_game[game].append(levels)
    return {"passes": dict(passes), "by_game": dict(by_game)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--games", required=True)
    args = parser.parse_args()
    games = set(json.loads(args.split.read_text(encoding="utf-8"))[args.games])
    results = {run.name: per_run(run, games) for run in args.runs}

    print(f"=== {len(games)} `{args.games}` games from {args.split.name}")
    for name, r in results.items():
        levels = [c["levels"] for _, c in sorted(r["passes"].items())]
        beyond = sum(c["beyond_first"] for c in r["passes"].values())
        runs = sum(c["game_runs"] for c in r["passes"].values())
        sd = f" sd {statistics.stdev(levels):.2f}" if len(levels) > 1 else ""
        mean = f"{statistics.mean(levels):.1f}" if levels else "n/a"
        print(f"  {name:<30} levels per pass {levels} mean {mean}{sd} | beyond first {beyond} | game-runs {runs}")
    print("\n  per game, mean levels across passes:")
    header = "  " + f"{'game':<16}" + "".join(f"{n[:14]:>16}" for n in results)
    print(header)
    for game in sorted(games):
        row = []
        for r in results.values():
            values = r["by_game"].get(game)
            row.append(f"{statistics.mean(values):>16.2f}" if values else f"{'-':>16}")
        print(f"  {game:<16}" + "".join(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
