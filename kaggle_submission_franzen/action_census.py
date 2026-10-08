"""Action-level failure census from artifacts/*_events.jsonl: no-op actions, deaths, and deaths that repeat an
earlier fatal attempt on the same level move for move (the games are deterministic, so a repeat is pure waste).

    python kaggle_submission_franzen/action_census.py data/run_traces/<run> [...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def census(run: Path) -> dict:
    c: Counter = Counter()
    repeat_cost = 0
    for path in sorted((run / "artifacts").glob("*_events.jsonl")):
        attempt: list[str] = []
        level = None
        fatal: set[tuple[int, tuple[str, ...]]] = set()
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row.get("type") != "action":
                continue
            name = str(row.get("action_display") or row.get("action_name") or "")
            lv = int(row.get("level") or 0)
            if lv != level:
                level, attempt = lv, []
            c["actions"] += 1
            if name.upper() == "RESET":
                c["reset"] += 1
                attempt = []
                continue
            if name.upper() == "UNDO":
                c["undo"] += 1
            attempt.append(name)
            if str(row.get("board_changed")) == "False":
                c["noop"] += 1
            if str(row.get("game_over")) == "True":
                c["deaths"] += 1
                key = (lv, tuple(attempt))
                if key in fatal:
                    c["repeated_deaths"] += 1
                    repeat_cost += len(attempt)
                fatal.add(key)
                attempt = []
            if str(row.get("level_completed")) == "True":
                attempt = []
    c["repeat_cost_actions"] = repeat_cost
    return c


def main() -> int:
    for arg in sys.argv[1:]:
        c = census(Path(arg))
        a = max(1, c["actions"])
        print(f"{Path(arg).name}: {c['actions']} actions | no-op {c['noop']} ({100 * c['noop'] / a:.1f}%) | "
              f"deaths {c['deaths']} | identical repeated deaths {c['repeated_deaths']} costing {c['repeat_cost_actions']} "
              f"actions ({100 * c['repeat_cost_actions'] / a:.1f}%) | RESET {c['reset']} | UNDO {c['undo']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
