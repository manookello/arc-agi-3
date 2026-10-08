"""Reply length on first calls vs re-entry calls, per run; and memory carries per game.

    python kaggle_submission_sheet/diagnose_reentry.py <run_dir> [<run_dir> ...]

A re-entry is an analyze() call whose analysis step equals the previous call's step for the same game
(the 60 s yield). Pairs each AGENTFIX_TIMING chat line with the analyze line that follows it for that
game, so every request is labelled first-call or re-entry -- in runs with and without F25.
"""
from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path


def kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def main() -> int:
    for run in map(Path, sys.argv[1:]):
        lines = (run / "stdout.log").read_text(encoding="utf-8", errors="replace").splitlines()
        pending: dict[str, list[int]] = {}
        last_step: dict[str, str] = {}
        first, reentry = [], []
        carries: dict[str, int] = {}
        for line in lines:
            if line.startswith("AGENTFIX_TIMING chat "):
                d = kv(line)
                if d.get("ctok", "").isdigit():
                    pending.setdefault(d.get("state", "?"), []).append(int(d["ctok"]))
            elif line.startswith("AGENTFIX_TIMING analyze "):
                d = kv(line)
                game, step = d.get("state", "?"), d.get("step")
                bucket = reentry if last_step.get(game) == step else first
                bucket.extend(pending.pop(game, []))
                last_step[game] = step
            elif line.startswith("AGENTFIX_EVENT memory_carry "):
                g = kv(line).get("game", "?").split("-")[0]
                carries[g] = carries.get(g, 0) + 1
        print(f"== {run.name}")
        print(f"  first-call requests {len(first):4d}: reply p50 {st.median(first):5.0f}  mean {st.mean(first):5.0f}")
        print(f"  re-entry requests   {len(reentry):4d}: reply p50 {st.median(reentry):5.0f}  mean {st.mean(reentry):5.0f}")
        if carries:
            print(f"  memory carries by game: {dict(sorted(carries.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
