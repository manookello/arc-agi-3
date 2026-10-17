"""When levels were cleared in a Franzen-stack eval run: is the run still gaining depth when the clock stops?

    python kaggle_submission_franzen/level_curve.py data/run_traces/<run> [...]

Each level completion is stamped with the wall-clock time of the analysis step that issued it (the
transcript header of the preceding `analysis` event). The run start is `started:` in summary.txt.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

HEADER = re.compile(r"\| (\d\d:\d\d:\d\d) \|")


def completions(run: Path) -> tuple[datetime, list[tuple[float, str, int]]]:
    started = next(ln for ln in (run / "summary.txt").read_text(encoding="utf-8").splitlines() if ln.startswith("started:"))
    t0 = datetime.strptime(started.split(":", 1)[1].strip(), "%Y-%m-%d %H:%M:%S")
    out = []
    for path in sorted((run / "artifacts").glob("*_events.jsonl")):
        game = path.name.split("-")[0]
        last = None
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row.get("type") == "analysis":
                m = HEADER.search(row.get("transcript") or "")
                if m:
                    t = datetime.combine(t0.date(), datetime.strptime(m.group(1), "%H:%M:%S").time())
                    if t < t0 - timedelta(hours=1):          # past midnight
                        t += timedelta(days=1)
                    last = t
            elif row.get("type") == "action" and str(row.get("level_completed")) == "True" and last is not None:
                out.append(((last - t0).total_seconds() / 60.0, game, int(row.get("level") or 0)))
    return t0, sorted(out)


def main() -> int:
    for arg in sys.argv[1:]:
        run = Path(arg)
        _, done = completions(run)
        # 15-min marks for the 2 h profiles; hourly marks for the long profile (500 min)
        last = max((t for t, *_ in done), default=0.0)
        step = 15 if last <= 150 else 60
        marks = list(range(step, max(135, int(last // step + 1) * step) + 1, step))
        cum = [sum(1 for t, *_ in done if t <= m) for m in marks]
        late_from = 90 if step == 15 else marks[-1] - 120
        late = [(g, lv) for t, g, lv in done if t > late_from]
        print(f"{run.name}: {len(done)} completions")
        print("  minute:  " + " ".join(f"{m:>4}" for m in marks))
        print("  levels:  " + " ".join(f"{c:>4}" for c in cum))
        print(f"  per {step}m: " + " ".join(f"{b - a:>4}" for a, b in zip([0] + cum, cum)))
        print(f"  after minute {late_from}: {len(late)} levels in {len({g for g, _ in late})} games: "
              + ", ".join(f"{g}->L{lv}" for g, lv in late))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
