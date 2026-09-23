"""Can we tell early that a game will score nothing, and what is the freed time worth elsewhere?

Usage: `python tools/triage_calibration.py RUN [RUN ...]`   (no GPU, reads archived events only)

The triage arm abandons games that cannot score and hands their budget to games that still can. It
has two halves, and this calibrates both from archived trajectories before any GPU is spent:

1. **The kill rule.** "No level by minute T" is replayed against every game-run. A kill is *false*
   when the game went on to clear a level after T; those levels are the price of the rule.

2. **The value of the freed time.** In the scored rerun the pool is a semaphore that refills at once
   (`solver.py:898`) and the per-game cap is fixed at `total / waves` (`run.py:624`). Killing a game
   there only starts the next queued game sooner, so the run ends early and the freed time is lost --
   unless the games still running once the queue drains may play on to the soft end ("tail
   extension"). Freed time is therefore worth the level rate of a game that is still live near its
   cap, which this measures as completions per game-hour in late time buckets.

The clock is the timestamp in each analysis transcript header (`| 23:41:56 |`), wrapped past
midnight. Outcomes come from `*_viewer_data.json`, not from counting events.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_STAMP = re.compile(r"\| (\d\d):(\d\d):(\d\d) \|")
_COMPLETED = re.compile(r'"level_completed":\s*true')


@dataclass
class GameRun:
    game: str
    levels: int
    total_levels: int
    minutes: float                                       # first to last stamp
    level_minutes: list[float] = field(default_factory=list)   # elapsed at each completion


def read_run(events: Path) -> GameRun | None:
    viewer = events.with_name(events.name.replace("_events.jsonl", "_viewer_data.json"))
    if not viewer.exists():
        return None
    meta = json.loads(viewer.read_text(encoding="utf-8", errors="replace"))

    start = last = None
    offset = 0.0
    level_minutes: list[float] = []
    for line in events.open(encoding="utf-8", errors="replace"):
        # Only analysis headers carry the clock, and only completions matter otherwise; skip the
        # (large) board lines cheaply before paying for a json parse.
        # Separators vary between runs (compact vs spaced), so match on the values alone.
        if '"analysis"' not in line and not _COMPLETED.search(line):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "analysis":
            match = _STAMP.search(str(event.get("transcript", ""))[:300])
            if not match:
                continue
            hours, minutes, seconds = (int(g) for g in match.groups())
            stamp = hours * 3600 + minutes * 60 + seconds + offset
            if last is not None and stamp < last - 3600:     # crossed midnight
                offset += 86400
                stamp += 86400
            if start is None:
                start = stamp
            last = max(last or stamp, stamp)
        elif event.get("level_completed") and start is not None:
            level_minutes.append((last - start) / 60)
    if start is None:
        return None
    return GameRun(
        game=events.name.split("-")[0],
        levels=int(meta.get("levels_completed") or 0),
        total_levels=int(meta.get("total_levels") or 0),
        minutes=(last - start) / 60,
        level_minutes=level_minutes,
    )


def kill_table(runs: list[GameRun], thresholds: list[int]) -> None:
    total_minutes = sum(r.minutes for r in runs)
    total_levels = sum(r.levels for r in runs)
    print("  kill rule: zero levels by minute T")
    print("  %5s %7s %7s %6s %8s %11s %8s" % ("T", "live@T", "killed", "false", "lvl lost",
                                             "freed g-min", "freed %"))
    for t in thresholds:
        live = [r for r in runs if r.minutes > t]
        killed = [r for r in live if not any(m <= t for m in r.level_minutes)]
        false = [r for r in killed if r.levels > 0]
        lost = sum(r.levels for r in false)
        freed = sum(r.minutes - t for r in killed)
        print("  %5d %7d %7d %6d %4d/%-4d %11.0f %7.1f%%"
              % (t, len(live), len(killed), len(false), lost, total_levels, freed,
                 100 * freed / total_minutes if total_minutes else 0.0))


def rate_table(runs: list[GameRun], bucket: int, late_from: int = 60) -> None:
    """Level completions per live game-hour, by time bucket and by whether the game had scored."""
    horizon = max(r.minutes for r in runs)
    print("  level rate per live game-hour (a game is live in a bucket while it is still playing)")
    print("  %11s | %9s %7s %6s | %9s %7s %6s"
          % ("minutes", "scored:g-h", "levels", "rate", "zero:g-h", "levels", "rate"))
    start = 0
    while start < horizon:
        end = start + bucket
        cells = {True: [0.0, 0], False: [0.0, 0]}
        for r in runs:
            if r.minutes <= start:
                continue
            had_scored = any(m <= start for m in r.level_minutes)
            cells[had_scored][0] += (min(r.minutes, end) - start) / 60
            cells[had_scored][1] += sum(1 for m in r.level_minutes if start < m <= end)
        row = []
        for key in (True, False):
            hours, levels = cells[key]
            row += [hours, levels, levels / hours if hours else 0.0]
        print("  %4d-%-6d | %9.1f %7d %6.2f | %9.1f %7d %6.2f" % (start, end, *row))
        start = end

    # The verdict line. Freed time is only worth anything if the games it moves TO produce levels
    # faster, late in the cap, than the games it is taken FROM.
    late = {True: [0.0, 0], False: [0.0, 0]}
    for r in runs:
        if r.minutes <= late_from:
            continue
        had_scored = any(m <= late_from for m in r.level_minutes)
        late[had_scored][0] += (r.minutes - late_from) / 60
        late[had_scored][1] += sum(1 for m in r.level_minutes if m > late_from)
    rates = {k: (v[1] / v[0] if v[0] else 0.0) for k, v in late.items()}
    print("  pooled after minute %d: scored %.2f levels/g-h (%d in %.1f g-h) | zero %.2f (%d in %.1f g-h)"
          % (late_from, rates[True], late[True][1], late[True][0],
             rates[False], late[False][1], late[False][0]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--thresholds", default="10,20,30,45,60,75,90")
    parser.add_argument("--bucket", type=int, default=20, help="minutes per rate bucket")
    parser.add_argument("--per-game", action="store_true", help="one row per game-run")
    args = parser.parse_args()
    thresholds = [int(t) for t in args.thresholds.split(",")]

    for run in args.runs:
        artifacts = run / "artifacts" if (run / "artifacts").is_dir() else run
        runs = [g for p in sorted(artifacts.glob("*_events.jsonl")) if (g := read_run(p))]
        if not runs:
            print(f"=== {run.name}: no events")
            continue
        scored = [r for r in runs if r.levels]
        print(f"=== {run.name}: {len(runs)} game-runs, {sum(r.levels for r in runs)} levels, "
              f"{len(scored)} scored; median length {sorted(r.minutes for r in runs)[len(runs) // 2]:.0f} min, "
              f"max {max(r.minutes for r in runs):.0f}")
        firsts = sorted(r.level_minutes[0] for r in scored if r.level_minutes)
        if firsts:
            pct = lambda q: firsts[min(len(firsts) - 1, int(q * len(firsts)))]
            print("  first level at minute: p50 %.0f  p75 %.0f  p90 %.0f  max %.0f"
                  % (pct(0.5), pct(0.75), pct(0.9), firsts[-1]))
        if args.per_game:
            for r in sorted(runs, key=lambda r: (r.game, -r.levels)):
                print("  %-6s %3d/%-3d %6.0f min  levels at %s"
                      % (r.game, r.levels, r.total_levels, r.minutes,
                         ", ".join("%.0f" % m for m in r.level_minutes) or "-"))
        kill_table(runs, thresholds)
        rate_table(runs, args.bucket)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
