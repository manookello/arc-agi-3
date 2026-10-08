"""Split every stall into CLOCK (the level barely got played) vs COMPETENCE (it was played long and lost).

    python kaggle_submission_sheet/stall_split.py <level_atlas.json> <run_dir> [<run_dir> ...]

A stall is a run whose clock ran out on a level. Its analysis steps on that level decide the class:
<= 8 steps (under the p75 of steps a CLEAR needs) = clock-limited; >= 13 steps = competence; between = mixed.
For each class: how many stalls, which (game, level), and the public-25 value of winning them. Also: steps
per cleared level by level index per run, to see whether a lever (memory) makes later levels cheaper.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from level_atlas import run_rows  # noqa: E402


def main() -> int:
    atlas = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    runs = [Path(p) for p in sys.argv[2:]]
    clear_steps = [s for a in atlas for s in a["steps_to_clear"]]
    q75 = st.quantiles(clear_steps, n=4)[2]
    print(f"steps a clear needs: p50 {st.median(clear_steps):.0f}, p75 {q75:.0f}, p90 {st.quantiles(clear_steps, n=10)[8]:.0f} "
          f"(n={len(clear_steps)})")
    classes = {"clock": [], "mixed": [], "competence": []}
    for a in atlas:
        for steps in a["steps_stalled"]:
            cls = "clock" if steps <= 8 else "competence" if steps >= 13 else "mixed"
            classes[cls].append((a["game"], a["level"], steps, a["value"]))
    for cls, items in classes.items():
        by_level = {}
        for g, lv, s, v in items:
            by_level.setdefault((g, lv), []).append(s)
        value = sum(v for _, _, _, v in items)
        print(f"\n{cls.upper():10s} stalls {len(items):3d} (value if each were won: {value:5.2f} public over "
              f"{len(runs)} runs = {value / len(runs):4.2f} per run)")
        print("   " + ", ".join(f"{g} L{lv} {sorted(s)}" for (g, lv), s in sorted(by_level.items())))

    print("\nsteps per CLEARED level, by level index, per run (does a lever make later levels cheaper?)")
    for run in runs:
        rows = run_rows(run)
        by_idx = {}
        for r in rows:
            for level in range(1, r["k"] + 1):
                by_idx.setdefault(level, []).append(r["steps"].get(level, 0))
        cells = "  ".join(f"L{i}: {st.median(v):4.1f} (n={len(v):2d})" for i, v in sorted(by_idx.items()) if i <= 5)
        print(f"  {run.name:22s} {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
