"""Per-action board facts from a run's intermediate_states.pkl, written small so the pickle can be freed.

    python kaggle_submission_franzen/frame_features.py data/run_traces/<run>

Writes <run>/frame_features.json: for each game-run (aligned with benchmark.json), one entry per action with
  c  1 if the board's interior (3-cell border masked, as tools/dead_action_rate.py) changed
  n  1 if that interior state is new within the current level
  o  1 if the action ended in GAME_OVER
signal_study.py reads it to test frame-based allocation signals. One run at a time: the pickle is ~145 MB.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import dead_action_rate as dar  # noqa: E402

BORDER = 3


def main() -> int:
    run_dir = Path(sys.argv[1])
    with (run_dir / "intermediate_states.pkl").open("rb") as handle:
        states = dar._Unpickler(handle).load()
    out = []
    for state_list in states:
        rows, seen, prev, level = [], set(), None, None
        for k, state in enumerate(state_list):
            raw = getattr(state, "raw", None)
            frame = getattr(raw, "frame", None)
            key = dar.interior_key(frame[-1], BORDER) if frame is not None and len(frame) else None
            lvl = getattr(raw, "levels_completed", None)
            over = "GAME_OVER" in str(getattr(raw, "state", ""))
            if lvl != level:
                seen, level = set(), lvl
            if k > 0:
                rows.append([int(key != prev), int(key not in seen), int(over)])
            seen.add(key)
            prev = key
        out.append(rows)
    del states
    gc.collect()
    (run_dir / "frame_features.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"{run_dir.name}: {len(out)} game-runs, {sum(len(r) for r in out)} actions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
