"""Do the stuck games ever find the control scheme, or press a dead key forever?

Run: `python tools/modality_check.py [RUN_DIR]`

`stuck_profile.py` shows scoring games average 51% ACTION6 over 18 distinct click
spots while zero-scoring games average 15% over 6 -- and four of the zeros
(m0r0, ka59, tr87, g50t) never pressed ACTION6 once. That is suggestive and not
enough: re86 scores 18.31 with zero clicks, so some games really are directional.

The question that separates them is whether the actions the agent DID use ever
moved the board. Pressing ACTION1 sixty-eight times and changing nothing is not a
hard game, it is the wrong modality never abandoned. So this pairs each action
with the frame it produced and reports, per action kind, how often it changed the
interior board.

Needs intermediate_states.pkl, which pairs 1:1 with history.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from dead_action_rate import _Unpickler, interior_key  # noqa: E402

BORDER = 3


def main(argv: list[str]) -> int:
    run_dir = Path(argv[1]) if len(argv) > 1 else REPO / "data" / "run_archive" / "mtpspec_v1"
    runs = json.loads((run_dir / "benchmark.json").read_text(encoding="utf-8"))["game_runs"]
    with (run_dir / "intermediate_states.pkl").open("rb") as fh:
        states = _Unpickler(fh).load()

    print(f"=== {run_dir.name}: did the actions we used ever move the board? ===\n")
    print(f"{'game':7}{'score':>7}{'acts':>6}  per-action-kind  effective% (n)")
    print("-" * 92)

    summary = []
    for run, state_list in zip(runs, states):
        hist = run.get("history") or []
        keys = [interior_key(s.raw.frame[-1], BORDER) for s in state_list]
        if not hist or len(keys) < 2:
            continue
        # keys[0] is the start; action i produced keys[i+1].
        per = defaultdict(lambda: [0, 0])  # kind -> [effective, total]
        for i, h in enumerate(hist):
            if i + 1 >= len(keys):
                break
            kind = (h.get("action") or {}).get("id", "?")
            per[kind][1] += 1
            if keys[i + 1] != keys[i]:
                per[kind][0] += 1
        if not per:
            continue
        total_eff = sum(v[0] for v in per.values())
        total_n = sum(v[1] for v in per.values())
        cells = "  ".join(
            f"{k.replace('ACTION', 'A')}:{100 * v[0] / v[1]:3.0f}%({v[1]})"
            for k, v in sorted(per.items(), key=lambda kv: -kv[1][1])
        )
        score = run.get("final_score") or 0.0
        print(f"{run['game_id'].split('-')[0]:7}{score:>7.2f}{total_n:>6}  {cells}")
        summary.append((score, 100 * total_eff / total_n, total_n))

    zeros = [s for s in summary if s[0] == 0]
    scored = [s for s in summary if s[0] > 0]
    print("\n--- overall share of actions that moved the interior board ---")
    for label, grp in (("scored 0", zeros), ("scored > 0", scored)):
        if grp:
            print(f"  {label:11} n={len(grp):2}  effective {sum(x[1] for x in grp) / len(grp):5.1f}%"
                  f"   actions {sum(x[2] for x in grp) / len(grp):5.0f}")
    print("\nA kind with a low effective% and a high count is a dead key the agent kept pressing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
