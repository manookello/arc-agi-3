"""What would a halt-on-dead-action gate actually buy? Measured, before building it.

Run: `python tools/calibrate_prediction_gate.py [RUN_DIR ...]`

40.7% of `corvid_rebrand_control`'s actions were dead -- they returned the game
to an interior state it had already been in. That is the one offline metric with
a real leaderboard correlation (r = -0.797), so it is where a new arm should
aim. But "dead actions exist" does not tell you a gate would help. Two things
decide that, and both are in `intermediate_states.pkl` already:

  * **Composition.** A dead action that changed nothing at all is catchable by a
    trivial post-action check. One that moved the board back to a state seen
    twenty actions ago needs the visited-set the harness already holds. They call
    for different mechanisms, so the split matters.
  * **Clustering.** Halting only pays if dead actions come in runs. If every dead
    action is an isolated singleton, stopping after the first one saves nothing
    -- there is no second one to skip. `recoverable` below is the honest upper
    bound: the actions that follow a dead action inside the same dead run.

This spends no GPU and no tokens. It is the replay-calibration step that
`batching`, `output-cap` and `context-window` each skipped, and all three shipped
a mechanism that moved exactly as designed while the score did not follow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

from dead_action_rate import _Unpickler, interior_key  # noqa: E402

BORDER = 3
DEFAULT_RUNS = ["corvid_rebrand_control", "ctxwindow_v1", "batching_v1", "outputcap_v1"]


def analyse(run_dir: Path) -> dict | None:
    bench, pkl = run_dir / "benchmark.json", run_dir / "intermediate_states.pkl"
    if not bench.is_file() or not pkl.is_file():
        return None
    runs = json.loads(bench.read_text(encoding="utf-8"))["game_runs"]
    with pkl.open("rb") as handle:
        states = _Unpickler(handle).load()

    total = dead = no_change = revisit = recoverable = 0
    runs_of_dead: list[int] = []

    for state_list, _run in zip(states, runs):
        keys = [interior_key(s.raw.frame[-1], BORDER) for s in state_list]
        if len(keys) < 2:
            continue
        seen = {keys[0]}
        streak = 0
        for i in range(1, len(keys)):
            key, previous = keys[i], keys[i - 1]
            total += 1
            if key in seen:
                dead += 1
                if key == previous:
                    no_change += 1
                else:
                    revisit += 1
                streak += 1
                # Every dead action after the first in a run is one a gate that
                # stopped at the first could have spent elsewhere.
                if streak > 1:
                    recoverable += 1
            else:
                if streak:
                    runs_of_dead.append(streak)
                streak = 0
            seen.add(key)
        if streak:
            runs_of_dead.append(streak)

    if not total:
        return None
    longest = max(runs_of_dead) if runs_of_dead else 0

    # Halting costs a turn's worth of batch, and the run is turn-bound, so
    # firing on every dead action risks the batching_v1 failure in reverse:
    # fewer actions per turn on a fixed turn budget is fewer actions. Sweep the
    # patience threshold instead -- how many consecutive dead actions to
    # tolerate before stopping the batch -- and read off what each buys.
    sweep = []
    for patience in (1, 2, 3, 5, 8, 13, 21):
        recovered = sum(max(0, n - patience) for n in runs_of_dead)
        # Fires under the SHIPPED state machine, which resets its streak counter
        # after halting -- so a long dead run trips the gate repeatedly rather
        # than once. Counting "runs longer than patience" instead would have
        # under-reported the control by more than 2x (66 vs 148), and the number
        # that matters is the one the code will actually produce.
        fires = sum(n // (patience + 1) for n in runs_of_dead)
        sweep.append(
            {
                "patience": patience,
                "recovered": recovered,
                "recovered_pct": 100 * recovered / total,
                "fires": fires,
                "per_fire": (recovered / fires) if fires else 0.0,
            }
        )

    return {
        "sweep": sweep,
        "name": run_dir.name,
        "actions": total,
        "dead": dead,
        "dead_rate": 100 * dead / total,
        "no_change": no_change,
        "revisit": revisit,
        "recoverable": recoverable,
        "recoverable_pct": 100 * recoverable / total,
        "dead_runs": len(runs_of_dead),
        "mean_run": (sum(runs_of_dead) / len(runs_of_dead)) if runs_of_dead else 0.0,
        "longest_run": longest,
    }


def main(argv: list[str]) -> int:
    targets = [Path(a) for a in argv[1:]] or [
        REPO / "data" / "run_archive" / name for name in DEFAULT_RUNS
    ]
    results = [r for r in (analyse(t) for t in targets) if r]
    if not results:
        print("no runs with both benchmark.json and intermediate_states.pkl")
        return 1

    for r in results:
        print(f"\n=== {r['name']} ===")
        print(f"  actions                     {r['actions']:>6}")
        print(f"  dead                        {r['dead']:>6}   {r['dead_rate']:.1f}%")
        print(f"    of which changed nothing  {r['no_change']:>6}   "
              f"{100 * r['no_change'] / r['dead']:.1f}% of dead")
        print(f"    of which revisited older  {r['revisit']:>6}   "
              f"{100 * r['revisit'] / r['dead']:.1f}% of dead")
        print(f"  dead runs                   {r['dead_runs']:>6}   "
              f"mean {r['mean_run']:.2f}, longest {r['longest_run']}")
        print(f"  RECOVERABLE by halting      {r['recoverable']:>6}   "
              f"{r['recoverable_pct']:.1f}% of all actions")
        print(f"    {'patience':>9}{'recovered':>11}{'% actions':>11}"
              f"{'halts':>8}{'actions/halt':>14}")
        for s in r["sweep"]:
            print(f"    {s['patience']:>9}{s['recovered']:>11}{s['recovered_pct']:>10.1f}%"
                  f"{s['fires']:>8}{s['per_fire']:>14.1f}")

    print("\n" + "=" * 68)
    print(f"{'run':<26}{'actions':>9}{'dead%':>8}{'no-chg%':>9}{'recover%':>10}")
    print("-" * 68)
    for r in results:
        print(f"{r['name']:<26}{r['actions']:>9}{r['dead_rate']:>8.1f}"
              f"{100 * r['no_change'] / r['dead']:>9.1f}{r['recoverable_pct']:>10.1f}")
    print("\nrecover% is the ceiling on a halt-on-dead gate: the share of all")
    print("actions that came after another dead action in the same dead run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
