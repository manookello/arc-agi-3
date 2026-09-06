"""Find community games whose metadata baselines disagree with the engine's level count.

`corvid.game_api` sets number_of_levels from the live env (`observation_space.win_levels`)
but takes base_actions_per_level from metadata.json. `corvid.game.start_game` then asserts
the two agree -- and one game that disagrees aborts the entire 110-game run before any of
them play, which is exactly how bench110 v1 died at 381 s.

Our own run_offline_test.py never hit this because it uses len(baseline_actions) as the
level count and never consults the engine.

Run: python kaggle_submission_bench110/check_levels.py [--write]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE / "_stage" / "environment_files"
OUT = HERE / "consistent_games.json"

warnings.filterwarnings("ignore")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write consistent_games.json")
    args = parser.parse_args()

    import arc_agi

    arcade = arc_agi.Arcade(
        operation_mode=arc_agi.OperationMode.OFFLINE,
        environments_dir=str(STAGE),
    )
    envs = arcade.get_environments()
    print(f"environments: {len(envs)}")

    consistent: list[str] = []
    mismatched: list[tuple[str, int, int]] = []
    broken: list[tuple[str, str]] = []

    for i, info in enumerate(envs, 1):
        gid = info.game_id
        base = list(info.baseline_actions or [])
        try:
            env = arcade.make(gid)
            initial = env.observation_space
            win_levels = int(getattr(initial, "win_levels", 0) or 0)
        except Exception as exc:
            broken.append((gid, repr(exc)[:110]))
            continue
        finally:
            try:
                env.close()
            except Exception:
                pass
        if not base or win_levels <= 0:
            mismatched.append((gid, len(base), win_levels))
        elif len(base) != win_levels:
            mismatched.append((gid, len(base), win_levels))
        else:
            consistent.append(gid)
        if i % 50 == 0:
            print(f"  ...{i}/{len(envs)}")

    print()
    print(f"CONSISTENT : {len(consistent)}")
    print(f"MISMATCHED : {len(mismatched)}")
    print(f"BROKEN     : {len(broken)}")
    for gid, nb, wl in mismatched[:12]:
        print(f"   {gid:<20} baselines={nb:<3} win_levels={wl}")
    if len(mismatched) > 12:
        print(f"   ... and {len(mismatched) - 12} more")
    for gid, err in broken[:6]:
        print(f"   BROKEN {gid:<18} {err}")

    print()
    if len(consistent) >= 110:
        print(f"usable pool: {len(consistent)} -- enough for a 110-game rehearsal")
    else:
        print(f"usable pool: {len(consistent)} -- NOT enough for 110; "
              f"shrink BENCH_GAMES or accept a smaller rehearsal")

    if args.write:
        OUT.write_text(
            json.dumps(
                {
                    "schema": "arc3-bench110.consistent-games",
                    "rule": "len(metadata.baseline_actions) == env.observation_space.win_levels",
                    "consistent": sorted(consistent),
                    "mismatched": [
                        {"game_id": g, "baselines": b, "win_levels": w}
                        for g, b, w in sorted(mismatched)
                    ],
                    "broken": [{"game_id": g, "error": e} for g, e in sorted(broken)],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
