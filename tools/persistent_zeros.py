"""Which games never score, across every run we have, and why?

Run: `python tools/persistent_zeros.py`

A game that scores 0 in one run may just have flipped; a game that scores 0 in
every run is a standing failure and is where the remaining depth is. The two are
worth completely different work, and the score alone cannot tell them apart.

For each persistent zero this also separates the two ways of scoring nothing:

  * STUCK   -- spent more actions than a competent human needs for level 1 and
               still did not finish it. A comprehension failure.
  * IDLE    -- barely acted at all. The clock went on thinking, not on playing.
               `tr87` once spent its full 7920 s and 136k tokens for 0 actions.

Only the second is addressable by a serving or prompt change; the first needs the
model to actually understand the game.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = REPO / "data" / "run_archive"
RUNS = ["corvid_rebrand_control", "noveltygate_v1", "mtpspec_v1"]
# A game is IDLE if it played fewer actions than this share of the run's mean.
IDLE_SHARE = 0.5


def load(name: str) -> dict | None:
    path = ARCHIVE / name / "benchmark.json"
    if not path.is_file():
        return None
    out = {}
    for r in json.loads(path.read_text(encoding="utf-8"))["game_runs"]:
        acts = r.get("actions_per_level") or []
        base = r.get("base_actions_per_level") or []
        out[r["game_id"].split("-")[0]] = {
            "score": float(r.get("final_score") or 0.0),
            "levels": int(r.get("levels_completed") or 0),
            "actions": sum(acts),
            "secs": float(r.get("final_wallclock_seconds") or 0.0),
            "tokens": int(r.get("final_generated_tokens") or 0),
            "l1_base": base[0] if base else 0,
            "l1_spent": acts[0] if acts else 0,
        }
    return out


def main() -> int:
    runs = {n: load(n) for n in RUNS}
    runs = {n: v for n, v in runs.items() if v}
    if not runs:
        print("no runs found")
        return 1
    games = sorted(set().union(*(set(v) for v in runs.values())))

    print(f"{'game':7}" + "".join(f"{n[:12]:>14}" for n in runs) + "   verdict")
    print("-" * (7 + 14 * len(runs) + 30))

    persistent, flippy = [], []
    for g in games:
        scores = [runs[n].get(g, {}).get("score", 0.0) for n in runs]
        if all(s == 0 for s in scores):
            persistent.append(g)
        elif any(s == 0 for s in scores):
            flippy.append(g)

    for g in games:
        cells = ""
        for n in runs:
            d = runs[n].get(g)
            cells += f"{d['score']:>14.2f}" if d else f"{'-':>14}"
        tag = "PERSISTENT ZERO" if g in persistent else ("flips" if g in flippy else "")
        print(f"{g:7}{cells}   {tag}")

    print(f"\npersistent zeros ({len(persistent)}): {', '.join(persistent)}")
    print(f"flips in and out ({len(flippy)}): {', '.join(flippy)}")

    latest = list(runs)[-1]
    data = runs[latest]
    mean_actions = sum(d["actions"] for d in data.values()) / max(1, len(data))
    print(f"\n=== how the persistent zeros fail, on {latest} "
          f"(mean {mean_actions:.0f} actions/game) ===")
    print(f"{'game':7}{'actions':>9}{'s/action':>10}{'L1 spent':>10}{'L1 human':>10}"
          f"{'ratio':>8}{'tokens':>10}   mode")
    print("-" * 78)
    idle, stuck = [], []
    for g in persistent:
        d = data.get(g)
        if not d:
            continue
        ratio = d["l1_spent"] / d["l1_base"] if d["l1_base"] else 0.0
        spa = d["secs"] / d["actions"] if d["actions"] else 0.0
        mode = "IDLE - never really played" if d["actions"] < mean_actions * IDLE_SHARE \
            else "STUCK - played past the human pace"
        (idle if "IDLE" in mode else stuck).append(g)
        print(f"{g:7}{d['actions']:>9}{spa:>10.1f}{d['l1_spent']:>10}{d['l1_base']:>10}"
              f"{ratio:>8.2f}{d['tokens']:>10}   {mode}")

    print(f"\nIDLE  ({len(idle)}): {', '.join(idle)}")
    print("      addressable by serving/prompt: the clock went on thinking, not playing.")
    print(f"STUCK ({len(stuck)}): {', '.join(stuck)}")
    print("      needs the model to actually understand the game; more actions alone will not do it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
