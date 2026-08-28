"""Score a Kaggle run output directory on the metrics that have actually predicted the LB.

Four times now an offline improvement has failed to reach the leaderboard, every time because the
decision leaned on offline mean score. This scorer exists so every run gets the same treatment and
so the gates are the ones with evidence behind them:

  * tokens/action  -- predicted the A3B swap failure (658->1236) and the Qwen3.8 one (738->2135)
  * dead-action rate -- ranked 4 runs like the LB 5/5, where mean score managed 1/5
  * per-game non-zero count -- the 6 tier-C games are the real headroom
  * tier-A regression -- 7 games that were stable across models, so a drop there is real

Offline MEAN SCORE is reported but deliberately labelled untrustworthy. Do not gate on it.

Usage:
    python tools/score_run.py <run-output-dir> [<baseline-run-dir>]
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

# Tiers derived from the 2026-08-16 (Qwen3.6) vs 2026-08-17 (Qwen3.8) single-pass runs.
# TIER_B flipped zero<->non-zero between them, which is what exposed the 1-pass benchmark as a
# coin flip; they only become usable at n_passes>=4.
TIER_A_STABLE = {"lp85", "r11l", "re86", "sb26", "su15", "tu93", "vc33"}
TIER_B_FLIPPED = {"ar25", "cd82", "cn04", "ft09", "ka59", "lf52",
                  "ls20", "s5i5", "sc25", "sp80", "tn36", "wa30"}
TIER_C_DEAD = {"bp35", "dc22", "g50t", "m0r0", "sk48", "tr87"}

ENV_FILES = Path(__file__).resolve().parent.parent / "data" / "environment_files"

NUM = re.compile(r'"action_num":\s*(\d+)')
# The JSON form only. The system prompt is embedded in EVERY event and refers to
# last_action_result['board_changed'], which would massively inflate a naive count.
BC = re.compile(r'"board_changed":\s*(true|false)')
GAME_LINE = re.compile(
    r"\s*(\w{4})-\w+:\s*score=([\d.]+),\s*levels=([\d.]+)/(\d+),\s*actions=(\d+),\s*tokens=(\d+)")


def parse_summary(root: Path) -> dict:
    """Kaggle's own numbers from summary.txt -- authoritative, unlike anything we recompute."""
    path = next(root.rglob("summary.txt"), None)
    if path is None:
        raise SystemExit(f"no summary.txt under {root}")
    text = path.read_text(encoding="utf-8", errors="replace")

    def scalar(label, cast=float):
        m = re.search(rf"{label}:\s*([\d.]+)", text)
        return cast(m.group(1)) if m else None

    games = {m.group(1): {"score": float(m.group(2)), "levels": float(m.group(3)),
                          "of": int(m.group(4)), "actions": int(m.group(5)),
                          "tokens": int(m.group(6))}
             for m in (GAME_LINE.match(l) for l in text.splitlines()) if m}
    return {
        "mean_score": scalar("mean score"),
        "median_score": scalar("median score"),
        "total_actions": scalar("total actions", int),
        "total_tokens": scalar("total tokens", int),
        "games": games,
    }


def dead_actions(root: Path) -> tuple[int, int]:
    """(executed actions, dead actions) deduped by action_num across all transcripts.

    Transcripts re-send conversation history, so the same action appears many times. Deduping by
    action_num is what makes the count correct -- verified by `selfcheck` below.
    """
    total = dead = 0
    for f in sorted(root.rglob("*_events.jsonl")):
        text = f.read_text(encoding="utf-8", errors="replace")
        nums = [(m.start(), int(m.group(1))) for m in NUM.finditer(text)]
        seen: dict[int, bool] = {}
        for m in BC.finditer(text):
            prior = [n for pos, n in nums if pos < m.start()]
            if prior:
                seen[prior[-1]] = m.group(1) == "false"
        total += len(seen)
        dead += sum(1 for v in seen.values() if v)
    return total, dead


@lru_cache(maxsize=1)
def level_counts() -> dict[str, int]:
    """{game prefix: number of levels}, read from the bundled environment metadata."""
    counts = {}
    for path in ENV_FILES.rglob("metadata.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        baselines = data.get("baseline_actions") or []
        if baselines:
            counts[data["game_id"].split("-")[0]] = len(baselines)
    return counts


def score_ceiling(levels_done: float, total_levels: int) -> float:
    """The most a game can score having completed ``levels_done`` of ``total_levels``.

    From ``arc_agi.scorecard.EnvironmentScoreCalculator.to_score``: per-level score is weighted by the
    1-indexed level number and divided by the sum of all weights, then capped at
    ``max_weights / total_weights * 100`` where ``max_weights`` counts only levels that scored.
    Completing a level in *fewer* than baseline actions therefore earns nothing extra -- the cap eats
    it -- so this ceiling is the score of a game that completed k levels at or under baseline pace:

        100 * k(k+1) / (L(L+1))
    """
    k = int(levels_done)
    if total_levels <= 0 or k <= 0:
        return 0.0
    return 100.0 * k * (k + 1) / (total_levels * (total_levels + 1))


def cap_efficiency(games: dict) -> tuple[float, float, list[tuple[str, float, float, float]]]:
    """Split the score we did not get into 'never reached the level' and 'reached it wastefully'.

    Every previous analysis in this repo conflated the two, which is why 'improve efficiency' and
    'go deeper' were never costed against each other. Returns (achieved, ceiling, per-game rows).
    """
    levels = level_counts()
    rows = []
    achieved = ceiling = 0.0
    for name, value in sorted(games.items()):
        total_levels = levels.get(name.split("-")[0])
        if total_levels is None:
            continue
        cap = score_ceiling(value["levels"], total_levels)
        achieved += value["score"]
        ceiling += cap
        rows.append((name, value["score"], cap, (value["score"] / cap) if cap > 0 else 0.0))
    return achieved, ceiling, rows


def report(root: Path, label: str) -> dict:
    s = parse_summary(root)
    acts, dead = dead_actions(root)
    games = s["games"]
    nonzero = {g for g, v in games.items() if v["score"] > 0}

    print(f"=== {label}  ({root.name}) ===")
    # A scorer whose action count disagrees with summary.txt is simply wrong; say so loudly
    # rather than printing a confident number.
    ok = acts == s["total_actions"]
    print(f"  selfcheck: deduped {acts} actions vs summary.txt {s['total_actions']}  "
          f"{'OK' if ok else '*** MISMATCH - dead-action rate NOT trustworthy ***'}")

    tpa = s["total_tokens"] / max(1, s["total_actions"])
    print(f"  tokens/action        : {tpa:8.0f}   (Qwen3.6 ref 738, Qwen3.8 uncapped 2135)")
    print(f"  dead-action rate     : {100*dead/max(1,acts):8.1f}%  ({dead}/{acts})")
    print(f"  games scoring > 0    : {len(nonzero):5d}/{len(games)}   (target 25/25)")
    for name, tier in (("A stable ", TIER_A_STABLE), ("B flipped", TIER_B_FLIPPED),
                       ("C dead   ", TIER_C_DEAD)):
        hit = sorted(tier & nonzero)
        print(f"    tier {name}: {len(hit)}/{len(tier)}  {hit}")
    print(f"  mean score           : {s['mean_score']:8.2f}   <- UNTRUSTWORTHY, wrong 4/4 vs LB")
    print(f"  median score         : {s['median_score']:8.2f}")

    achieved, ceiling, rows = cap_efficiency(games)
    if rows:
        # Two different failures, priced separately. "Depth" is what we forfeited by never reaching a
        # level at all; "overspend" is what we forfeited on levels we did reach, by taking more than
        # baseline actions to get there. Only the second is fixable without playing better.
        levels = level_counts()
        perfect = sum(score_ceiling(levels[n.split("-")[0]], levels[n.split("-")[0]])
                      for n, _, _, _ in rows)
        print(f"  cap efficiency       : {100*achieved/max(1e-9, ceiling):7.1f}%  "
              f"({achieved:.1f} of {ceiling:.1f} reachable at the depth we got to)")
        print(f"    lost to overspend  : {ceiling - achieved:8.1f} pts  "
              f"(levels we completed, but above baseline pace)")
        print(f"    lost to depth      : {perfect - ceiling:8.1f} pts  "
              f"(levels we never reached; {perfect:.0f} = all levels of all games)")
        worst = sorted((r for r in rows if r[2] > 0), key=lambda r: r[3])[:6]
        if worst:
            print("    worst cap efficiency:")
            for name, got, cap, ratio in worst:
                print(f"      {name:<16} {got:6.2f} / {cap:6.2f}  = {100*ratio:5.1f}%")

    return {"tpa": tpa, "dead_rate": 100 * dead / max(1, acts), "nonzero": nonzero,
            "games": games, "selfcheck": ok,
            "cap_efficiency": achieved / ceiling if ceiling > 0 else 0.0}


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cur = report(Path(sys.argv[1]), "RUN")
    if len(sys.argv) > 2:
        print()
        base = report(Path(sys.argv[2]), "BASELINE")
        print()
        print("=== verdict vs baseline (gates with evidence) ===")
        checks = [
            ("tokens/action lower", cur["tpa"] < base["tpa"], f"{base['tpa']:.0f} -> {cur['tpa']:.0f}"),
            ("dead-action rate not worse", cur["dead_rate"] <= base["dead_rate"] + 0.5,
             f"{base['dead_rate']:.1f}% -> {cur['dead_rate']:.1f}%"),
            ("no tier-A regression", not (TIER_A_STABLE & base["nonzero"]) - cur["nonzero"],
             f"lost {sorted((TIER_A_STABLE & base['nonzero']) - cur['nonzero'])}"),
            ("non-zero count not lower", len(cur["nonzero"]) >= len(base["nonzero"]),
             f"{len(base['nonzero'])} -> {len(cur['nonzero'])}"),
        ]
        for name, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<28} {detail}")
        print()
        print("  SHIP" if all(c[1] for c in checks) else "  DO NOT SHIP -- a gate failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
