"""Where a game's budget actually goes: turns, tokens, and actions per turn.

Score is quadratic in levels reached, levels need actions, and actions come from model turns. So
`actions per game` is the leading indicator for everything else -- and unlike score, it is stable
enough to read off a single run. Two runs of *identical* configuration (stock 2026-08-19 vs the
Corvid rebrand control 2026-08-20) landed at 77 and 91 actions/game while their mean scores differed
by 0.67 with a 90% CI of +/-2.7. Measure the mechanism, not the outcome.

What this exposes, and why each number is here:

  * actions/game          -- the binding constraint. ~80 today; level-1 baselines average ~35 and a
                             7-level game needs 300-500 actions in total.
  * acting turns/game     -- ~21. The model gets that many decisions, then the game clock ends it.
  * batch distribution    -- half of all acting turns emit exactly ONE action. Raising this is free
                             actions: same tokens, same wall time, more play.
  * token percentiles     -- the tail is where the budget dies. p99 is 32-40k and the worst single
                             turn hit 71,316 tokens, roughly 91 minutes of a 132-minute game.
  * zero-action turns     -- pure inspection. Also the failure signature of a max_output cap that
                             truncates a completion before it can emit its tool call.

A "turn" is reconstructed from `benchmark.json`: an ActionRecord carrying `generated_tokens > 0`
starts one, and the zero-token records after it are the rest of that batched call.

Usage:
    python tools/turn_economics.py <run-dir> [<baseline-run-dir>]
"""
from __future__ import annotations

import collections
import json
import re
import statistics
import sys
from pathlib import Path


def load_runs(root: Path) -> list[dict]:
    path = next(root.rglob("benchmark.json"), None)
    if path is None:
        raise SystemExit(f"no benchmark.json under {root}")
    return json.loads(path.read_text(encoding="utf-8"))["game_runs"]


def percentile(values: list[int], pct: float) -> int:
    """Nearest-rank percentile. `values` must already be sorted."""
    if not values:
        return 0
    return values[min(len(values) - 1, int(len(values) * pct / 100))]


def analyse(root: Path) -> dict:
    runs = load_runs(root)
    turn_tokens: list[int] = []
    batches: list[int] = []
    actions = 0
    zero_action_games = 0

    for run in runs:
        history = run.get("history") or []
        actions += len(history)
        if not history:
            zero_action_games += 1
        current = 0
        for record in history:
            generated = record.get("generated_tokens") or 0
            if generated > 0:
                if current:
                    batches.append(current)
                turn_tokens.append(generated)
                current = 1
            else:
                # A record with no tokens of its own is a later action from the same batched call.
                current += 1
        if current:
            batches.append(current)

    turn_tokens.sort()
    games = max(1, len(runs))
    turns = max(1, len(turn_tokens))
    return {
        "games": len(runs),
        "actions": actions,
        "actions_per_game": actions / games,
        "turns": len(turn_tokens),
        "turns_per_game": len(turn_tokens) / games,
        "actions_per_turn": actions / turns,
        "tokens": sum(turn_tokens),
        "tokens_per_turn": sum(turn_tokens) / turns,
        "tokens_per_action": sum(turn_tokens) / max(1, actions),
        "pct": {p: percentile(turn_tokens, p) for p in (50, 75, 90, 95, 99)},
        "max_turn_tokens": turn_tokens[-1] if turn_tokens else 0,
        "single_action_share": 100 * sum(1 for b in batches if b == 1) / max(1, len(batches)),
        "median_batch": statistics.median(batches) if batches else 0,
        "batches": collections.Counter(batches),
        "zero_action_games": zero_action_games,
        "levels": sum(r.get("levels_completed", 0) for r in runs),
        "timeouts": count_timeouts(root),
        **serving_stats(root),
    }


_VLLM = re.compile(
    r"Avg prompt throughput:\s*([0-9.]+) tokens/s.*?"
    r"Avg generation throughput:\s*([0-9.]+) tokens/s.*?"
    r"Prefix cache hit rate:\s*([0-9.]+)%")


def serving_stats(root: Path) -> dict:
    """Prefill:generation ratio and prefix cache hit rate from the vLLM server log.

    These belong in the same report as the turn counts because the GPU can be fully saturated and
    still do almost no useful work. `corvid_bundle_v1` ran 24.7 concurrent requests with zero idle
    time and still halved its play, because a 6% smaller context budget collapsed the prefix cache
    from 36.1% to 21.7% and the compute went into re-prefilling. That is invisible in every other
    metric here until it shows up as lost levels.
    """
    log = next(root.rglob("vllm-openai-server.log"), None)
    if log is None:
        return {}
    prefill = generated = 0.0
    hit_rate = None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _VLLM.search(line)
        if m:
            prefill += float(m.group(1))
            generated += float(m.group(2))
            hit_rate = float(m.group(3))
    if not generated:
        return {}
    return {"prefill_ratio": prefill / generated, "prefix_cache_hit": hit_rate}


def count_timeouts(root: Path) -> int:
    """Analyzer requests that returned nothing. Each one costs a full `analyzer_timeout`."""
    total = 0
    for path in root.rglob("transcripts/*.txt"):
        total += path.read_text(encoding="utf-8", errors="replace").count("request_error:")
    return total


def report(root: Path, label: str) -> dict:
    s = analyse(root)
    print(f"=== {label}  ({root.name}) ===")
    print(f"  actions / game       : {s['actions_per_game']:8.1f}   <- THE BINDING CONSTRAINT")
    print(f"  acting turns / game  : {s['turns_per_game']:8.1f}")
    print(f"  actions / turn       : {s['actions_per_turn']:8.2f}   "
          f"(median batch {s['median_batch']:.0f}, {s['single_action_share']:.0f}% emit exactly 1)")
    print(f"  levels completed     : {s['levels']:8d}   over {s['games']} games")
    print(f"  tokens / turn        : {s['tokens_per_turn']:8.0f}")
    print(f"  tokens / action      : {s['tokens_per_action']:8.0f}")
    pct = s["pct"]
    print(f"  turn-token tail      : p50 {pct[50]:,}  p90 {pct[90]:,}  p99 {pct[99]:,}  "
          f"max {s['max_turn_tokens']:,}")
    print(f"  analyzer timeouts    : {s['timeouts']:8d}   (each costs a full analyzer_timeout)")
    if "prefix_cache_hit" in s:
        print(f"  prefix cache hit     : {s['prefix_cache_hit']:7.1f}%   "
              f"prefill:generated {s['prefill_ratio']:.2f}  <- a drop here silently eats the run")
    if s["zero_action_games"]:
        # A game that spent its whole budget without landing one action is a total loss, and it is
        # invisible in the score line -- it just reads as another zero.
        print(f"  *** {s['zero_action_games']} game(s) executed ZERO actions ***")
    return s


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    current = report(Path(sys.argv[1]), "RUN")
    if len(sys.argv) > 2:
        print()
        base = report(Path(sys.argv[2]), "BASELINE")
        print()
        print("=== verdict (gate 1: did the mechanism move?) ===")
        checks = [
            ("actions/game up", current["actions_per_game"] > base["actions_per_game"],
             f"{base['actions_per_game']:.1f} -> {current['actions_per_game']:.1f}"),
            ("actions/turn up", current["actions_per_turn"] > base["actions_per_turn"],
             f"{base['actions_per_turn']:.2f} -> {current['actions_per_turn']:.2f}"),
            ("turn-token p99 down", current["pct"][99] <= base["pct"][99],
             f"{base['pct'][99]:,} -> {current['pct'][99]:,}"),
            ("no new zero-action games",
             current["zero_action_games"] <= base["zero_action_games"],
             f"{base['zero_action_games']} -> {current['zero_action_games']}"),
        ]
        if "prefix_cache_hit" in current and "prefix_cache_hit" in base:
            checks.append((
                "prefix cache not collapsed",
                current["prefix_cache_hit"] >= base["prefix_cache_hit"] - 3.0,
                f"{base['prefix_cache_hit']:.1f}% -> {current['prefix_cache_hit']:.1f}% "
                f"(prefill:gen {base['prefill_ratio']:.2f} -> {current['prefill_ratio']:.2f})"))
        for name, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<26} {detail}")
        print()
        if all(c[1] for c in checks):
            print("  MECHANISM MOVED -- now gate on levels_completed with tools/paired_compare.py,")
            print("  pooled over 2 runs per arm. This tool cannot tell you the score went up.")
        else:
            print("  MECHANISM DID NOT MOVE -- do not bother scoring it; fix the lever first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
