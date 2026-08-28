"""Score a run by GPU throughput, read off the vLLM server log — the gate for any change
that is meant to buy more actions rather than better actions.

Why this metric. The scored rerun gives each game ~132 min at concurrency 28, so the binding
resource is generated tokens per game, not wall clock and not policy. On the 2026-08-01 8 h
offline run the GPU was spending 25.7 tokens of prompt prefill for every token it generated,
at a 60.2% prefix cache hit rate — over 96% of its work was re-reading context. Any change
aimed at that shows up here, immediately and with thousands of samples, long before it could
be resolved in `benchmark.json` mean score (which was wrong on 3 of 3 comparisons against
leaderboard ground truth — see tools/dead_action_rate.py for the metric that was not).

    reference (v8out, 8 h, 25 games, pre-fix)
      prompt   4129 tok/s     generation  160 tok/s
      prefix cache hit 60.2%  prefill:decode 25.7:1

Read the arms in the SAME shape. Absolute hit rate depends on how long games run and how many
share the GPU, so compare a candidate against a control run of identical shape, never against
the reference above.

Usage:
    python tools/vllm_throughput.py RUN_DIR                  # summarise one run
    python tools/vllm_throughput.py CONTROL_DIR NEW_DIR      # A/B against a control arm

RUN_DIR is a Kaggle run output directory containing `vllm-openai-server.log`. Stdlib only.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

LOG_NAME = "vllm-openai-server.log"

#: vLLM's periodic engine stat line. Fields are matched individually rather than as one
#: rigid pattern so a vLLM version that adds or reorders columns degrades to fewer metrics
#: instead of silently matching nothing.
_FIELDS = {
    "prompt_tok_s": r"Avg prompt throughput:\s*([\d.]+)\s*tokens/s",
    "gen_tok_s": r"Avg generation throughput:\s*([\d.]+)\s*tokens/s",
    "running": r"Running:\s*(\d+)\s*reqs",
    "waiting": r"Waiting:\s*(\d+)\s*reqs",
    "kv_pct": r"GPU KV cache usage:\s*([\d.]+)%",
    "prefix_hit_pct": r"Prefix cache hit rate:\s*([\d.]+)%",
}

#: Gate thresholds, as deltas against the control arm. Sized from the closed form in
#: tool_agent.py: at the shipped low-water mark the amortised re-prefill should fall ~4x,
#: and decode gets whatever that frees. A hit-rate gain with no decode gain means the
#: prefill saved was not on the critical path and the change bought nothing real.
GATE_PREFIX_HIT_PP = 10.0
GATE_GEN_TOK_S_PCT = 50.0


def parse_log(path: Path) -> dict[str, list[float]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    series: dict[str, list[float]] = {}
    for name, pattern in _FIELDS.items():
        values = [float(match) for match in re.findall(pattern, text)]
        if values:
            series[name] = values
    if not series:
        raise SystemExit(f"{path}: no vLLM engine stat lines found (wrong log, or logging off?)")
    return series


def summarise(run_dir: Path) -> dict[str, float]:
    log = run_dir / LOG_NAME
    if not log.is_file():
        raise SystemExit(f"{run_dir}: no {LOG_NAME}")
    series = parse_log(log)
    out: dict[str, float] = {"samples": float(len(next(iter(series.values()))))}
    for name, values in series.items():
        out[name] = statistics.mean(values)
        out[f"{name}_median"] = statistics.median(values)
    if "prompt_tok_s" in out and "gen_tok_s" in out and out["gen_tok_s"] > 0:
        out["prefill_decode_ratio"] = out["prompt_tok_s"] / out["gen_tok_s"]
    return out


def report(label: str, stats: dict[str, float]) -> None:
    print(f"\n{label}  ({int(stats['samples'])} stat lines)")
    rows = [
        ("prompt (prefill) tok/s", "prompt_tok_s", "{:.1f}"),
        ("generation tok/s", "gen_tok_s", "{:.1f}"),
        ("prefill:decode ratio", "prefill_decode_ratio", "{:.1f}"),
        ("prefix cache hit %", "prefix_hit_pct", "{:.1f}"),
        ("GPU KV cache use %", "kv_pct", "{:.1f}"),
        ("running reqs", "running", "{:.1f}"),
        ("waiting reqs", "waiting", "{:.1f}"),
    ]
    for title, key, fmt in rows:
        if key in stats:
            median = f"   (median {stats[key + '_median']:.1f})" if key + "_median" in stats else ""
            print(f"  {title:<24} {fmt.format(stats[key]):>8}{median}")


def compare(control: dict[str, float], candidate: dict[str, float]) -> int:
    print("\n" + "=" * 64)
    print("A/B vs control arm")
    print("=" * 64)

    failures: list[str] = []

    hit_delta = candidate.get("prefix_hit_pct", 0.0) - control.get("prefix_hit_pct", 0.0)
    print(
        f"  prefix cache hit   {control.get('prefix_hit_pct', 0):.1f}% -> "
        f"{candidate.get('prefix_hit_pct', 0):.1f}%   ({hit_delta:+.1f} pp, bar +{GATE_PREFIX_HIT_PP:.0f})"
    )
    if hit_delta < GATE_PREFIX_HIT_PP:
        failures.append("prefix cache hit rate")

    control_gen = control.get("gen_tok_s", 0.0)
    candidate_gen = candidate.get("gen_tok_s", 0.0)
    gen_pct = ((candidate_gen / control_gen) - 1.0) * 100.0 if control_gen else 0.0
    print(
        f"  generation tok/s   {control_gen:.1f} -> {candidate_gen:.1f}   "
        f"({gen_pct:+.1f}%, bar +{GATE_GEN_TOK_S_PCT:.0f}%)"
    )
    if gen_pct < GATE_GEN_TOK_S_PCT:
        failures.append("generation throughput")

    if "prefill_decode_ratio" in control and "prefill_decode_ratio" in candidate:
        print(
            f"  prefill:decode     {control['prefill_decode_ratio']:.1f}:1 -> "
            f"{candidate['prefill_decode_ratio']:.1f}:1   (lower is better)"
        )

    print()
    if failures:
        print(f"FAIL — below bar on: {', '.join(failures)}")
        print("  Decode gain without a hit-rate gain means something other than the trim is")
        print("  binding; a hit-rate gain without a decode gain means the prefill saved was")
        print("  not on the critical path. Read both before tuning the low-water mark.")
        return 1
    print("PASS — the change bought real decode bandwidth.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", type=Path, nargs="+", metavar="RUN_DIR", help="one run, or CONTROL_DIR NEW_DIR")
    args = parser.parse_args()

    if len(args.dirs) > 2:
        parser.error("pass one run directory, or two (control then candidate)")

    stats = [summarise(run_dir) for run_dir in args.dirs]
    labels = ["control", "candidate"] if len(stats) == 2 else ["run"]
    for label, run_dir, run_stats in zip(labels, args.dirs, stats):
        report(f"{label}: {run_dir}", run_stats)

    if len(stats) == 2:
        return compare(stats[0], stats[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
