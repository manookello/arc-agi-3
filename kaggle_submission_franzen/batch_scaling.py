"""How decode throughput scales with batch size, and how close the KV pool gets to full, from serve.log.

    python kaggle_submission_franzen/batch_scaling.py data/run_traces/<run>/serve.log

Answers whether more concurrent streams would buy more generated tokens per second, and whether the
FP8 pool could hold them.
"""
from __future__ import annotations

import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DECODE = re.compile(r"Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+), "
                    r"mamba num: (\d+), mamba usage: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")


def main(path: Path) -> None:
    by_n: dict[int, list[float]] = defaultdict(list)
    usage, mamba, tokens = [], [], []
    retract = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "etract" in line:
            retract += 1
        m = DECODE.search(line)
        if not m:
            continue
        n, full, use, mnum, muse, tps, queue = m.groups()
        by_n[int(n)].append(float(tps))
        usage.append(float(use))
        mamba.append(float(muse))
        tokens.append(int(full))
    print(path.parent.name)
    print("  running  lines  mean tok/s  per-stream")
    for n in sorted(by_n):
        vals = by_n[n]
        if len(vals) >= 20:
            mean = statistics.mean(vals)
            print(f"  {n:>7}  {len(vals):>5}  {mean:>10.1f}  {mean / n:>10.1f}")
    q = statistics.quantiles(usage, n=20)
    print(f"  KV pool usage: median {100 * statistics.median(usage):.0f}%, p90 {100 * q[17]:.0f}%, "
          f"p95 {100 * q[18]:.0f}%, max {100 * max(usage):.0f}%;  >=90% full on {100 * sum(u >= .9 for u in usage) / len(usage):.1f}% of lines")
    print(f"  tokens resident: median {statistics.median(tokens):,.0f}, p95 {sorted(tokens)[int(.95 * len(tokens))]:,}")
    print(f"  mamba slot usage: median {100 * statistics.median(mamba):.0f}%, max {100 * max(mamba):.0f}%;  'retract' lines: {retract}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
