"""Serving health of a Franzen-stack run, from its SGLang serve.log.

    python kaggle_submission_franzen/serve_stats.py data/run_traces/<run>/serve.log [...]

Prefix reuse = cached / (cached + new) prompt tokens over every prefill batch (Franzen measured 93.4%).
Decode lines give throughput, running requests, queueing, pool usage and MTP acceptance.
"""
from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

PREFILL = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
DECODE = re.compile(r"Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+).*?"
                    r"accept len: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
POOL = re.compile(r"max_total_num_tokens=(\d+)")


def stats(path: Path) -> dict:
    new = cached = prefills = 0
    decode = []
    pool = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if m := PREFILL.search(line):
            prefills += 1
            new += int(m.group(2))
            cached += int(m.group(3))
        elif m := DECODE.search(line):
            decode.append(tuple(float(g) for g in m.groups()))
        elif pool is None and (m := POOL.search(line)):
            pool = int(m.group(1))
    busy = [d for d in decode if d[0] > 0]
    col = lambda i: [d[i] for d in busy]  # noqa: E731
    return {
        "pool_tokens": pool,
        "prefill_batches": prefills,
        "prompt_tokens_M": round((new + cached) / 1e6, 1),
        "prefix_reuse_pct": round(100 * cached / max(1, new + cached), 2),
        "decode_tok_s_mean": round(statistics.mean(col(4)), 1) if busy else None,
        "running_mean": round(statistics.mean(col(0)), 2) if busy else None,
        "queue_mean": round(statistics.mean(col(5)), 2) if busy else None,
        "pool_usage_mean_pct": round(100 * statistics.mean(col(2)), 1) if busy else None,
        "pool_usage_max_pct": round(100 * max(col(2)), 1) if busy else None,
        "mtp_accept_len_mean": round(statistics.mean(col(3)), 2) if busy else None,
    }


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(Path(arg).parent.name, stats(Path(arg)))
