"""KV pool and mamba-slot usage over a run, from SGLang 'Decode batch' lines in serve.log.

    python kaggle_submission_franzen/pool_usage.py data/run_traces/<run>/serve.log

The first 5% of samples (warm-up) are dropped. Lever `longhist` was sized on this: the rerun profile ran the pool
62-64% full (p90 83%) with 8.2-8.6 of 10 streams running on average.
"""
import re
import statistics as st
import sys

pat = re.compile(r"#running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+), mamba num: (\d+), "
                 r"mamba usage: ([\d.]+), accept len: ([\d.]+).*gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
rows = []
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = pat.search(line)
    if m:
        rows.append(tuple(float(x) for x in m.groups()))
print(f"{len(rows)} decode samples")
cut = len(rows) // 20  # drop the warm-up 5%
body = rows[cut:]
for i, name in ((0, "running"), (2, "kv usage"), (4, "mamba usage"), (5, "accept len"), (6, "tok/s")):
    v = sorted(r[i] for r in body)
    q = lambda p: v[int(p * (len(v) - 1))]
    print(f"{name:12s} mean {st.mean(v):8.3f}  p10 {q(.1):8.3f}  p50 {q(.5):8.3f}  p90 {q(.9):8.3f}  max {v[-1]:8.3f}")
print("share of samples with kv usage > 0.9:", f"{sum(r[2] > 0.9 for r in body) / len(body):.1%}")
print("share with running < 10:", f"{sum(r[0] < 10 for r in body) / len(body):.1%}")
