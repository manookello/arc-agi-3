"""How full a game's context runs and how often it is evicted, from <game>_p0_requests.jsonl.

    python kaggle_submission_franzen/context_trace.py data/run_traces/<run>/<game>_p0_requests.jsonl [...]

An eviction shows as the message count falling between consecutive requests. Context size is estimated
the harness's way: ~3.3 chars/token for text and reasoning, 402 tokens per board image.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

IMAGE_TOKENS = 402
CHARS_PER_TOKEN = 3.3


def size(msgs: list[dict]) -> int:
    total = 0
    for m in msgs:
        content = m.get("content")
        if isinstance(content, str):
            total += len(content) / CHARS_PER_TOKEN
        else:
            for p in content or []:
                if isinstance(p, dict):
                    if p.get("type") == "text":
                        total += len(p.get("text", "")) / CHARS_PER_TOKEN
                    elif p.get("type") in ("image_url", "image"):
                        total += IMAGE_TOKENS
        rc = m.get("reasoning_content") or m.get("reasoning") or ""
        if isinstance(rc, str):
            total += len(rc) / CHARS_PER_TOKEN
        for tc in m.get("tool_calls") or []:
            total += len(json.dumps(tc)) / CHARS_PER_TOKEN
    return int(total)


def main(path: Path) -> None:
    sizes, evictions, prev_n = [], [], None
    steps = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            msgs = row.get("messages") or []
            steps.add(row.get("analysis_step"))
            s = size(msgs)
            if prev_n is not None and len(msgs) < prev_n:
                evictions.append((len(sizes), sizes[-1], s))
            sizes.append(s)
            prev_n = len(msgs)
    print(path.name.split("_p0")[0], f"requests {len(sizes)}, analysis steps {len(steps)}")
    print(f"  context ~tokens: median {statistics.median(sizes):,.0f}, p90 {sorted(sizes)[int(.9 * len(sizes))]:,}, max {max(sizes):,}")
    print(f"  evictions: {len(evictions)} -> " + ", ".join(f"req {i}: {a // 1000}K->{b // 1000}K" for i, a, b in evictions[:8]))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
