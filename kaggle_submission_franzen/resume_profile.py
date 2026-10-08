"""How much of a game's context is resume openers: the harness yields after LOCAL_ANALYZER_YIELD_TOKENS
generated tokens without an action and re-sends a full opener (text + board images) to resume the turn.

    python kaggle_submission_franzen/resume_profile.py data/run_traces/<run>/<game>_p0_requests.jsonl [...]

A request whose last message is a user message is either a new turn's opener (request_index_within_turn
== 1) or a resumption inside the same turn (> 1). Image tokens are 402 per board image at upscale 10
(the harness's own estimate); text tokens use the harness's ~3.3 chars/token calibration.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

IMAGE_TOKENS = 402
CHARS_PER_TOKEN = 3.3


def parts(msg: dict) -> tuple[int, int]:
    content = msg.get("content")
    if isinstance(content, str):
        return len(content), 0
    chars = images = 0
    for p in content or []:
        if isinstance(p, dict):
            if p.get("type") == "text":
                chars += len(p.get("text", ""))
            elif p.get("type") in ("image_url", "image"):
                images += 1
    return chars, images


def main(path: Path) -> None:
    kinds: Counter = Counter()
    tokens: Counter = Counter()
    final_history = None
    resumes_in_last_request = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            msgs = row.get("messages") or []
            if not msgs:
                continue
            last = msgs[-1]
            idx = int(row.get("request_index_within_turn") or 1)
            if last.get("role") == "user":
                kind = "opener" if idx == 1 else "resume"
            else:
                kind = last.get("role") or "?"
            chars, images = parts(last)
            kinds[kind] += 1
            tokens[kind] += int(chars / CHARS_PER_TOKEN) + images * IMAGE_TOKENS
            final_history = msgs
    # composition of the context actually sent in the game's last request
    comp: Counter = Counter()
    for m in final_history or []:
        chars, images = parts(m)
        role = m.get("role")
        comp[role] += int(chars / CHARS_PER_TOKEN) + images * IMAGE_TOKENS
        rc = m.get("reasoning_content") or m.get("reasoning") or ""
        if isinstance(rc, str):
            comp["assistant_reasoning"] += int(len(rc) / CHARS_PER_TOKEN)
        if role == "user":
            comp["user_images"] += images * IMAGE_TOKENS
    total = sum(v for k, v in comp.items() if k != "user_images")
    print(path.name.split("_p0")[0])
    for kind in ("opener", "resume", "tool"):
        n = kinds[kind]
        print(f"  {kind:>7}: {n:>4} messages, ~{tokens[kind]:>9,} tokens appended, ~{tokens[kind] // max(1, n):>5,}/message")
    print("  last request context (~tokens): " + ", ".join(f"{k} {v:,} ({100 * v / max(1, total):.0f}%)" for k, v in comp.most_common()))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
