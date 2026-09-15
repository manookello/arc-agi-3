"""What did the model's responses LOOK like? Tool-call format, finish reasons and reasoning length, per run.

Usage: `python tools/response_format_stats.py RUN_DIR [RUN_DIR ...]`

Why this exists. A fine-tuned adapter can lose levels in two ways that a score cannot tell apart: it can
play worse, or it can emit responses the harness cannot use -- tool calls written as text, replies cut
off at the length limit, turns that end with no tool call at all. Every analyzer response logs a
`[MODEL RESPONSE META]` block in `transcripts/*.txt`:

    finish_reason: tool_calls | stop | length
    tool_call_count: N
    content_chars / reasoning_chars
    tool_call_markup_in_text: yes|no        <- the model wrote <tool_call> as plain text
    tool_calls_recovered_from_markup: yes|no

and every analyzer call ends with an ANALYZER STATUS whose `message:` says whether an action was
captured. This reads both, for any Duck-derived run, at no GPU cost.
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import Counter
from pathlib import Path

META = re.compile(r"^\[MODEL RESPONSE META\]\n(.*?)(?=^\[[A-Z][A-Z _:]+\]$|\Z)", re.M | re.S)
STATUS = re.compile(r"^\[ANALYZER STATUS\]\n(.*?)(?=^\[[A-Z][A-Z _:]+\]$|^--- analysis_step|\Z)", re.M | re.S)


def field(block: str, name: str) -> str | None:
    match = re.search(rf"^{name}: (.*)$", block, re.M)
    return match.group(1).strip() if match else None


def pct(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else 0


def measure(run: Path) -> None:
    finish, tools, markup, recovered, message = Counter(), Counter(), Counter(), Counter(), Counter()
    reasoning, content = [], []
    transcripts = sorted(run.rglob("transcripts/*.txt"))
    for transcript in transcripts:
        text = transcript.read_text(encoding="utf-8", errors="replace")
        for block in META.findall(text):
            finish[field(block, "finish_reason") or "?"] += 1
            count = int(field(block, "tool_call_count") or 0)
            tools["0" if count == 0 else "1" if count == 1 else "2+"] += 1
            markup[field(block, "tool_call_markup_in_text") or "?"] += 1
            recovered[field(block, "tool_calls_recovered_from_markup") or "?"] += 1
            reasoning.append(int(field(block, "reasoning_chars") or 0))
            content.append(int(field(block, "content_chars") or 0))
        for block in STATUS.findall(text):
            msg = field(block, "message")
            if msg:
                message["action captured" if msg.startswith("Step executed")
                        else "yielded" if msg.startswith("Yielded") else "no action captured"
                        if msg.startswith("No action") else "error/other"] += 1

    responses = sum(finish.values())
    calls = sum(message.values())
    print(f"=== {run.name}: {len(transcripts)} transcripts, {responses:,} model responses, {calls:,} analyzer calls")
    if not responses:
        return

    def share(counter: Counter, total: int) -> str:
        return ", ".join(f"{k} {v / total:.1%}" for k, v in counter.most_common())

    print(f"  finish_reason          {share(finish, responses)}")
    print(f"  tool calls / response  {share(tools, responses)}")
    print(f"  markup written as text {markup['yes'] / responses:.2%}  | recovered from markup {recovered['yes'] / responses:.2%}")
    print(f"  reasoning chars        median {int(statistics.median(reasoning)):,} | p90 {pct(reasoning, .9):,} | "
          f"mean {int(statistics.mean(reasoning)):,}")
    print(f"  content chars          median {int(statistics.median(content)):,} | p90 {pct(content, .9):,}")
    print(f"  responses per call     {responses / max(1, calls):.2f}")
    if calls:
        print(f"  analyzer call outcome  {share(message, calls)}")


def main() -> int:
    for run in map(Path, sys.argv[1:]):
        measure(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
