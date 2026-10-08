"""Franzen-style failure census over a run's analysis transcripts (artifacts/*_events.jsonl): how every model
reply ended, how every analyzer turn ended, and how often the model's thinking shows a given kind of confusion.

    python kaggle_submission_franzen/failure_census.py data/run_traces/<run> [...]

Each `analysis` event carries one analyzer turn's transcript: [MODEL RESPONSE META] blocks (finish_reason,
tool_call_count, content/reasoning chars), [THINKING] blocks and an [ANALYZER STATUS] block (step_executed,
message). Nothing here needs the 100 MB request logs.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

SECTION = re.compile(r"^\[([A-Z0-9 _\-]+)\]\s*$", re.M)
# phrases in the model's thinking that point at a harness-induced problem rather than a game problem
CONFUSION = {
    "world_model": re.compile(r"world model", re.I),
    "tool_format": re.compile(r"tool[- ]call (format|markup)|emit the tool call|format(ting)? error", re.I),
    "refused_guard": re.compile(r"(refus|stale.state|no-op guard|guard (stopped|blocked)|KnownDeath|was not executed)", re.I),
    "truncated_output": re.compile(r"(output (was )?(truncated|cut off)|middle of the output|omitted\])", re.I),
    "exception": re.compile(r"(NameError|TypeError|AttributeError|KeyError|IndexError|ValueError|SyntaxError|Traceback)"),
    "timeout": re.compile(r"(timed out|time limit|30.second)", re.I),
    "budget_bar": re.compile(r"(budget|life|energy|step).{0,12}bar", re.I),
    "undo": re.compile(r"\bUNDO\b"),
    "reset": re.compile(r"\bRESET\b"),
}


def sections(text: str) -> list[tuple[str, str]]:
    parts = SECTION.split(text)
    return [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def census(run: Path) -> dict:
    finish: Counter = Counter()
    turn_end: Counter = Counter()
    confusion: Counter = Counter()
    replies = turns = 0
    reasoning_only_chars = 0
    for path in sorted((run / "artifacts").glob("*_events.jsonl")):
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row.get("type") != "analysis":
                continue
            turns += 1
            for name, body in sections(row.get("transcript") or ""):
                if name == "MODEL RESPONSE META":
                    replies += 1
                    fr = re.search(r"finish_reason: (\S+)", body)
                    calls = re.search(r"tool_call_count: (\d+)", body)
                    rc = re.search(r"reasoning_chars: (\d+)", body)
                    kind = (fr.group(1) if fr else "?") + ("+tool" if calls and int(calls.group(1)) else "")
                    finish[kind] += 1
                    if calls and int(calls.group(1)) == 0 and rc:
                        reasoning_only_chars += int(rc.group(1))
                elif name == "THINKING":
                    for key, pat in CONFUSION.items():
                        if pat.search(body):
                            confusion[key] += 1
                elif name == "ANALYZER STATUS":
                    ex = re.search(r"step_executed: (\w+)", body)
                    msg = re.search(r"message: (.+)", body)
                    turn_end[(ex.group(1) if ex else "?") + " | " + (msg.group(1).strip()[:60] if msg else "?")] += 1
    return {"turns": turns, "replies": replies, "finish": finish, "turn_end": turn_end, "confusion": confusion,
            "reasoning_only_chars": reasoning_only_chars}


def main() -> int:
    for arg in sys.argv[1:]:
        res = census(Path(arg))
        print(f"\n{Path(arg).name}: {res['turns']} analyzer turns, {res['replies']} model replies")
        print("  how replies ended:   " + ", ".join(f"{k} {v} ({100 * v / max(1, res['replies']):.1f}%)"
                                                  for k, v in res["finish"].most_common()))
        print(f"  reasoning-only replies carried ~{res['reasoning_only_chars'] / 3.3 / 1e6:.2f}M tokens of thinking")
        print("  how turns ended:")
        for k, v in res["turn_end"].most_common(8):
            print(f"    {v:>5} ({100 * v / max(1, res['turns']):.1f}%)  {k}")
        print("  thinking blocks mentioning: " + ", ".join(f"{k} {v}" for k, v in res["confusion"].most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
