"""What happens in analyze() calls that end without an action?

    python kaggle_submission_sheet/idle_turns.py <run_dir> [<run_dir> ...]

Counts, over non-acting calls: no tool call at all (thinking/text only), a tool call whose result raised an
error, a sandbox timeout, truncated tool output, a byte-identical re-run of a snippet already run on this
game, and how the call ended (the 60 s yield vs "no action captured").
"""
from __future__ import annotations

import glob
import json
import re
import sys
from collections import Counter

CALL_RX = re.compile(r"\[TOOL CALL: python\]\n(.*?)(?=\n\[[A-Z]|\Z)", re.S)
RESULT_RX = re.compile(r"\[TOOL RESULT: python\]\n(.*?)(?=\n\[[A-Z]|\Z)", re.S)


def main() -> int:
    for run in sys.argv[1:]:
        c = Counter()
        for path in glob.glob(f"{run}/artifacts/*_events.jsonl"):
            seen = set()
            for line in open(path, encoding="utf-8"):
                e = json.loads(line)
                if e.get("type") != "analysis":
                    continue
                text = e.get("transcript", "")
                calls = CALL_RX.findall(text)
                keys = [hash(re.sub(r"\s+", " ", code.strip())) for code in calls]
                if "Step executed." in text:
                    c["acting calls"] += 1
                    seen.update(keys)
                    continue
                c["idle calls"] += 1
                results = RESULT_RX.findall(text)
                if not calls:
                    c["idle: no tool call (thinking/text only)"] += 1
                if any("Traceback" in r or '"error"' in r[:300] or "Error:" in r[:600] for r in results):
                    c["idle: a tool call raised an error"] += 1
                if any("timed out" in r.lower()[:400] for r in results):
                    c["idle: sandbox timeout"] += 1
                if any("truncated" in r.lower() for r in results):
                    c["idle: tool output truncated"] += 1
                if any(k in seen for k in keys):
                    c["idle: re-ran an identical snippet"] += 1
                seen.update(keys)
                if "Yielded control to solver: turn_time_budget" in text:
                    c["idle: ended by the 60 s yield"] += 1
                if "No action(...) call was captured" in text:
                    c["idle: ended with no action captured"] += 1
        idle = c["idle calls"] or 1
        print(f"== {run}")
        for k, v in c.most_common():
            share = f" ({100 * v / idle:.0f}% of idle calls)" if k.startswith("idle:") else ""
            print(f"  {k:42s} {v:5d}{share}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
