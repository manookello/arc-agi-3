"""Where the generated tokens go, from one run's AGENTFIX_TIMING lines (stdout.log).

    python kaggle_submission_sheet/token_budget.py <run_dir>

The GPU is decode-bound (~250 tok/s aggregate whatever the concurrency), so generated tokens are the
currency that buys analysis steps. Splits them by: analyze() calls that executed an action vs not;
reply length bands; prompt vs reply per request.
"""
from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path


def kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def main() -> int:
    run = Path(sys.argv[1])
    lines = (run / "stdout.log").read_text(encoding="utf-8", errors="replace").splitlines()
    turns = [kv(ln) for ln in lines if ln.startswith("AGENTFIX_TIMING analyze ")]
    chats = [kv(ln) for ln in lines if ln.startswith("AGENTFIX_TIMING chat ") and "ctok" in ln]
    ctok = lambda r: int(r.get("ctok", "0")) if r.get("ctok", "0").isdigit() else 0
    ptok = lambda r: int(r.get("ptok", "0")) if r.get("ptok", "0").isdigit() else 0
    acted = [t for t in turns if t.get("executed") == "True"]
    idle = [t for t in turns if t.get("executed") != "True"]
    total = sum(ctok(t) for t in turns)
    print(f"analyze() calls {len(turns)}: executed an action {len(acted)} ({100 * len(acted) / len(turns):.0f}%), "
          f"did not {len(idle)}")
    print(f"generated tokens {total:,}: in acting calls {100 * sum(ctok(t) for t in acted) / total:.0f}%, "
          f"in calls that did not act {100 * sum(ctok(t) for t in idle) / total:.0f}%")
    print(f"  per acting call: median {st.median([ctok(t) for t in acted]):.0f} tokens; per non-acting call: "
          f"median {st.median([ctok(t) for t in idle]):.0f}")
    replies = sorted(ctok(c) for c in chats)
    tot = sum(replies)
    for cut in (2000, 4000, 8000):
        over = [r for r in replies if r > cut]
        print(f"replies > {cut:5d} tokens: {len(over):4d} of {len(replies)} requests, carrying {100 * sum(over) / tot:3.0f}% "
              f"of all generated tokens (a cap at {cut} would save {100 * sum(r - cut for r in over) / tot:3.0f}%)")
    prompts = [ptok(c) for c in chats]
    print(f"prompt tokens per request median {st.median(prompts):,.0f}; prompt:reply ratio {sum(prompts) / tot:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
