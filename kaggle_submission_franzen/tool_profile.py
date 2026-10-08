"""Where a game's tokens go, from its <game>_p0_requests.jsonl (save_request_logs=True in Save & Run).

    python kaggle_submission_franzen/tool_profile.py data/run_traces/<run>/<game>_p0_requests.jsonl [...]

Each request carries the whole retained conversation, so its LAST message is the newest thing the harness
appended: a tool result (the outcome of the model's previous python call) or a user opener. That lets every
tool result be classified once, by streaming, without holding the 100 MB file in memory.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

CLASSES = [
    ("exception", re.compile(r"Traceback \(most recent call last\)|^\w*Error: |Exception: ", re.M)),
    ("timeout", re.compile(r"timed out|TimeoutError|time limit", re.I)),
    ("guard_stop", re.compile(r"stale[- _]state|no-op guard|NoOpGuard|KnownDeath|terminal[- ]state|refused", re.I)),
    ("truncated", re.compile(r"truncated|\[\.\.\..*omitted|characters omitted", re.I)),
]


def text_of(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def profile(path: Path) -> dict:
    kinds: Counter = Counter()
    errors: Counter = Counter()
    n_req = n_tool = acted = 0
    tool_chars = 0
    examples: dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            n_req += 1
            row = json.loads(line)
            msgs = row.get("messages") or []
            if not msgs:
                continue
            last = msgs[-1]
            kinds[last.get("role")] += 1
            if last.get("role") != "tool":
                continue
            n_tool += 1
            text = text_of(last)
            tool_chars += len(text)
            if re.search(r"executed['\"]?:\s*True|Executed \d+ action|action\(\[", text):
                acted += 1
            for name, pat in CLASSES:
                if pat.search(text):
                    errors[name] += 1
                    examples.setdefault(name, text[:300].replace("\n", " | "))
            m = re.search(r"^(\w+(?:Error|Exception)): (.{0,80})", text, re.M)
            if m:
                errors["err:" + m.group(1)] += 1
    return {"requests": n_req, "last_message_roles": dict(kinds), "tool_results": n_tool,
            "tool_results_mentioning_actions": acted, "mean_tool_chars": round(tool_chars / max(1, n_tool)),
            "classes": dict(errors.most_common(14)), "examples": examples}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        res = profile(Path(arg))
        print(Path(arg).name)
        for k, v in res.items():
            if k != "examples":
                print(f"  {k}: {v}")
        for k, v in res["examples"].items():
            print(f"  e.g. {k}: {v}")
