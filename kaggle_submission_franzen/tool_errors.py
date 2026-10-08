"""Classify every python-tool error and guard refusal in a game's request log, with the code that caused it.

    python kaggle_submission_franzen/tool_errors.py data/run_traces/<run>/<game>_p0_requests.jsonl [...]

A tool result is the last message of the request after the call. Errors are grouped by exception type and,
for NameError, by whether the missing name was defined in an EARLIER call (state the model expected to persist
across calls: only functions survive, ordinary variables do not).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ERR = re.compile(r"(\w+(?:Error|Exception|Exit|Refused|Guard\w*)): ?(.{0,140})")


def main(path: Path) -> None:
    kinds: Counter = Counter()
    name_missing: Counter = Counter()
    defined_before = 0
    tool_results = 0
    seen_code: list[str] = []
    examples: dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            msgs = json.loads(line).get("messages") or []
            if not msgs or msgs[-1].get("role") != "tool":
                continue
            tool_results += 1
            text = msgs[-1].get("content") if isinstance(msgs[-1].get("content"), str) else json.dumps(msgs[-1].get("content"))
            call = next((m for m in reversed(msgs[:-1]) if m.get("role") == "assistant" and m.get("tool_calls")), None)
            code = ""
            if call:
                try:
                    code = json.loads(call["tool_calls"][0]["function"]["arguments"]).get("code", "")
                except Exception:
                    code = ""
            if "Traceback" in text or "Error" in text or "refused" in text.lower():
                m = None
                for m in ERR.finditer(text.replace("\\n", "\n")):
                    pass
                kind = m.group(1) if m else "other"
                kinds[kind] += 1
                examples.setdefault(kind, (m.group(2) if m else text[:140]).strip())
                if kind == "NameError":
                    nm = re.search(r"name '(\w+)' is not defined", text)
                    if nm:
                        name_missing[nm.group(1)] += 1
                        if any(re.search(rf"^\s*{nm.group(1)}\s*=", c, re.M) for c in seen_code):
                            defined_before += 1
            seen_code.append(code)
    total = sum(kinds.values())
    print(f"{path.name.split('_p0')[0]}: {tool_results} tool results, {total} errors ({100 * total / max(1, tool_results):.0f}%)")
    for k, v in kinds.most_common(10):
        print(f"   {v:>3}  {k}: {examples[k][:110]}")
    if name_missing:
        print(f"   NameError names: {dict(name_missing.most_common(8))}; defined as a variable in an earlier call: {defined_before}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
