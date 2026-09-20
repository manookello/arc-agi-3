"""Is the SFT builder's history replay what the harness actually sent? Checked against ground truth.

Run: `python tools/test_sft_replay.py [RUN_DIR]` (default data/run_traces/baseline3x_v23). No GPU.

Every Duck-derived run writes `prompts/<game>_p<k>.log`, a snapshot of the LAST request of the LAST
analyzer call: its analysis step, action, request index within the turn, and every message in the
window. tools/build_sft_dataset.py never reads those snapshots -- it rebuilds context from
transcripts alone. So replaying each game-run up to that exact request and comparing is an
independent test of the reconstruction the corpus depends on.

Use a run made with `history-compaction` OFF (baseline3x_v23 is). A compaction-on run pinned a
digest the builder deliberately does not reproduce, so it would fail here by design.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_sft_dataset as sft  # noqa: E402

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else sft.REPO / "data" / "run_traces" / "baseline3x_v23"
MSG_START = re.compile(r"^\[(SYSTEM|USER|ASSISTANT|TOOL RESULT: [^\]]+)\]$", re.M)
SUB = re.compile(r"^\[(REASONING|ASSISTANT TOOL CALL: [^\]]+)\]$", re.M)


def snapshot(path: Path) -> dict | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    head = {k: int(v) for k, v in re.findall(r"^(analysis_step|action|request_index_within_turn): (\d+)$", text, re.M)}
    start, end = text.find("[MODEL INPUT]"), text.find("[TURN TRANSCRIPT SO FAR]")
    if start < 0 or len(head) < 3:
        return None
    body = text[start + len("[MODEL INPUT]"): end if end > 0 else len(text)]
    marks = list(MSG_START.finditer(body))
    messages = []
    for i, m in enumerate(marks):
        chunk = body[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(body)]
        role = m.group(1)
        entry = {"role": "tool" if role.startswith("TOOL RESULT") else role.lower(),
                 "tool_call_id": role.split(": ", 1)[1] if role.startswith("TOOL RESULT") else None,
                 "reasoning": None, "tool_call_ids": re.findall(r"^id: (\S+)$", chunk, re.M)}
        subs = list(SUB.finditer(chunk))
        for j, s in enumerate(subs):
            if s.group(1) == "REASONING":
                entry["reasoning"] = chunk[s.end(): subs[j + 1].start() if j + 1 < len(subs) else len(chunk)].strip()
        messages.append(entry)
    return {**head, "messages": messages}


def rebuilt_request(item: dict, request_index: int) -> list[dict]:
    """Messages the harness sent at `request_index` of this call: responses before it, then trimmed."""
    responses, seen = [], 0
    for message in item["parsed"]["messages"]:
        if message["role"] == "assistant":
            seen += 1
            if seen >= request_index:
                break
        responses.append(message)
    window = [item["system_msg"], *item["carried"], item["user_for_trim"], *responses]
    return item["trimmer"]._trim_messages_for_context(window, tools=CTX["tools"])


def shape(messages: list[dict]) -> list[tuple]:
    return [(m["role"], m.get("tool_call_id")) for m in messages]


CTX = sft.harness_context()
stats: Counter = Counter()
failures: list[str] = []
events_by_stem = {p.name.removesuffix("_events.jsonl"): p for p in RUN.rglob("*_events.jsonl")}
for log in sorted(RUN.rglob("prompts/*.log")):
    snap = snapshot(log)
    transcript = next(RUN.rglob(f"transcripts/{log.stem}.txt"), None)
    if snap is None or transcript is None or log.stem not in events_by_stem:
        stats["skipped (no snapshot/transcript/events)"] += 1
        continue
    boards, completions, last_action = sft.read_events(events_by_stem[log.stem])
    target = None
    for item in sft.replay(transcript.read_text(encoding="utf-8", errors="replace"), boards, completions, CTX,
                           Counter(), last_action):
        if item["call"]["step"] == snap["analysis_step"] and item["call"]["action"] == snap["action"]:
            target = item  # the last matching call is the one the snapshot was written from
    if target is None:
        stats["snapshot call not found in transcript"] += 1
        failures.append(f"{log.stem}: no call step={snap['analysis_step']} action={snap['action']}")
        continue
    stats["game-runs compared"] += 1
    ours = rebuilt_request(target, snap["request_index_within_turn"])
    theirs = snap["messages"]
    if shape(ours) == [(m["role"], m["tool_call_id"]) for m in theirs]:
        stats["message sequence identical"] += 1
    else:
        failures.append(f"{log.stem}: ours {len(ours)} msgs {[r for r, _ in shape(ours)][:6]}... "
                        f"vs snapshot {len(theirs)} {[m['role'] for m in theirs][:6]}...")
    ours_reasoning = [m.get("reasoning_content") for m in ours if m["role"] == "assistant"]
    theirs_reasoning = [m["reasoning"] for m in theirs if m["role"] == "assistant"]
    stats["assistant messages compared"] += min(len(ours_reasoning), len(theirs_reasoning))
    stats["assistant reasoning identical"] += sum((a or "").strip() == (b or "").strip()
                                                 for a, b in zip(ours_reasoning, theirs_reasoning))
    ours_ids = [t["id"] for m in ours if m["role"] == "assistant" for t in m.get("tool_calls") or []]
    theirs_ids = [i for m in theirs if m["role"] == "assistant" for i in m["tool_call_ids"]]
    stats["tool-call ids identical (game-runs)"] += ours_ids == theirs_ids

compared = stats["game-runs compared"] or 1
print(f"=== replay fidelity on {RUN.name}")
for key, value in stats.items():
    print(f"  {key:<42} {value}")
seq = stats["message sequence identical"] / compared
rea = stats["assistant reasoning identical"] / max(1, stats["assistant messages compared"])
ids = stats["tool-call ids identical (game-runs)"] / compared
print(f"  SEQUENCE MATCH {seq:.1%} | REASONING MATCH {rea:.1%} | TOOL-CALL ID MATCH {ids:.1%}")
for line in failures[:8]:
    print("   mismatch:", line)
ok = seq >= 0.9 and rea >= 0.95 and ids >= 0.9
print("PASS" if ok else "FAIL -- the corpus context does not match what the harness sent")
sys.exit(0 if ok else 1)
