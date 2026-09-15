"""Structural invariants over every sample of an SFT corpus written by tools/build_sft_dataset.py.

Usage: `python tools/check_sft_corpus.py data/sft_bench110_v1.jsonl [--holdout RUN_DIR ...]`

Run it after every build and before any training. tools/test_sft_replay.py proves the history
replay matches what the harness sent; this proves the written file is well-formed and clean:

  * no game from a --holdout run leaked in (default: the public 25 via baseline3x_v23)
  * every sample opens with the system prompt, and every image turn carries a 64x64 board in one
    storage form (no inline image_url unless the corpus was built with --embed-images)
  * every loss target is a tool-calling assistant message AFTER the current image turn, whose
    arguments parse to a non-empty `code` string
  * every tool message answers the tool call that precedes it, and its content is JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--holdout", nargs="*", type=Path, default=[REPO / "data" / "run_traces" / "baseline3x_v23"])
    parser.add_argument("--embedded-images", action="store_true", help="corpus was built with --embed-images")
    parser.add_argument("--split", type=Path, help="v2: JSON of game lists; games under --forbid must not appear")
    parser.add_argument("--forbid", help="which list in --split is forbidden in this corpus (e.g. heldout)")
    args = parser.parse_args()
    holdout = {p.name.removesuffix("_events.jsonl").rpartition("_p")[0]
               for run in args.holdout for p in run.rglob("*_events.jsonl")}
    if args.split or args.forbid:
        if not (args.split and args.forbid):
            raise SystemExit("--split and --forbid go together")
        holdout |= set(json.loads(args.split.read_text(encoding="utf-8"))[args.forbid])

    problems: Counter = Counter()
    examples: dict[str, str] = {}
    stats: Counter = Counter()

    def bad(kind: str, sample_id: str) -> None:
        problems[kind] += 1
        examples.setdefault(kind, sample_id)

    with args.corpus.open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            sid, msgs = s["id"], s["messages"]
            stats["samples"] += 1
            if s["game"] in holdout:
                bad("holdout game leaked", sid)
            if not msgs or msgs[0]["role"] != "system":
                bad("first message is not system", sid)
            image_turns = [i for i, m in enumerate(msgs) if m["role"] == "user" and isinstance(m["content"], list)]
            stats["image turns"] += len(image_turns)
            if not image_turns:
                bad("no image user turn", sid)
                continue
            for i in image_turns:
                parts = msgs[i]["content"]
                if args.embedded_images:
                    if not any(p.get("type") == "image_url" for p in parts):
                        bad("image turn without an embedded image", sid)
                    continue
                if any(p.get("type") == "image_url" for p in parts):
                    bad("inline image_url in a corpus built without --embed-images", sid)
                board = next((p for p in parts if p.get("type") == "image_board"), None)
                if board is None or len(board["image_board"]) != 64 or any(len(r) != 64 for r in board["image_board"]):
                    bad("image turn without a 64x64 board", sid)
            if any(i <= image_turns[-1] for i in s["loss_message_indices"]):
                bad("loss target before the current user turn", sid)
            for i in s["loss_message_indices"]:
                m = msgs[i]
                if m["role"] != "assistant" or not m.get("tool_calls"):
                    bad("loss target is not a tool-calling assistant message", sid)
                    continue
                if not (m.get("reasoning_content") or "").strip():
                    stats["targets without reasoning"] += 1
                for t in m["tool_calls"]:
                    try:
                        code = json.loads(t["function"]["arguments"]).get("code")
                    except json.JSONDecodeError:
                        bad("tool call arguments not JSON", sid)
                        continue
                    if not isinstance(code, str) or not code.strip():
                        bad("tool call code empty", sid)
                    elif "action(" in code:
                        stats["targets calling action()"] += 1
            pending: set[str] = set()
            for m in msgs:
                if m["role"] == "assistant":
                    pending = {t["id"] for t in m.get("tool_calls") or []}
                elif m["role"] == "tool":
                    if m.get("tool_call_id") not in pending:
                        bad("tool message does not answer the preceding assistant call", sid)
                    try:
                        json.loads(m["content"])
                    except json.JSONDecodeError:
                        bad("tool message content not JSON", sid)
            stats["loss targets"] += len(s["loss_message_indices"])
            stats[f"level {min(s['level'], 5)}{'+' if s['level'] >= 5 else ''}"] += 1

    print(f"=== {args.corpus}  (holdout: {len(holdout)} game ids)")
    for key, value in sorted(stats.items()):
        print(f"  {key:<32} {value}")
    if problems:
        print("PROBLEMS:")
        for key, value in problems.items():
            print(f"  {value:>5}  {key}   e.g. {examples[key]}")
        return 1
    print("all structural checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
