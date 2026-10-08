"""Replay a real game's evictions through Franzen's trimmer with and without the `compact` lever.

    python kaggle_submission_franzen/compaction_replay.py data/run_traces/<run>/<game>_p0_requests.jsonl [...]

For every eviction in the request log (the message count falls between requests i-1 and i), the list the
trimmer saw is rebuilt as request i-1's messages plus the messages request i appended after the last one they
share. Both trims run on the REAL ToolAgent from the Franzen-patched tree that _local_validate.py leaves in
_validate_scratch (run the validator first), with the notebook's context settings.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE / "_validate_scratch" / "franzen-baseline" / "kaggle" / "share" / "src"
ENV = {"LOCAL_ANALYZER_CONTEXT_WINDOW": str(128 * 1024), "LOCAL_ANALYZER_MAX_OUTPUT": str(12 * 1024),
       "ARC3_CONTEXT_DRAIN_TOKENS": str(58 * 1024), "ARC3_HISTORY_ASSISTANT_TURNS": "150",
       "ARC3_HISTORY_TURN_DRAIN": "30", "ARC3_HISTORY_DRAIN_COALESCE": "1", "ARC3_MEMORY_SECTIONS": "off",
       "MULTIMODAL_CONTEXT": "current_grid", "MULTIMODAL_UPSCALE": "10", "LOCAL_ANALYZER_MODEL_ID": "flashnext",
       "LOCAL_ANALYZER_PROVIDER": "vllm", "LOCAL_ANALYZER_BASE_URL": "http://127.0.0.1:8001/v1"}


def load_compaction():
    spec = importlib.util.spec_from_file_location("compaction_replay_mod", HERE / "levers" / "compaction.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def counts(msgs: list[dict]) -> dict:
    return {"msgs": len(msgs), "tool_results": sum(m.get("role") == "tool" for m in msgs),
            "with_reasoning": sum(m.get("role") == "assistant" and bool(m.get("reasoning_content")) for m in msgs)}


def main(path: Path) -> None:
    os.environ.update(ENV)
    for repo in sorted(TREE.iterdir(), reverse=True):
        for cand in (repo / "src", repo):
            if cand.is_dir():
                sys.path.insert(0, str(cand))
    import inference.agent.tool_agent as ta

    comp = load_compaction()
    agent = ta.ToolAgent(dispatch_index=0)
    prev = None
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            msgs = json.loads(line).get("messages") or []
            if prev is not None and len(msgs) < len(prev):
                last = prev[-1]
                j = max((k for k, m in enumerate(msgs) if m == last), default=None)
                if j is not None:
                    before = prev + msgs[j + 1:]
                    plain = ta.ToolAgent._trim_messages_for_context(agent, before, tools=None, preserve_recent=1)
                    compacted, _ = comp.compact(before)
                    packed = ta.ToolAgent._trim_messages_for_context(agent, compacted, tools=None, preserve_recent=1,
                                                                     force_drain=True)
                    rows.append((counts(before), counts(plain), counts(packed),
                                 agent._estimate_request_input_tokens(plain, tools=None),
                                 agent._estimate_request_input_tokens(packed, tools=None)))
            prev = msgs
    print(path.name.split("_p0")[0], f"{len(rows)} evictions replayed")
    print("  before trim        | plain trim keeps            | compacted trim keeps")
    for b, p, c, tp, tc in rows:
        print(f"  {b['msgs']:>3} msgs {b['tool_results']:>3} tools | {p['msgs']:>3} msgs {p['tool_results']:>3} tools ~{tp // 1000:>3}K"
              f" | {c['msgs']:>3} msgs {c['tool_results']:>3} tools ~{tc // 1000:>3}K ({c['with_reasoning']} with reasoning)")
    if rows:
        tp = sum(r[1]["tool_results"] for r in rows)
        tc = sum(r[2]["tool_results"] for r in rows)
        print(f"  tool results kept after evictions: plain {tp}, compacted {tc} (x{tc / max(1, tp):.2f})")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
