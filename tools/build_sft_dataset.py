"""Build a rejection-sampled SFT corpus from Corvid/Duck run transcripts. No GPU, nothing uploaded.

Usage:
    python tools/build_sft_dataset.py data/run_traces/bench110_v2 --out data/sft_bench110_v1.jsonl
    python tools/build_sft_dataset.py RUN [RUN ...] --holdout data/run_traces/baseline3x_v23 --stats-only

What a sample is. Every analyzer call in a published run is logged in `transcripts/<game>_p<k>.txt`:
the system prompt, the user prompt, and for each model response its reasoning, any assistant
text, the exact Python it ran and what came back, closed by an ANALYZER STATUS block that records
how many history messages the harness carried forward. One call becomes one sample:

    [system] + [carried history, trimmed as the harness trims it] + [user prompt + board image]
    + [this call's assistant / tool messages]

with the loss on this call's assistant messages that made a tool call. History is replayed call by
call with the harness's OWN trimming code, lifted out of the generated tool_agent.py by AST (the
same approach as tools/test_level_memory.py), so the reconstruction cannot drift from the harness.

What is kept (the rejection sampling). Only calls inside a level segment that ENDED in a completed
level: the call's next action M satisfies previous_completion < M <= completion. Play after a
game-run's last completion never produced a level and is dropped.

What is held out. Every game id that appears in a --holdout run is excluded (default: the public 25
via baseline3x_v23), so the offline benchmark stays a clean test.

Known approximations, recorded per sample and in the stats:
  * tool messages reached the model as JSON (`_render_tool_payload`); transcripts log a readable
    rendering, so they are rebuilt as {"tool": "python", "returncode": 0, "stdout": ...} or an
    `error` payload. They are context only -- never a loss target.
  * the board image is stored as a 64x64 hex grid (`image_board`), rendered at train time with the
    harness's ARC_COLOR_MAP at MULTIMODAL_UPSCALE=4. Pass --embed-images to store PNG data URLs.
  * runs made with `history-compaction` on (bench110_v2 is one) saw a pinned digest after the
    system prompt; samples are rebuilt in the current, compaction-off format.
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
AGENT = REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference" / "inference" / "agent"
TOOL_AGENT = AGENT / "tool_agent.py"
VISION = AGENT / "vision_context.py"

HEADER = re.compile(r"^--- analysis_step=(\d+) \| action=(\d+) \| [^\n]*? ---$", re.M)
SECTION = re.compile(
    r"^\[(SYSTEM PROMPT|USER PROMPT|MODEL RESPONSE META|THINKING|ASSISTANT|"
    r"TOOL CALL: [^\]\n]+|TOOL RESULT: [^\]\n]+|ANALYZER STATUS)\]$",
    re.M,
)
CODE_PARAM = re.compile(r"<parameter=code>\n?(.*)\n</parameter>", re.S)
TOOL_ID = re.compile(r'"id":\s*"([^"]+)"')
IMAGE_SUFFIX = "\n\nCurrent grid image:"
UPSCALE = 4


# ----------------------------------------------------------------------------------------------
# Harness pieces, lifted by AST so trimming is the harness's own code, not a re-implementation.
# ----------------------------------------------------------------------------------------------
def load_harness() -> tuple[type, dict]:
    tree = ast.parse(TOOL_AGENT.read_text(encoding="utf-8"))
    module_body: list[ast.stmt] = []
    methods: list[ast.stmt] = []
    want_funcs = {"_estimate_tokens", "_request_tool_choice"}
    want_consts = {"_PYTHON_TOOL_DESCRIPTION"}
    want_methods = {"_estimate_request_input_tokens", "_drop_oldest_history_block",
                    "_drop_until_first_user_message", "_trim_messages_for_context"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want_funcs:
            module_body.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in want_consts
                                                  for t in node.targets):
            module_body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "ToolAgent":
            methods.extend(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in want_methods)
    missing = want_methods - {m.name for m in methods}
    if missing:
        raise SystemExit(f"tool_agent.py is missing {sorted(missing)}; regenerate corvid-source")
    stub = ast.ClassDef(name="Trimmer", bases=[], keywords=[], body=methods, decorator_list=[], type_params=[])
    module = ast.Module(body=[*module_body, stub], type_ignores=[])
    ast.fix_missing_locations(module)
    ns: dict = {"json": json, "Any": Any}
    exec(compile(module, str(TOOL_AGENT), "exec"), ns)  # noqa: S102
    return ns["Trimmer"], ns


def load_color_map() -> dict[int, tuple[int, int, int]]:
    tree = ast.parse(VISION.read_text(encoding="utf-8"))
    for node in tree.body:
        target = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == "ARC_COLOR_MAP":
            return ast.literal_eval(node.value)
    raise SystemExit("ARC_COLOR_MAP not found in vision_context.py")


def board_hex(board: list[list[int]]) -> list[str]:
    return ["".join(format(int(v) & 0xF, "x") for v in row) for row in board]


def png_data_url(hex_rows: list[str], colors: dict) -> str:
    from PIL import Image  # only needed for --embed-images and exact image costing

    rows, cols = len(hex_rows), max(len(r) for r in hex_rows)
    image = Image.new("RGB", (cols, rows), colors[0])
    px = image.load()
    for r, row in enumerate(hex_rows):
        for c, ch in enumerate(row):
            px[c, r] = colors.get(int(ch, 16), colors[0])
    image = image.resize((cols * UPSCALE, rows * UPSCALE), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# ----------------------------------------------------------------------------------------------
# Transcript parsing
# ----------------------------------------------------------------------------------------------
def parse_calls(text: str) -> list[dict]:
    heads = list(HEADER.finditer(text))
    calls = []
    for i, head in enumerate(heads):
        body = text[head.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        marks = list(SECTION.finditer(body))
        sections = [(m.group(1), body[m.end(): marks[j + 1].start() if j + 1 < len(marks) else len(body)].strip("\n"))
                    for j, m in enumerate(marks)]
        calls.append({"step": int(head.group(1)), "action": int(head.group(2)), "sections": sections})
    return calls


def tool_payload(display: str) -> str:
    """Rebuild what `_render_tool_payload` sent, from the transcript's readable rendering."""
    stripped = display.strip()
    if stripped.startswith("{"):
        try:
            json.loads(stripped)
            return stripped
        except json.JSONDecodeError:
            pass
    first = stripped.splitlines()[0] if stripped else ""
    if first.startswith(("Traceback", "Python syntax error", "python requires")) or re.match(r"^\w*Error\b", first):
        return json.dumps({"tool": "python", "error": display}, indent=2)
    return json.dumps({"tool": "python", "returncode": 0, "stdout": display + "\n"}, indent=2)


def assemble(call: dict, stats: Counter) -> dict | None:
    """Turn one call's sections into system/user text plus the ordered messages it appended."""
    system = user = None
    status = ""
    out: list[dict] = []
    current: dict | None = None
    pending_ids: list[str] = []

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        if current.get("tool_calls") or current.get("content") or current.get("reasoning_content"):
            if not current.get("tool_calls"):
                current.pop("tool_calls", None)
                current.setdefault("content", None)
            out.append(current)
            out.extend(current.pop("_tool_msgs", []))
        current = None

    for label, content in call["sections"]:
        if label == "SYSTEM PROMPT":
            system = content
        elif label == "USER PROMPT":
            if user is None:
                user = content
            else:
                flush()
                out.append({"role": "user", "content": content})
        elif label == "MODEL RESPONSE META":
            flush()
            current = {"role": "assistant", "content": None, "reasoning_content": "", "tool_calls": [], "_tool_msgs": []}
            pending_ids = TOOL_ID.findall(content)
        elif label == "THINKING" and current is not None:
            current["reasoning_content"] = content
        elif label == "ASSISTANT" and current is not None:
            current["content"] = content
        elif label.startswith("TOOL CALL:") and current is not None:
            match = CODE_PARAM.search(content)
            if not match:
                stats["tool calls without parsable code"] += 1
                continue
            call_id = pending_ids.pop(0) if pending_ids else f"call_{call['step']}_{len(current['tool_calls'])}"
            current["tool_calls"].append({"id": call_id, "type": "function",
                                          "function": {"name": "python",
                                                       "arguments": json.dumps({"code": match.group(1)})}})
        elif label.startswith("TOOL RESULT:") and current is not None and current["tool_calls"]:
            current["_tool_msgs"].append({"role": "tool", "tool_call_id": current["tool_calls"][-1]["id"],
                                          "content": tool_payload(content)})
        elif label == "ANALYZER STATUS":
            status = content
    flush()
    if system is None or user is None:
        stats["calls missing system or user prompt"] += 1
        return None
    kept = re.search(r"^history_messages: (\d+)$", status, re.M)
    return {"system": system, "user": user, "messages": out, "status": status,
            "error": status.startswith(("request_error:", "error:")) or not status,
            "history_n": int(kept.group(1)) if kept else None}


# ----------------------------------------------------------------------------------------------
# Events: boards and level segments
# ----------------------------------------------------------------------------------------------
def read_events(path: Path) -> tuple[dict[int, list[str]], list[int]]:
    boards: dict[int, list[str]] = {}
    completions: list[int] = []
    for line in path.open(encoding="utf-8", errors="replace"):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if kind == "initial" and isinstance(event.get("board"), list):
            boards[0] = board_hex(event["board"])
        elif kind == "action" and event.get("action_num") is not None:
            n = int(event["action_num"])
            if isinstance(event.get("board"), list):
                boards[n] = board_hex(event["board"])
            if event.get("level_completed") or event.get("run_complete"):
                if not completions or completions[-1] != n:
                    completions.append(n)
    return boards, completions


def segment_for(action: int, completions: list[int]) -> tuple[int, int] | None:
    """(level index, segment length) if the call's next action lies in a level that was completed."""
    previous = 0
    for index, done in enumerate(completions, start=1):
        if previous < action <= done:
            return index, done - previous
        previous = done
    return None


def board_before(action: int, boards: dict[int, list[str]]) -> list[str] | None:
    for n in range(action - 1, -1, -1):
        if n in boards:
            return boards[n]
    return None


# ----------------------------------------------------------------------------------------------
def harness_context() -> dict:
    """Everything the replay needs from the harness, loaded once."""
    Trimmer, ns = load_harness()
    colors = load_color_map()
    tools = [{"type": "function", "function": {
        "name": "python", "description": ns["_PYTHON_TOOL_DESCRIPTION"],
        "parameters": {"type": "object", "properties": {"code": {
            "type": "string",
            "description": "Python code to run. The snippet is ephemeral and is not saved across tool calls."}},
            "required": ["code"]}}}]
    try:
        png_data_url(["0" * 64] * 64, colors)
        exact_images = True
    except ImportError:
        exact_images = False
    return {"Trimmer": Trimmer, "colors": colors, "tools": tools, "exact_images": exact_images}


def replay(transcript_text: str, boards: dict[int, list[str]], completions: list[int], ctx: dict, stats: Counter):
    """Yield every call of one game-run with the context the harness actually sent at its first request.

    History is carried call to call exactly as tool_agent does it: trimmed with the harness's own
    `_trim_messages_for_context` before the call, and replaced afterwards by the last
    `history_messages` entries the ANALYZER STATUS recorded (unchanged when the call errored).
    """
    trimmer = ctx["Trimmer"]()
    trimmer._context_budget_tokens = 31744  # context-truth off: every source run used 31,744
    stand_in_url = "data:image/png;base64," + "A" * 2000
    history: list[dict] = []
    # Board behind each user turn, keyed by object identity. Kept OFF the message dicts: the trim
    # estimator serialises every key, so storing it inline would change what gets trimmed. History
    # holds the same dict objects the harness code passes around, so identity is stable while live.
    boards_by_message: dict[int, list[str] | None] = {}
    for call in parse_calls(transcript_text):
        stats["calls parsed"] += 1
        parsed = assemble(call, stats)
        if parsed is None:
            continue
        hex_rows = board_before(call["action"], boards)
        if hex_rows is None:
            stats["calls without a board"] += 1
        image_url = png_data_url(hex_rows, ctx["colors"]) if (hex_rows and ctx["exact_images"]) else stand_in_url
        user_for_trim = {"role": "user", "content": [
            {"type": "text", "text": parsed["user"] + IMAGE_SUFFIX},
            {"type": "image_url", "image_url": {"url": image_url}}]}
        boards_by_message[id(user_for_trim)] = hex_rows
        system_msg = {"role": "system", "content": parsed["system"]}
        trimmed = trimmer._trim_messages_for_context([system_msg, *history, user_for_trim],
                                                     tools=ctx["tools"], preserve_recent=1)
        carried = trimmed[1:-1]
        call_list = [*carried, user_for_trim, *parsed["messages"]]
        yield {"call": call, "parsed": parsed, "system_msg": system_msg, "carried": carried,
               "user_for_trim": user_for_trim, "hex_rows": hex_rows, "trimmer": trimmer,
               "boards": boards_by_message, "segment": segment_for(call["action"], completions)}
        if parsed["error"]:
            stats["calls ending in an error (history kept)"] += 1
        else:
            n = parsed["history_n"]
            history = trimmer._drop_until_first_user_message(call_list[-n:] if n else [])


def build(runs: list[Path], holdout: set[str], out: Path | None, embed: bool, stats_only: bool) -> None:
    ctx = harness_context()
    colors, tools, exact_images = ctx["colors"], ctx["tools"], ctx["exact_images"]

    stats: Counter = Counter()
    games_used: Counter = Counter()
    handle = None if stats_only or out is None else out.open("w", encoding="utf-8", newline="\n")
    try:
        for run in runs:
            events_by_stem = {p.name.removesuffix("_events.jsonl"): p for p in run.rglob("*_events.jsonl")}
            for transcript in sorted(run.rglob("transcripts/*.txt")):
                stem = transcript.stem
                game, _, pass_tag = stem.rpartition("_p")
                if game in holdout:
                    stats["game-runs excluded (holdout)"] += 1
                    continue
                events = events_by_stem.get(stem)
                if events is None:
                    stats["game-runs without events"] += 1
                    continue
                boards, completions = read_events(events)
                stats["game-runs"] += 1
                stats["levels completed"] += len(completions)
                for item in replay(transcript.read_text(encoding="utf-8", errors="replace"),
                                   boards, completions, ctx, stats):
                    call, parsed, hex_rows, segment = item["call"], item["parsed"], item["hex_rows"], item["segment"]
                    system_msg, carried = item["system_msg"], item["carried"]
                    targets = [i for i, m in enumerate(parsed["messages"]) if m["role"] == "assistant" and m.get("tool_calls")]
                    if parsed["error"] or segment is None or not targets or hex_rows is None:
                        stats["calls rejected"] += 1
                        continue

                    def stored(message: dict, board: list[str] | None) -> dict:
                        """Every image turn in one form: a hex board, or a PNG data URL with --embed-images."""
                        if message["role"] != "user" or not isinstance(message["content"], list):
                            return message
                        parts = [p for p in message["content"] if p.get("type") == "text"]
                        if board is None:
                            stats["carried image turns without a board"] += 1
                        elif embed:
                            parts.append({"type": "image_url", "image_url": {"url": png_data_url(board, colors)}})
                        else:
                            parts.append({"type": "image_board", "image_board": board, "upscale": UPSCALE})
                        return {"role": "user", "content": parts}

                    boards = item["boards"]
                    carried_out = [stored(m, boards.get(id(m))) for m in carried]
                    messages = [system_msg, *carried_out, stored(item["user_for_trim"], hex_rows), *parsed["messages"]]
                    offset = 2 + len(carried)
                    loss = [offset + i for i in targets]
                    target_chars = sum(len(messages[i].get("reasoning_content") or "") + len(messages[i].get("content") or "")
                                       + sum(len(t["function"]["arguments"]) for t in messages[i]["tool_calls"])
                                       for i in loss)
                    # Images cost the model ~64 tokens each (256x256 px, patch 16, 2x2 merge), not their
                    # storage size, so count text by characters and images by that constant.
                    images = sum(1 for m in messages if m["role"] == "user" and isinstance(m["content"], list))
                    text_only = [{**m, "content": [p for p in m["content"] if p.get("type") == "text"]}
                                 if m["role"] == "user" and isinstance(m["content"], list) else m for m in messages]
                    prompt_chars = len(json.dumps(text_only, ensure_ascii=False)) - target_chars
                    stats["samples"] += 1
                    stats["loss targets"] += len(loss)
                    stats["image turns"] += images
                    stats["approx target tokens"] += target_chars // 4
                    stats["approx context tokens"] += prompt_chars // 4 + 64 * images
                    games_used[game] += 1
                    if handle:
                        handle.write(json.dumps({
                            "id": f"{run.name}/{stem}/s{call['step']}_a{call['action']}",
                            "run": run.name, "game": game, "pass": int(pass_tag or 0),
                            "level": segment[0], "segment_actions": segment[1],
                            "analysis_step": call["step"], "action": call["action"],
                            "messages": messages, "loss_message_indices": loss, "tools": tools,
                            "notes": {"tool_messages": "rebuilt from transcript rendering",
                                      "image_costing": "exact" if exact_images else "stand-in"},
                        }, ensure_ascii=False) + "\n")
    finally:
        if handle:
            handle.close()

    print(f"=== SFT corpus from {', '.join(r.name for r in runs)}")
    for key in ("game-runs", "game-runs excluded (holdout)", "game-runs without events", "levels completed",
                "calls parsed", "calls rejected", "calls ending in an error (history kept)",
                "calls without a board", "calls missing system or user prompt", "tool calls without parsable code",
                "carried image turns without a board", "samples", "loss targets", "image turns",
                "approx context tokens", "approx target tokens"):
        if stats[key] or key in ("samples", "loss targets"):
            print(f"  {key:<42} {stats[key]:>12,}")
    print("  (token counts: text chars/4 + 64 per image -- an estimate until the Qwen tokenizer counts them)")
    if stats["samples"]:
        print(f"  {'mean context tokens / sample':<42} {stats['approx context tokens'] // stats['samples']:>12,}")
        print(f"  {'mean target tokens / sample':<42} {stats['approx target tokens'] // stats['samples']:>12,}")
    print(f"  games contributing                         {len(games_used):>12}")
    print(f"  image costing in trim replay               {'exact PNG' if exact_images else 'stand-in (PIL missing)'}")
    if handle:
        print(f"  wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--holdout", nargs="*", type=Path, default=[REPO / "data" / "run_traces" / "baseline3x_v23"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--embed-images", action="store_true")
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()
    holdout = {p.name.removesuffix("_events.jsonl").rpartition("_p")[0]
               for run in args.holdout for p in run.rglob("*_events.jsonl")}
    if args.holdout and not holdout:
        raise SystemExit(f"holdout runs {args.holdout} contain no events -- refusing to build without a holdout")
    print(f"holdout: {len(holdout)} game ids from {[p.name for p in args.holdout]}")
    build(args.runs, holdout, args.out, args.embed_images, args.stats_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
