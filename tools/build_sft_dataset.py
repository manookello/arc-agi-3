"""Build a rejection-sampled SFT corpus from Corvid/Duck run transcripts. No GPU, nothing uploaded.

Usage:
    # v1: community games, public 25 held out
    python tools/build_sft_dataset.py data/run_traces/bench110_v2 --out data/sft_bench110_v1.jsonl
    # v2: public-25 train half only, action-calling targets rebalanced to the base rate
    python tools/build_sft_dataset.py RUN [RUN ...] --split kaggle_sft_data/public25_split.json --games train \
        --holdout --action-share 0.436 --out sft_public25_v2_train.jsonl --stats-out stats.json

What a sample is. Every analyzer call in a published run is logged in `transcripts/<game>_p<k>.txt`:
the system prompt, the user prompt, and for each model response its reasoning, any assistant
text, the exact Python it ran and what came back, closed by an ANALYZER STATUS block that records
how many history messages the harness carried forward. One call becomes one sample:

    [system] + [carried history, trimmed as the harness trims it] + [user prompt + board image]
    + [this call's assistant / tool messages]

with the loss on this call's assistant messages that made a tool call. History is replayed call by
call with the harness's OWN trimming code, lifted out of the generated tool_agent.py by AST (the
same approach as tools/test_level_memory.py), so the reconstruction cannot drift from the harness.
tools/test_sft_replay.py proves it against the runs' own prompt snapshots.

What is kept (the rejection sampling). Only calls inside a level segment that ENDED in a completed
level: the call's next action M satisfies previous_completion < M <= completion.

Which games. Either every game except those in --holdout runs (v1: the public 25 via baseline3x_v23),
or exactly the games a --split file lists under --games (v2: one half of the public 25).

--action-share (v2). The v1 adapter learned to act sooner: 57% of its targets called `action()`
against 43.6% of the base model's tool calls, and its play shifted the same way and lost 40% of its
levels. With --action-share X, a seeded random subset of action-calling targets is demoted to plain
context (kept in the window, dropped from the loss) until they make up X of all targets. A sample left
with no targets is dropped.

Known approximations, recorded per sample and in the stats:
  * tool messages reached the model as JSON (`_render_tool_payload`); transcripts log a readable
    rendering, so they are rebuilt as {"tool": "python", "returncode": 0, "stdout": ...} or an
    `error` payload. They are context only -- never a loss target.
  * the board image is stored as a 64x64 hex grid (`image_board`), rendered at train time with the
    harness's ARC_COLOR_MAP at MULTIMODAL_UPSCALE=4. Pass --embed-images to store PNG data URLs.
  * runs made with `history-compaction` on saw a pinned digest after the system prompt; samples are
    rebuilt in the current, compaction-off format.

SFT_HARNESS_DIR overrides where tool_agent.py and vision_context.py are read from (on Kaggle, the
mounted corvid-source bundle).
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import math
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
AGENT = Path(os.environ.get("SFT_HARNESS_DIR") or
             REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference" / "inference" / "agent")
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
        raise SystemExit(f"{TOOL_AGENT} is missing {sorted(missing)}; regenerate corvid-source")
    # `type_params` exists on ast.ClassDef only from Python 3.12; Kaggle's CPU image may be older.
    extra = {"type_params": []} if "type_params" in ast.ClassDef._fields else {}
    stub = ast.ClassDef(name="Trimmer", bases=[], keywords=[], body=methods, decorator_list=[], **extra)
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
    raise SystemExit(f"ARC_COLOR_MAP not found in {VISION}")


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
        calls.append({"index": i, "step": int(head.group(1)), "action": int(head.group(2)), "sections": sections})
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
def read_events(path: Path) -> tuple[dict[int, list[str]], list[int], int]:
    boards: dict[int, list[str]] = {}
    completions: list[int] = []
    last_action = 0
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
            last_action = max(last_action, n)
            if isinstance(event.get("board"), list):
                boards[n] = board_hex(event["board"])
            if event.get("level_completed") or event.get("run_complete"):
                if not completions or completions[-1] != n:
                    completions.append(n)
    return boards, completions, last_action


def segment_for(action: int, completions: list[int], last_action: int = 0) -> tuple[int, int, bool]:
    """(level index, segment length, completed) for the level the call's next action falls in.

    v3: this no longer returns None for a level that was never completed. v1 and v2 dropped those
    calls entirely, and that selection -- not the action/inspection mix -- is what the archive
    identified as the cause of the act-sooner drift: the only segments kept were ones that ENDED in
    a completion, which are short and action-dense by construction, on any game. The trailing level
    a run gave up inside is where the probing and the dead ends live, and the model never saw it.
    The caller decides what a non-completed segment is worth via --failed-weight.
    """
    previous = 0
    for index, done in enumerate(completions, start=1):
        if previous < action <= done:
            return index, done - previous, True
        previous = done
    return len(completions) + 1, max(1, last_action - previous), False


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


def replay(transcript_text: str, boards: dict[int, list[str]], completions: list[int], ctx: dict, stats: Counter,
           last_action: int = 0):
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
               "boards": boards_by_message,
               "segment": segment_for(call["action"], completions, last_action)}
        if parsed["error"]:
            stats["calls ending in an error (history kept)"] += 1
        else:
            n = parsed["history_n"]
            history = trimmer._drop_until_first_user_message(call_list[-n:] if n else [])


def calls_action(message: dict) -> bool:
    for tool_call in message.get("tool_calls") or []:
        try:
            if "action(" in json.loads(tool_call["function"]["arguments"]).get("code", ""):
                return True
        except (json.JSONDecodeError, AttributeError):
            continue
    return False


def rebalance(samples: list[dict], share: float, seed: int, stats: Counter) -> list[dict]:
    """Demote a seeded random subset of action-calling targets until they are `share` of all targets."""
    action_targets = [(s["id"], i) for s in samples for i in s["loss_message_indices"] if calls_action(s["messages"][i])]
    other = sum(len(s["loss_message_indices"]) for s in samples) - len(action_targets)
    stats["targets before rebalance"] = len(action_targets) + other
    stats["action-calling targets before rebalance"] = len(action_targets)
    keep = len(action_targets) if share >= 1 else min(len(action_targets), math.floor(share * other / (1 - share)))
    rng = random.Random(seed)
    demote = set(rng.sample(sorted(action_targets), len(action_targets) - keep))
    out = []
    for sample in samples:
        kept_indices = [i for i in sample["loss_message_indices"] if (sample["id"], i) not in demote]
        if not kept_indices:
            stats["samples dropped (no targets left)"] += 1
            continue
        sample["loss_message_indices"] = kept_indices
        out.append(sample)
    stats["action-calling targets demoted to context"] = len(demote)
    return out


def build(runs: list[Path], games: set[str] | None, holdout: set[str], out: Path | None, embed: bool,
          stats_only: bool, action_share: float | None, seed: int, stats_out: Path | None,
          failed_weight: float = 0.0) -> None:
    ctx = harness_context()
    colors, tools, exact_images = ctx["colors"], ctx["tools"], ctx["exact_images"]

    stats: Counter = Counter()
    games_used: Counter = Counter()
    samples: list[dict] = []
    for run in runs:
        events_by_stem = {p.name.removesuffix("_events.jsonl"): p for p in run.rglob("*_events.jsonl")}
        for transcript in sorted(run.rglob("transcripts/*.txt")):
            stem = transcript.stem
            game, _, pass_tag = stem.rpartition("_p")
            if game in holdout:
                stats["game-runs excluded (holdout)"] += 1
                continue
            if games is not None and game not in games:
                stats["game-runs excluded (not in --games)"] += 1
                continue
            events = events_by_stem.get(stem)
            if events is None:
                stats["game-runs without events"] += 1
                continue
            boards, completions, last_action = read_events(events)
            stats["game-runs"] += 1
            stats["levels completed"] += len(completions)
            for item in replay(transcript.read_text(encoding="utf-8", errors="replace"),
                               boards, completions, ctx, stats, last_action):
                call, parsed, hex_rows, segment = item["call"], item["parsed"], item["hex_rows"], item["segment"]
                system_msg, carried = item["system_msg"], item["carried"]
                targets = [i for i, m in enumerate(parsed["messages"]) if m["role"] == "assistant" and m.get("tool_calls")]
                if parsed["error"] or not targets or hex_rows is None:
                    stats["calls rejected"] += 1
                    continue
                # v3: a call inside a level the run never finished is kept at --failed-weight
                # rather than discarded. failed_weight = 0 reproduces the v1/v2 corpora exactly.
                completed = segment[2]
                if not completed and failed_weight <= 0.0:
                    stats["calls rejected (level never completed)"] += 1
                    continue
                weight = 1.0 if completed else failed_weight
                stats["calls kept (level completed)" if completed
                      else "calls kept (level never completed)"] += 1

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
                samples.append({
                    "id": f"{run.name}/{stem}/c{call['index']}_s{call['step']}_a{call['action']}",
                    "run": run.name, "game": game, "pass": int(pass_tag or 0),
                    "level": segment[0], "segment_actions": segment[1],
                    "level_completed": completed, "weight": weight,
                    "analysis_step": call["step"], "action": call["action"],
                    "messages": messages, "loss_message_indices": [offset + i for i in targets], "tools": tools,
                    "notes": {"tool_messages": "rebuilt from transcript rendering",
                              "image_costing": "exact" if exact_images else "stand-in"},
                })
                games_used[game] += 1

    if action_share is not None:
        samples = rebalance(samples, action_share, seed, stats)

    handle = None if stats_only or out is None else out.open("w", encoding="utf-8", newline="\n")
    try:
        for sample in samples:
            loss = sample["loss_message_indices"]
            messages = sample["messages"]
            target_chars = sum(len(messages[i].get("reasoning_content") or "") + len(messages[i].get("content") or "")
                               + sum(len(t["function"]["arguments"]) for t in messages[i]["tool_calls"])
                               for i in loss)
            # Images cost the model ~64 tokens each (256x256 px, patch 16, 2x2 merge), not their storage
            # size, so count text by characters and images by that constant.
            images = sum(1 for m in messages if m["role"] == "user" and isinstance(m["content"], list))
            text_only = [{**m, "content": [p for p in m["content"] if p.get("type") == "text"]}
                         if m["role"] == "user" and isinstance(m["content"], list) else m for m in messages]
            prompt_chars = len(json.dumps(text_only, ensure_ascii=False)) - target_chars
            acting = sum(1 for i in loss if calls_action(messages[i]))
            stats["samples"] += 1
            stats["loss targets"] += len(loss)
            stats["action-calling targets"] += acting
            # Split the share by segment outcome. This is the v3 diagnostic, and it is free: if
            # unfinished levels really are the inspection-heavy half the archive says v1/v2 threw
            # away, their action share sits well below the completed half, and adding them pulls
            # the corpus toward the base model's 43.6% with no --action-share rebalancing at all.
            bucket = "completed" if sample.get("level_completed") else "unfinished"
            stats[f"loss targets ({bucket})"] += len(loss)
            stats[f"action-calling targets ({bucket})"] += acting
            stats[f"samples ({bucket})"] += 1
            stats["image turns"] += images
            stats["approx target tokens"] += target_chars // 4
            stats["approx context tokens"] += prompt_chars // 4 + 64 * images
            if handle:
                handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    finally:
        if handle:
            handle.close()

    print(f"=== SFT corpus from {', '.join(r.name for r in runs)}")
    for key in ("game-runs", "game-runs excluded (holdout)", "game-runs excluded (not in --games)",
                "game-runs without events", "levels completed", "calls parsed", "calls rejected",
                "calls rejected (level never completed)", "calls kept (level completed)",
                "calls kept (level never completed)",
                "calls ending in an error (history kept)", "calls without a board",
                "calls missing system or user prompt", "tool calls without parsable code",
                "carried image turns without a board", "targets before rebalance",
                "action-calling targets before rebalance", "action-calling targets demoted to context",
                "samples dropped (no targets left)", "samples", "loss targets", "action-calling targets",
                "image turns", "approx context tokens", "approx target tokens"):
        if stats[key] or key in ("samples", "loss targets"):
            print(f"  {key:<42} {stats[key]:>12,}")
    if stats["loss targets"]:
        print(f"  {'action-calling share of targets':<42} {stats['action-calling targets'] / stats['loss targets']:>12.1%}")
        for bucket in ("completed", "unfinished"):
            n = stats[f"loss targets ({bucket})"]
            if n:
                share = stats[f"action-calling targets ({bucket})"] / n
                print(f"  {'  of which ' + bucket:<42} {share:>12.1%}"
                      f"   ({stats[f'samples ({bucket})']:,} samples, {n:,} targets)")
        print(f"  {'base model reference (act share)':<42} {0.436:>12.1%}")
    print("  (token counts: text chars/4 + 64 per image -- an estimate until the Qwen tokenizer counts them)")
    if stats["samples"]:
        print(f"  {'mean context tokens / sample':<42} {stats['approx context tokens'] // stats['samples']:>12,}")
        print(f"  {'mean target tokens / sample':<42} {stats['approx target tokens'] // stats['samples']:>12,}")
    print(f"  games contributing                         {len(games_used):>12}")
    print(f"  image costing in trim replay               {'exact PNG' if exact_images else 'stand-in (PIL missing)'}")
    if handle:
        print(f"  wrote {out}")
    if stats_out is not None:
        stats_out.write_text(json.dumps({"stats": dict(stats), "games": dict(games_used),
                                         "action_share_target": action_share, "seed": seed}, indent=2),
                             encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--holdout", nargs="*", type=Path, default=[REPO / "data" / "run_traces" / "baseline3x_v23"])
    parser.add_argument("--split", type=Path, help="JSON with game-id lists, e.g. kaggle_sft_data/public25_split.json")
    parser.add_argument("--games", help="which list in --split to build from (e.g. train or heldout)")
    parser.add_argument("--action-share", type=float, help="rebalance action-calling targets to this share")
    parser.add_argument("--failed-weight", type=float, default=0.0,
                        help="v3: loss weight for calls inside a level the run never completed "
                             "(0 = drop them, which is exactly the v1/v2 corpora)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--stats-out", type=Path, default=None)
    parser.add_argument("--embed-images", action="store_true")
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()
    games = None
    if args.split or args.games:
        if not (args.split and args.games):
            raise SystemExit("--split and --games go together")
        games = set(json.loads(args.split.read_text(encoding="utf-8"))[args.games])
        print(f"games: {len(games)} from {args.split.name}[{args.games!r}]")
    holdout = {p.name.removesuffix("_events.jsonl").rpartition("_p")[0]
               for run in args.holdout for p in run.rglob("*_events.jsonl")}
    if games is None and args.holdout and not holdout:
        raise SystemExit(f"holdout runs {args.holdout} contain no events -- refusing to build without a holdout")
    if games is not None and holdout & games:
        raise SystemExit(f"--games overlaps --holdout: {sorted(holdout & games)}; pass --holdout with no runs")
    print(f"holdout: {len(holdout)} game ids from {[p.name for p in args.holdout]}")
    build(args.runs, games, holdout, args.out, args.embed_images, args.stats_only, args.action_share, args.seed,
          args.stats_out, args.failed_weight)
    return 0


if __name__ == "__main__":
    sys.exit(main())
