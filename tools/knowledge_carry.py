"""Does the model's world model survive a level-up or GAME_OVER? Read it off a run, for free.

Usage: `python tools/knowledge_carry.py RUN_DIR [RUN_DIR ...] [--per-game]`

Why this instrument exists. `tool_agent._update_summarized_knowledge_from_step_summary` clears
the carried-knowledge block on every terminal event, and `level-memory` is the arm that stops it.
An arm that changes what the model is SHOWN has to be judged first on whether the showing
happened -- four arms in this archive moved their outcome metric while the mechanism never
fired, or fired while the outcome ignored it. This measures the mechanism and nothing else.

Every Duck-derived run publishes both halves it needs:

  * `artifacts/<game>_p<k>_events.jsonl` -- each `action` event carries a 1-based `action_num`
    and the `level_completed` / `game_over` / `run_complete` flags.
  * `transcripts/<game>_p<k>.txt` -- every analyzer call opens with
    `--- analysis_step=N | action=M | ...` (M = the next action to be taken) and logs the
    `[USER PROMPT]` it sent, which holds the carried block when there is one.

For a terminal event at action k, the prompt BEFORE it is the last call with M <= k and the
prompt AFTER it is the first call with M > k. The headline is **survival**: of the events where
the prompt before carried a world model, the share where the prompt after still carries one.
Stock should sit near zero; `level-memory` near 100%. Prompts the model rewrote in between
count as survival too, which is why the control is measured rather than assumed.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

HEADER = re.compile(r"^--- analysis_step=\d+ \| action=(\d+) \|", re.M)
SECTION = re.compile(r"^\[[A-Z][A-Z _]+\]$", re.M)
BLOCK_HEADER = "Working world model carried from earlier turns:"
WORLD_LINE = re.compile(r"^- World model(?: \[carried across [^\]]*\])?: ", re.M)
TAG = "[carried across "


def user_prompts(transcript: Path) -> list[tuple[int, str]]:
    """(next action number, [USER PROMPT] text) for every analyzer call, in order."""
    text = transcript.read_text(encoding="utf-8", errors="replace")
    heads = list(HEADER.finditer(text))
    calls = []
    for i, head in enumerate(heads):
        body = text[head.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        start = body.find("[USER PROMPT]")
        if start < 0:
            continue
        rest = body[start + len("[USER PROMPT]"):]
        nxt = SECTION.search(rest)
        calls.append((int(head.group(1)), rest[: nxt.start()] if nxt else rest))
    return calls


def carries_world_model(prompt: str) -> bool:
    return BLOCK_HEADER in prompt and bool(WORLD_LINE.search(prompt))


def terminal_events(events: Path) -> list[tuple[int, str]]:
    out = []
    for line in events.open(encoding="utf-8", errors="replace"):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "action" or event.get("run_complete"):
            continue
        kind = "level-up" if event.get("level_completed") else "GAME_OVER" if event.get("game_over") else None
        if kind and event.get("action_num") is not None:
            out.append((int(event["action_num"]), kind))
    return out


def measure(run: Path, per_game: bool) -> None:
    transcripts = {p.stem: p for p in run.rglob("transcripts/*.txt")}
    pairs = sorted((p.name.removesuffix("_events.jsonl"), p) for p in run.rglob("*_events.jsonl"))
    stats: Counter = Counter()
    rows = []
    for stem, events in pairs:
        transcript = transcripts.get(stem)
        if transcript is None:
            stats["game-runs without a transcript"] += 1
            continue
        calls = user_prompts(transcript)
        stats["tags"] += sum(prompt.count(TAG) for _, prompt in calls)
        game = Counter()
        for action_num, kind in terminal_events(events):
            before = [p for m, p in calls if m <= action_num]
            after = [p for m, p in calls if m > action_num]
            if not before or not after:
                game[f"{kind} unmatched"] += 1
                continue
            game[kind] += 1
            if carries_world_model(before[-1]):
                game[f"{kind} had"] += 1
                game[f"{kind} kept"] += carries_world_model(after[0])
        stats.update(game)
        rows.append((stem, game))

    print(f"=== {run}")
    if not rows:
        print("  no events/transcript pairs found")
        return
    print(f"  game-runs paired         {len(rows)}")
    for kind in ("level-up", "GAME_OVER"):
        events_n, had, kept = stats[kind], stats[f"{kind} had"], stats[f"{kind} kept"]
        share = f"{kept / had:6.1%}" if had else "   n/a"
        print(f"  {kind:<10} events {events_n:4d} | world model before {had:4d} | "
              f"still there after {kept:4d} | SURVIVAL {share}")
        if stats[f"{kind} unmatched"]:
            print(f"  {'':<10} unmatched {stats[f'{kind} unmatched']} (no call on one side)")
    had = stats["level-up had"] + stats["GAME_OVER had"]
    kept = stats["level-up kept"] + stats["GAME_OVER kept"]
    print(f"  POOLED SURVIVAL          {kept / had:.1%} of {had}" if had else "  POOLED SURVIVAL          n/a")
    print(f"  `{TAG}` tags in prompts  {stats['tags']}   <- zero means the arm is not in this run")
    if stats["game-runs without a transcript"]:
        print(f"  game-runs without a transcript: {stats['game-runs without a transcript']}")
    if per_game:
        for stem, game in rows:
            if game["level-up"] or game["GAME_OVER"]:
                print(f"    {stem:<24} up {game['level-up']:2d} ({game['level-up kept']}/{game['level-up had']})"
                      f"  over {game['GAME_OVER']:2d} ({game['GAME_OVER kept']}/{game['GAME_OVER had']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--per-game", action="store_true")
    args = parser.parse_args()
    for run in args.run_dirs:
        measure(run, args.per_game)


if __name__ == "__main__":
    main()
