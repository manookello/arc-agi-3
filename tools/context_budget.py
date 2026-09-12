"""Measure what the harness actually PUTS IN FRONT OF THE MODEL, from `prompts/*.log`.

Why this instrument exists. `dead_action_rate.py` and `idle_turn_rate.py` score what the agent
DID; nothing scored what it was given. That gap matters because the two NVFP4 runs disagree:
`nvfp4_v5` improved idle-turn rate 45.5% -> 29.8% (serving fixed) while its dead-action rate
went 38.9% -> 60.1% and levels 35 -> 20. The surviving explanation is memory -- v5 halved
`ANALYZER_CONTEXT` 32K -> 16K -- and this is how that claim gets measured instead of asserted.

Each Duck-derived run publishes `prompts/<game>_p0.log`, a "LATEST MODEL CALL SNAPSHOT" holding
the complete final request: header fields, the system prompt, and every surviving history
message with its `[REASONING]` block. So per game we can read off, at the end of play:

  * how many assistant turns of history actually survived eviction
  * how many of them still carried reasoning
  * how the context budget split between the fixed system prompt and history

The system prompt is ~13 KB of static text that every turn pays for. History is the only part
that carries what the agent learned, so `history share` is the number to watch: it is the
fraction of the window doing work that a fresh call could not do.

Token estimates are chars/4 and are labelled as estimates; the ratios are what matter.

Usage:
    python tools/context_budget.py RUN_DIR [RUN_DIR ...]
    python tools/context_budget.py --per-game RUN_DIR
"""
from __future__ import annotations

import argparse
import re
import statistics
from pathlib import Path

HEADER = re.compile(r"^(analysis_step|action|message_count|request_index_within_turn):\s*(\d+)\s*$")
SECTION = re.compile(r"^\[(SYSTEM|USER|ASSISTANT|REASONING|MODEL INPUT|TURN TRANSCRIPT SO FAR)\]\s*$")
CHARS_PER_TOKEN = 4.0


def parse_log(path: Path) -> dict | None:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    head: dict[str, int] = {}
    for line in lines[:20]:
        m = HEADER.match(line)
        if m:
            head.setdefault(m.group(1), int(m.group(2)))

    # The request is everything between [MODEL INPUT] and the post-hoc transcript dump.
    try:
        start = next(i for i, l in enumerate(lines) if l.strip() == "[MODEL INPUT]")
    except StopIteration:
        return None
    end = next((i for i, l in enumerate(lines) if l.strip() == "[TURN TRANSCRIPT SO FAR]"), len(lines))

    section = None
    chars = {"SYSTEM": 0, "USER": 0, "ASSISTANT": 0, "REASONING": 0}
    counts = {"SYSTEM": 0, "USER": 0, "ASSISTANT": 0, "REASONING": 0}
    for line in lines[start + 1:end]:
        m = SECTION.match(line)
        if m:
            section = m.group(1)
            if section in counts:
                counts[section] += 1
            continue
        if section in chars:
            chars[section] += len(line) + 1

    if not counts["ASSISTANT"]:
        return None
    history_chars = chars["USER"] + chars["ASSISTANT"] + chars["REASONING"]
    total = chars["SYSTEM"] + history_chars
    return {
        "game": path.name.split("_p")[0].split("-")[0],
        "analysis_step": head.get("analysis_step", 0),
        "actions": head.get("action", 0),
        "message_count": head.get("message_count", 0),
        "assistant_turns": counts["ASSISTANT"],
        "reasoning_blocks": counts["REASONING"],
        "system_chars": chars["SYSTEM"],
        "history_chars": history_chars,
        "reasoning_chars": chars["REASONING"],
        "total_chars": total,
        "est_tokens": total / CHARS_PER_TOKEN,
        "history_share": history_chars / total * 100 if total else 0.0,
        "reasoning_share": chars["REASONING"] / history_chars * 100 if history_chars else 0.0,
    }


def score_run(run_dir: Path) -> dict:
    logs = sorted(run_dir.rglob("prompts/*.log")) or sorted((run_dir / "prompts").glob("*.log"))
    rows = [r for r in (parse_log(p) for p in logs) if r]
    if not rows:
        raise SystemExit(f"{run_dir}: no parsable prompts/*.log found")
    med = lambda k: statistics.median(r[k] for r in rows)  # noqa: E731
    return {
        "dir": run_dir,
        "games": len(rows),
        "assistant_turns": med("assistant_turns"),
        "reasoning_blocks": med("reasoning_blocks"),
        "reasoning_kept": (sum(r["reasoning_blocks"] for r in rows)
                           / max(1, sum(r["assistant_turns"] for r in rows)) * 100),
        "system_tokens": med("system_chars") / CHARS_PER_TOKEN,
        "history_tokens": med("history_chars") / CHARS_PER_TOKEN,
        "est_tokens": med("est_tokens"),
        "history_share": med("history_share"),
        "reasoning_share": med("reasoning_share"),
        "turns_per_action": (sum(r["analysis_step"] for r in rows)
                             / max(1, sum(r["actions"] for r in rows))),
        "per_game": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--per-game", action="store_true")
    args = ap.parse_args()

    for run_dir in args.run_dirs:
        r = score_run(run_dir)
        print(f"\n=== {r['dir'].name} ===  (final call of each of {r['games']} games, medians)")
        print(f"  assistant turns in context   {r['assistant_turns']:.0f}")
        print(f"  of those carrying reasoning  {r['reasoning_blocks']:.0f}"
              f"   ({r['reasoning_kept']:.0f}% pooled)")
        print(f"  system prompt    ~{r['system_tokens']:8.0f} tok")
        print(f"  history          ~{r['history_tokens']:8.0f} tok")
        print(f"  total request    ~{r['est_tokens']:8.0f} tok")
        print(f"  HISTORY SHARE     {r['history_share']:7.1f}%   <- the part a fresh call lacks")
        print(f"  reasoning share of history {r['reasoning_share']:.1f}%")
        if args.per_game:
            print(f"\n  {'game':8s} {'a-turns':>7s} {'reas':>5s} {'hist tok':>9s} {'tot tok':>8s} {'hist%':>6s}")
            for g in sorted(r["per_game"], key=lambda x: x["history_share"]):
                print(f"  {g['game']:8s} {g['assistant_turns']:7d} {g['reasoning_blocks']:5d} "
                      f"{g['history_chars']/CHARS_PER_TOKEN:9.0f} {g['est_tokens']:8.0f} "
                      f"{g['history_share']:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
