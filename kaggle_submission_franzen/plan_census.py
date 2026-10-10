"""Mechanism census for levers `brief` and `checkplan`, from a run's events.jsonl (any run, so the control too).

    python kaggle_submission_franzen/plan_census.py data/run_traces/<run> [...]

Per run:
- brief: turns whose opener carries the nudge, and the generated tokens of those turns against turns that WOULD be
  nudged (previous turn's actions all changed the interior, no level change or death; the control's equivalent).
- checkplan: game-runs and turns that call assay()/checked_plan(), and what the helpers reported (stopped,
  refused, goal falsified, level completed, finished).
Tokens are generated characters (thinking + reply + tool code) / 3.3.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

SECTION = r"(?=\n\[[A-Z][A-Z :_/-]+\]|\Z)"
META = re.compile(r"\[MODEL RESPONSE META\]\n(.*?)" + SECTION, re.S)
USER = re.compile(r"\[USER PROMPT\]\n(.*?)" + SECTION, re.S)
RESULT = re.compile(r"\[TOOL RESULT: python\]\n(.*?)" + SECTION, re.S)
NUDGE = "keep this turn's reasoning short and continue your plan"
MARKERS = {"stopped": "[checked_plan] stopped", "refused": "[checked_plan] refused",
           "goal_falsified": "[checked_plan] goal falsified", "level_completed": "[checked_plan] level completed",
           "finished": "[checked_plan] finished"}
BORDER = 3


def generated(transcript: str) -> int:
    n = 0
    for meta in META.findall(transcript):
        for key in ("content_chars", "reasoning_chars"):
            m = re.search(key + r": (\d+)", meta)
            n += int(m.group(1)) if m else 0
        n += sum(len(a) for a in re.findall(r'"arguments": "((?:[^"\\]|\\.)*)"', meta))
    return n


def census(run: Path) -> dict:
    c: Counter = Counter()
    nudged_tok = eligible_tok = other_tok = 0
    for path in sorted(run.rglob("*_events.jsonl")):
        turns, acts, prev = [], [], None
        uses_plan = False
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            kind = row.get("type")
            if kind == "analysis":
                t = row.get("transcript") or ""
                user = "\n".join(USER.findall(t))
                code = " ".join(re.findall(r'"arguments": "((?:[^"\\]|\\.)*)"', t))
                results = "\n".join(RESULT.findall(t))
                calls = "checked_plan(" in code or "assay(" in code
                uses_plan |= calls
                c["plan_call_turns"] += calls
                for name, marker in MARKERS.items():
                    c[name] += results.count(marker)
                turns.append((int(row.get("action_num") or 0), generated(t), NUDGE in user))
            elif kind in ("initial", "action"):
                inner = tuple(tuple(r[BORDER:64 - BORDER]) for r in row["board"][BORDER:64 - BORDER])
                if kind == "action":
                    acts.append((int(row.get("action_num") or 0), inner != prev,
                                 bool(row.get("level_completed")), bool(row.get("game_over"))))
                prev = inner
        c["game_runs"] += 1
        c["game_runs_using_plan"] += uses_plan
        for i, (a0, chars, nudged) in enumerate(turns):
            c["turns"] += 1
            issued = [a for a in acts if i and turns[i - 1][0] < a[0] <= a0]
            eligible = bool(issued) and all(ch and not lc and not go for _, ch, lc, go in issued)
            c["nudged"] += nudged
            c["eligible"] += eligible
            if nudged:
                nudged_tok += chars
            elif eligible:
                eligible_tok += chars
                c["eligible_unnudged"] += 1
            else:
                other_tok += chars
                c["other"] += 1
    tok = lambda ch, n: round(ch / 3.3 / n) if n else None  # noqa: E731
    # the lever reads the harness's 4-cell gameplay flag and caps streaks; "eligible" here is the 3-cell rule,
    # so the two sets overlap without one containing the other
    return {"game_runs": c["game_runs"], "turns": c["turns"],
            "brief": {"nudged_turns": c["nudged"], "eligible_turns": c["eligible"],
                      "tokens_per_nudged_turn": tok(nudged_tok, c["nudged"]),
                      "tokens_per_eligible_unnudged_turn": tok(eligible_tok, c["eligible_unnudged"]),
                      "tokens_per_other_turn": tok(other_tok, c["other"]),
                      "total_generated_tokens_M": round((nudged_tok + eligible_tok + other_tok) / 3.3 / 1e6, 2)},
            "checkplan": {"game_runs_using": c["game_runs_using_plan"], "turns_calling": c["plan_call_turns"],
                          **{name: c[name] for name in MARKERS}}}


def main() -> int:
    for arg in sys.argv[1:]:
        run = Path(arg)
        print(run.name, json.dumps(census(run), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
