"""Prediction accuracy — the primary offline gate.

Why this replaced score-based gating. Offline mean anti-predicted the leaderboard on 4 of 4
comparisons, and `ft09` alone carries 74-91% of its variance. Level completions, the thing that
actually pays, occur ~18 times in a 2.2 h run — far too rare to resolve anything. Prediction
accuracy is measured on **every scored action** (~2,100 per run, ~120x denser) and, decisively, it
is measurable on the games we FAIL, where score is completely blind: nine games score exactly zero
every run and currently tell us nothing at all.

It measures the thing we actually care about. Transcripts showed roughly 7 of 16 level-1 clears
were LUCKY — the agent walked the novelty frontier into a win, then invented a mechanism to explain
it and spent the next level testing that fiction. A prediction the agent commits to before acting,
and that we grade, is the difference between an earned win and a rationalised one.

READ THE COVERAGE NUMBER FIRST. If the model is not emitting `Predict:` lines, accuracy is
computed on a biased sliver and the mechanism is inert. That is exactly how the world-model note
failed: our own wording asked for it only on tool-free replies, and it landed on 18% of turns while
looking fine wherever it did land.

Usage:
    python tools/prediction_accuracy.py RUN_DIR [BASELINE_DIR]

Reads `transcripts/*.txt` (model-visible text lives there, NEVER in the kernel .log) and
`artifacts/*_events.jsonl`. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# `Predict:` as the model is asked to write it, tolerating bullets/bold and stray punctuation.
# `#` allowed: the model frequently writes the line as a comment above the `action(...)` call.
_PREDICT_RE = re.compile(r"(?mi)^[\s>*\-]*#?\s*Predict(?:ion|ed)?\s*:\s*(.+)$")
_TURN_RE = re.compile(r"(?m)^---\s*analysis_step=(\d+)\s*\|\s*action=(\d+)")
# Section headers include `[TOOL CALL: python]` — a colon and a lowercase word, which an
# all-caps-only pattern silently skips. That mis-attributed 132 tool-call predictions to THINKING.
_SECTION_RE = re.compile(r"(?m)^\[([A-Z][A-Z /_-]*)(?::\s*[a-z_]+)?\]\s*$")
#: Channels the RUNTIME actually reads. Reasoning is excluded on purpose: it is the model's
#: scratchpad and the prompt tells it explicitly that reasoning is not read.
_GRADED_SECTIONS = {"ASSISTANT", "TOOL CALL"}


def classify(text: str) -> bool | None:
    """REPEAT -> True, NEW -> False, anything else -> None (unparsed).

    Retargeted from CHANGE/NOCHANGE, which had a 74.9% base rate and produced 77.0% accuracy —
    +2.1 points over always guessing. "Will this land on a board already visited this level" has a
    40.6% base rate and is the waste we are actually trying to remove.
    """
    head = text.strip().lstrip("*-#: ").upper()
    if head.startswith(("REPEAT", "SEEN", "REVISIT")):
        return True
    if head.startswith(("NEW", "NOVEL", "UNSEEN")):
        return False
    return None


def assistant_predictions(transcript: str) -> dict[int, bool | None]:
    """Map analysis_step -> predicted class, reading ONLY assistant sections.

    Predictions quoted back inside a later USER PROMPT, or written in private reasoning, must not
    be counted: the runtime parser only ever sees assistant reply text.
    """
    out: dict[int, bool | None] = {}
    turns = [(m.start(), int(m.group(1))) for m in _TURN_RE.finditer(transcript)]
    for i, (pos, step) in enumerate(turns):
        end = turns[i + 1][0] if i + 1 < len(turns) else len(transcript)
        chunk = transcript[pos:end]
        marks = [(m.start(), m.group(1)) for m in _SECTION_RE.finditer(chunk)]
        for j, (mpos, name) in enumerate(marks):
            if name.strip() not in _GRADED_SECTIONS:
                continue
            mend = marks[j + 1][0] if j + 1 < len(marks) else len(chunk)
            found = _PREDICT_RE.search(chunk[mpos:mend])
            if found:
                # Reply text wins if both channels carry one, matching the runtime.
                if name.strip() == "ASSISTANT" or step not in out:
                    out[step] = classify(found.group(1))
    return out


def actual_change(event: dict) -> bool | None:
    """Ground truth, mirroring `tool_agent._actual_repeat`. None = unscorable.

    A level transition resets the visited set, so "already visited" is meaningless across it.
    Runs before 2026-08-08 have no `repeat_state` in their events and will report all-unscorable.
    """
    if event.get("level_completed") or event.get("run_complete"):
        return None
    value = event.get("repeat_state")
    if value is None:
        return None
    return bool(value)


def score_run(run_dir: Path) -> dict:
    tdir, adir = run_dir / "transcripts", run_dir / "artifacts"
    if not tdir.is_dir():
        raise SystemExit(f"no transcripts/ under {run_dir} — cannot measure predictions")
    per_game: dict[str, dict] = {}
    for tpath in sorted(tdir.glob("*.txt")):
        game = tpath.stem.replace("_p0", "")
        preds = assistant_predictions(tpath.read_text(encoding="utf-8", errors="replace"))
        epath = adir / f"{game}_p0_events.jsonl"
        stats = {"actions": 0, "with_pred": 0, "correct": 0, "change": 0, "change_right": 0,
                 "nochange": 0, "nochange_right": 0, "unparsed": 0, "unscorable": 0}
        if epath.is_file():
            for line in epath.open(encoding="utf-8"):
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") != "action":
                    continue
                # batch_index is ONE-based in solver.py; `> 0` would drop everything.
                if (ev.get("batch_index") or 1) > 1:
                    continue  # only the first action of a batch was the predicted one
                stats["actions"] += 1
                truth = actual_change(ev)
                if truth is None:
                    stats["unscorable"] += 1
                    continue
                pred = preds.get(ev.get("analysis_step"))
                if pred is None:
                    if ev.get("analysis_step") in preds:
                        stats["unparsed"] += 1
                    continue
                stats["with_pred"] += 1
                ok = pred == truth
                stats["correct"] += ok
                key = "change" if pred else "nochange"
                stats[key] += 1
                stats[key + "_right"] += ok
        per_game[game] = stats
    return per_game


def summarise(per_game: dict[str, dict]) -> dict:
    total = {k: 0 for k in next(iter(per_game.values()))} if per_game else {}
    for s in per_game.values():
        for k, v in s.items():
            total[k] += v
    return total


def pct(a: int, b: int) -> float:
    return 100.0 * a / b if b else 0.0


def report(label: str, per_game: dict[str, dict]) -> dict:
    t = summarise(per_game)
    print(f"\n=== {label} ===")
    print(f"  actions graded (first-of-batch)  {t['actions']}")
    print(f"  carrying a prediction            {t['with_pred']}  "
          f"-> COVERAGE {pct(t['with_pred'], t['actions']):.1f}%")
    print(f"  unparsed Predict: lines          {t['unparsed']}")
    print(f"  unscorable (shape/level change)  {t['unscorable']}")
    print(f"  ACCURACY                         {pct(t['correct'], t['with_pred']):.1f}%")
    print(f"    predicted CHANGE               {t['change']:5d}  "
          f"{pct(t['change_right'], t['change']):.1f}% right")
    print(f"    predicted NOCHANGE             {t['nochange']:5d}  "
          f"{pct(t['nochange_right'], t['nochange']):.1f}% right")
    if t["with_pred"] and pct(t["with_pred"], t["actions"]) < 70.0:
        print("\n  !! COVERAGE BELOW 70% — the contract is not landing. Accuracy below is measured")
        print("     on a biased sliver of actions and must not be used as a gate. Fix the prompt")
        print("     before reading anything else (this is how the world-model note failed).")
    # A model that always says CHANGE can look accurate if most actions do change something.
    majority = max(t["change"] + t["nochange"] and pct(t["change"], t["change"] + t["nochange"]), 0.0)
    if majority > 90.0:
        print(f"\n  !! {majority:.0f}% of predictions are CHANGE — near-constant output. Accuracy is")
        print("     then close to the base rate and says little about understanding.")
    return t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("baseline_dir", type=Path, nargs="?")
    ap.add_argument("--per-game", action="store_true")
    args = ap.parse_args()

    cur = score_run(args.run_dir)
    tc = report(args.run_dir.name, cur)
    if args.per_game:
        print("\n  per game (coverage / accuracy):")
        for game, s in sorted(cur.items()):
            print(f"    {game:16s} actions {s['actions']:4d}  cov {pct(s['with_pred'], s['actions']):5.1f}%  "
                  f"acc {pct(s['correct'], s['with_pred']):5.1f}%")
    if args.baseline_dir:
        tb = report(args.baseline_dir.name + " (baseline)", score_run(args.baseline_dir))
        print(f"\n=== {args.run_dir.name} vs {args.baseline_dir.name} ===")
        print(f"  coverage {pct(tb['with_pred'], tb['actions']):.1f}% -> "
              f"{pct(tc['with_pred'], tc['actions']):.1f}%")
        print(f"  accuracy {pct(tb['correct'], tb['with_pred']):.1f}% -> "
              f"{pct(tc['correct'], tc['with_pred']):.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
