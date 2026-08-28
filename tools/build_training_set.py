"""Render recorded gameplay transcripts into a behavioural-cloning training set.

WHAT THIS IS FOR. Track B of the plan: fine-tune the served model to imitate our own best play.
Only trajectories that cleared a level AT OR BELOW the human baseline are used -- that is the
scoring cap, and it is exactly the behaviour worth copying. Everything else is average play we
already know scores ~1.1.

TRANSCRIPT STRUCTURE (verified, not assumed). Each event in `*_events.jsonl` is ONE analysis
step -- a self-contained decision window, not a cumulative conversation:

    [SYSTEM PROMPT] [USER PROMPT]
    ( [MODEL RESPONSE META] [THINKING] [ASSISTANT]? [TOOL CALL: python] [TOOL RESULT: python] )+
    [ANALYZER STATUS]

so one event with N tool calls yields N training examples, each conditioned on the exchanges
before it. Lengths are NOT monotonic across events (the harness trims context), which is why the
window is per-event.

TWO TRAPS, both hit during development:

1. DO NOT `.replace("\\n", "\n")` on the transcript. `json.loads` has already decoded it. The
   remaining literal backslash-n sequences belong to a NESTED JSON blob inside
   [MODEL RESPONSE META] (the raw tool-call arguments); rewriting them corrupts that nesting and
   silently poisons the corpus.
2. Every event embeds the FULL system prompt, so any count taken over a whole transcript matches
   our own instructions rather than model output. Always split on section markers first.

Usage:
    python tools/build_training_set.py --check-format      # fidelity gate, no output written
    python tools/build_training_set.py --out data/train.jsonl
    python tools/build_training_set.py --out data/train_all.jsonl --all-scoring
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRACES = REPO / "data" / "run_traces"

SECTION = re.compile(
    r"\[(SYSTEM PROMPT|USER PROMPT|THINKING|ASSISTANT|TOOL CALL: python|"
    r"TOOL RESULT: python|MODEL RESPONSE META|ANALYZER STATUS)\]"
)
#: Sections that carry no training signal: META is raw tool-call JSON, STATUS is harness config.
SKIP = {"MODEL RESPONSE META", "ANALYZER STATUS"}


def sections(text: str) -> list[tuple[str, str]]:
    parts = SECTION.split(text)
    return [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def game_ceiling(game: dict) -> float:
    """Score this game-pass would have had with every cleared level at <= baseline actions.

    Mirrors `tools/run_report.py:game_score`, which reproduces `final_score` exactly.
    """
    levels, cleared = game["total_levels"], game["levels_completed"]
    total_weight = sum(i + 1 for i in range(levels))
    scoring_weight = sum(i + 1 for i in range(cleared))
    return scoring_weight / total_weight * 100.0 if total_weight else 0.0


def at_cap(game: dict) -> bool:
    return game["levels_completed"] >= 1 and abs(game["final_score"] - game_ceiling(game)) < 0.01


def iter_game_passes(all_scoring: bool, top_k: int = 0, holdout: frozenset = frozenset()):
    """Yield (run, stem, viewer_data) for each qualifying game-pass.

    `top_k` selects the best K non-zero passes PER GAME instead of filtering on the scoring cap.
    That matters: the highest-consistency-gap games (g50t 0.36->3.57, m0r0 0.19->1.86,
    sk48 0.30->2.78) have best passes that never reach the cap, so a cap filter discards exactly
    the demonstrations we most need. Measured: cap-only covers 13 games, top-3 covers 18.
    """
    everything = []
    for run_dir in sorted(p for p in TRACES.iterdir() if p.is_dir()):
        for path in sorted(glob.glob(str(run_dir / "*_viewer_data.json"))):
            game = json.loads(Path(path).read_text(encoding="utf-8"))
            stem = Path(path).name.replace("_viewer_data.json", "")
            everything.append((run_dir.name, stem, game))

    everything = [e for e in everything if e[2]["game_id"][:4] not in holdout]

    if top_k:
        by_game: dict[str, list] = {}
        for entry in everything:
            if entry[2]["final_score"] > 0:      # a zero pass demonstrates nothing
                by_game.setdefault(entry[2]["game_id"][:4], []).append(entry)
        for game in sorted(by_game):
            best = sorted(by_game[game], key=lambda e: -e[2]["final_score"])[:top_k]
            yield from best
        return

    for run, stem, game in everything:
        if game["levels_completed"] < 1:
            continue
        if not all_scoring and not at_cap(game):
            continue
        yield run, stem, game


def examples_from_event(text: str) -> list[dict]:
    """Decompose one analysis step into (context -> next assistant response) examples.

    The assistant target is kept VERBATIM -- reasoning, visible text and the tool-call markup
    exactly as the model emitted it. Re-serialising it would introduce the train/serve mismatch
    this whole pipeline is trying to avoid.
    """
    system = user = None
    prefix: list[dict] = []
    pending: list[str] = []
    out: list[dict] = []

    for name, body in sections(text):
        if name in SKIP:
            continue
        if name == "SYSTEM PROMPT":
            system = body.strip("\n")
        elif name == "USER PROMPT":
            user = body.strip("\n")
        elif name in ("THINKING", "ASSISTANT", "TOOL CALL: python"):
            pending.append(body.strip("\n"))
        elif name == "TOOL RESULT: python":
            if system is None or user is None or not pending:
                pending = []
                continue
            assistant = "\n".join(p for p in pending if p)
            out.append({
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    *prefix,
                    {"role": "assistant", "content": assistant},
                ]
            })
            prefix = [*prefix,
                      {"role": "assistant", "content": assistant},
                      {"role": "tool", "content": body.strip("\n")}]
            pending = []
    return out


def serving_prompt() -> str:
    """The system prompt this corpus must be coherent with, rendered from the shipped code."""
    import os
    import types

    taaf = REPO / "notebooks" / "taaf-source" / "src"
    for root in (taaf / "ARC3-Inference", taaf / "tufa-arc-agi-framework" / "src"):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    for name in ("imageio", "imageio.v3"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            module.__getattr__ = lambda _a: types.SimpleNamespace()
            sys.modules[name] = module

    os.environ.update({
        "LOCAL_ANALYZER_FRONTIER": "0",
        "LOCAL_ANALYZER_BATCH_REPEAT_ABORT": "0",
        "LOCAL_ANALYZER_COMPACTION": "0",
        "LOCAL_ANALYZER_KEEP_MODEL_ACROSS_LEVELS": "0",
        "LOCAL_ANALYZER_PREDICTION": "0",
        "LOCAL_ANALYZER_PROMPT_EXTRAS": "0",
        "MULTIMODAL_CONTEXT": "current_grid",
        "MULTIMODAL_UPSCALE": "4",
    })
    os.environ.pop("LOCAL_ANALYZER_WORLD_MODEL_CODE", None)

    from inference.agent import tool_agent

    return tool_agent._build_system_prompt(tool_output_tokens=1024).strip("\n")


def build(all_scoring: bool, coherent_only: bool = True, top_k: int = 0,
          holdout: frozenset = frozenset()) -> tuple[list[dict], Counter, list[int]]:
    """Render examples.

    `coherent_only` keeps ONLY events whose recorded system prompt is byte-identical to what we
    will serve. The corpus spans four runs made under four different prompt configurations
    (kout = the 1.50 config, v8out/wmout carry extra world-model blocks, animout is the forked
    1.61 source). Training across the mixture would teach the model to answer prompts it will
    never see -- the classic train/serve mismatch, and the most common reason a fine-tune fails
    to transfer.
    """
    rows: list[dict] = []
    games = Counter()
    lengths: list[int] = []
    target = serving_prompt() if coherent_only else None
    dropped = 0

    for run, stem, game in iter_game_passes(all_scoring, top_k, holdout):
        events_path = TRACES / run / f"{stem}_events.jsonl"
        if not events_path.exists():
            continue
        seen_here = False
        with events_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # NOTE: no .replace() here -- see the module docstring, trap 1.
                text = str(event.get("transcript") or "")
                if not text:
                    continue
                if target is not None:
                    recorded = next((b.strip("\n") for n, b in sections(text)
                                     if n == "SYSTEM PROMPT"), None)
                    if recorded != target:
                        dropped += 1
                        continue
                if not seen_here:
                    games[stem[:4]] += 1
                    seen_here = True
                for example in examples_from_event(text):
                    example["meta"] = {
                        "run": run,
                        "game": stem[:4],
                        "pass": stem,
                        "score": game["final_score"],
                        "levels": game["levels_completed"],
                        "at_cap": at_cap(game),
                    }
                    rows.append(example)
                    lengths.append(sum(len(m["content"]) for m in example["messages"]))
    if target is not None:
        print(f"prompt-coherence filter: dropped {dropped:,} events recorded under a different "
              f"system prompt")
    return rows, games, lengths


def check_format() -> int:
    """Gate: is the system prompt we would generate byte-identical to the recorded one?

    A train/serve format mismatch is the most common reason a fine-tune fails to transfer, and
    this costs nothing to check -- the recorded transcripts contain the real prompt verbatim.
    """
    import os
    import types

    taaf = REPO / "notebooks" / "taaf-source" / "src"
    for root in (taaf / "ARC3-Inference", taaf / "tufa-arc-agi-framework" / "src"):
        sys.path.insert(0, str(root))
    for name in ("imageio", "imageio.v3"):
        module = types.ModuleType(name)
        module.__path__ = []
        module.__getattr__ = lambda _a: types.SimpleNamespace()
        sys.modules[name] = module

    # Arm A -- the stripped config the corpus was recorded under.
    #
    # MULTIMODAL_CONTEXT is easy to forget and it silently changes the prompt: the
    # "Multimodal context:" block is appended only when `current_grid_image_enabled()` is true,
    # and that reads this variable. It is set by setup_commands.json's setup_env at runtime, not
    # by the notebook, so a local render without it is 6 lines short -- which is exactly the
    # false mismatch this gate first reported.
    os.environ.update({
        "LOCAL_ANALYZER_FRONTIER": "0",
        "LOCAL_ANALYZER_BATCH_REPEAT_ABORT": "0",
        "LOCAL_ANALYZER_COMPACTION": "0",
        "LOCAL_ANALYZER_KEEP_MODEL_ACROSS_LEVELS": "0",
        "LOCAL_ANALYZER_PREDICTION": "0",
        "LOCAL_ANALYZER_PROMPT_EXTRAS": "0",
        "MULTIMODAL_CONTEXT": "current_grid",
        "MULTIMODAL_UPSCALE": "4",
    })
    os.environ.pop("LOCAL_ANALYZER_WORLD_MODEL_CODE", None)

    from inference.agent import tool_agent

    ours = tool_agent._build_system_prompt(tool_output_tokens=1024).strip("\n")

    recorded: dict[str, int] = Counter()
    sample = None
    for run, stem, _ in iter_game_passes(all_scoring=False):
        path = TRACES / run / f"{stem}_events.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for name, body in sections(str(event.get("transcript") or "")):
                    if name == "SYSTEM PROMPT":
                        body = body.strip("\n")
                        recorded[body] += 1
                        if sample is None:
                            sample = body
        if len(recorded) > 4:
            break

    print(f"distinct recorded system prompts in the capped corpus: {len(recorded)}")
    for i, (text, count) in enumerate(recorded.most_common(5)):
        print(f"   variant {i}: {count:>5} events, {len(text):>6,} chars")

    print(f"\nours (Arm A): {len(ours):,} chars")
    exact = ours in recorded
    print(f"byte-identical to a recorded prompt: {exact}")
    if not exact and sample:
        for i, (a, b) in enumerate(zip(ours, sample)):
            if a != b:
                print(f"   first difference at char {i}:")
                print(f"      ours     ...{ours[max(0, i - 60):i + 60]!r}")
                print(f"      recorded ...{sample[max(0, i - 60):i + 60]!r}")
                break
        else:
            print(f"   identical prefix; lengths differ ({len(ours):,} vs {len(sample):,})")
    return 0 if exact else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="write JSONL here")
    parser.add_argument("--all-scoring", action="store_true",
                        help="use every game-pass that cleared a level, not just capped ones")
    parser.add_argument("--top-k", type=int, default=0,
                        help="take the best K non-zero passes PER GAME (overrides the cap filter)")
    parser.add_argument("--check-format", action="store_true",
                        help="format-fidelity gate only; writes nothing")
    parser.add_argument("--holdout", nargs="*", default=[],
                        help="game ids to exclude entirely -- the skill-vs-memorisation test set. "
                             "Choose these BEFORE training, not after seeing results.")
    args = parser.parse_args()

    if args.check_format:
        return check_format()

    holdout = frozenset(args.holdout)
    if holdout:
        print(f"held out entirely: {sorted(holdout)}")
    rows, games, lengths = build(args.all_scoring, top_k=args.top_k, holdout=holdout)

    print(f"\nexamples      : {len(rows):,}")
    print(f"game-passes   : {sum(games.values())}")
    print(f"distinct games: {len(games)}  {sorted(games)}")
    if lengths:
        lengths.sort()
        print(f"chars/example : median {statistics.median(lengths):,.0f}  "
              f"p90 {lengths[int(0.9 * (len(lengths) - 1))]:,}  max {max(lengths):,}")
        print(f"~tokens/epoch : {sum(lengths) / 4 / 1e6:.1f} M")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
