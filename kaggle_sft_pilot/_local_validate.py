"""CPU validation of the SFT pilot's data path, against the real Qwen3.8 tokenizer. No GPU, no model.

Run with transformers==5.8.0 (the version the Kaggle stack installs) and the model's non-weight files:

    <venv>/python kaggle_sft_pilot/_local_validate.py --tokenizer-dir <dir with tokenizer.json,
        chat_template.jinja, tokenizer_config.json> [--corpus data/sft_bench110_v1.jsonl]

What it proves before any GPU time is spent:

  * every sample renders through the real chat template (tool-call arguments as dicts, images as
    placeholders) and every target assistant turn opens with the thinking generation prompt
  * the loss mask decodes to EXACTLY the text the model generated for each target turn --
    reasoning, </think>, content and tool call, ending in <|im_end|> -- with no token straddling a
    span boundary
  * image placeholders expand to the vision-token count the processor would produce
  * exact token counts over the whole corpus, uncapped and under the pilot's --max-tokens cap
  * the board colour map is byte-identical to the harness's vision_context.py

The corpus is streamed one sample at a time: loading all of it at once exhausted memory.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import sft_data  # noqa: E402

VISION = REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference" / "inference" / "agent" / "vision_context.py"

ok = fail = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""), flush=True)
    ok, fail = (ok + 1, fail) if cond else (ok, fail + 1)


def harness_color_map() -> dict:
    for node in ast.parse(VISION.read_text(encoding="utf-8")).body:
        target = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == "ARC_COLOR_MAP":
            return ast.literal_eval(node.value)
    return {}


def pct(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def deep_check(sample_id: str, full: dict, tokenizer, im_end: int, pad_id: int) -> list[str]:
    ids, mask = full["input_ids"], full["mask"]
    runs, start = [], None
    for i, flag in enumerate(mask + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i))
            start = None
    problems = []
    if len(runs) != len(full["spans"]):
        problems.append(f"{len(runs)} masked runs for {len(full['spans'])} target turns")
    for (a, b), (_, _, expected) in zip(runs, full["spans"]):
        if ids[b - 1] != im_end:
            problems.append("a masked run does not end on <|im_end|>")
        decoded = tokenizer.decode(ids[a:b], skip_special_tokens=False)
        if decoded != expected:
            problems.append(f"masked run decodes differently ({len(decoded)} vs {len(expected)} chars)")
    if full["straddles"]:
        problems.append(f"{full['straddles']} tokens straddle a span boundary")
    if ids.count(pad_id) != sum(full["per_image_tokens"]):
        problems.append(f"{ids.count(pad_id)} image pad tokens, expected {sum(full['per_image_tokens'])}")
    return [f"{sample_id}: {p}" for p in problems]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=REPO / "data" / "sft_bench110_v1.jsonl")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--deep-checks", type=int, default=60, help="samples checked token by token")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many samples (0 = all)")
    parser.add_argument("--stride", type=int, default=1,
                        help="process every Nth sample: corpus-wide coverage on a machine that cannot hold a full pass")
    args = parser.parse_args()

    import transformers
    from transformers import AutoTokenizer

    print("=== environment", flush=True)
    check("transformers is the version the Kaggle stack installs (5.8.0)",
          transformers.__version__ == "5.8.0", transformers.__version__)
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = (args.tokenizer_dir / "chat_template.jinja").read_text(encoding="utf-8")
    check("chat template loaded", bool(tokenizer.chat_template))
    check("colour map identical to the harness's vision_context.py", harness_color_map() == sft_data.ARC_COLOR_MAP)
    check("a 64x64 board at 4x costs 64 vision tokens", sft_data.image_token_count(["0" * 64] * 64) == 64)
    im_end = tokenizer.convert_tokens_to_ids(sft_data.IM_END)
    pad_id = tokenizer.convert_tokens_to_ids(sft_data.IMAGE_PAD)

    with args.corpus.open(encoding="utf-8") as fh:
        n_lines = sum(1 for _ in fh)
    if args.limit:
        n_lines = min(n_lines, args.limit)
    selected = list(range(0, n_lines, max(1, args.stride)))
    wanted = set(selected)
    n_samples = len(selected)
    print(f"\n=== pass over {n_samples} of {n_lines} samples (stride {args.stride}, {args.corpus.name}), streamed",
          flush=True)
    raw_tokens, raw_targets, capped_tokens, capped_targets, dropped_turns = [], [], [], [], []
    skipped = errors = 0
    deep = set(random.Random(7).sample(selected, min(args.deep_checks, n_samples)))
    deep_failures: list[str] = []
    with args.corpus.open(encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            if index >= n_lines:
                break
            if index not in wanted:
                continue
            sample = json.loads(line)
            try:
                full = sft_data.encode(sample, tokenizer)
            except Exception as exc:  # noqa: BLE001 -- every failure is reported, not raised
                errors += 1
                if errors <= 3:
                    print(f"  encode error on {sample['id']}: {exc}", flush=True)
                continue
            raw_tokens.append(full["n_tokens"])
            raw_targets.append(full["n_target_tokens"])
            if index in deep:
                deep_failures.extend(deep_check(sample["id"], full, tokenizer, im_end, pad_id))
            del full
            capped = sft_data.encode(sample, tokenizer, max_tokens=args.max_tokens)
            if capped is None:
                skipped += 1
            else:
                capped_tokens.append(capped["n_tokens"])
                capped_targets.append(capped["n_target_tokens"])
                dropped_turns.append(capped["history_turns_dropped"])
            del sample, capped
            if (index + 1) % 250 == 0:
                print(f"  ... {index + 1}/{n_samples}", flush=True)

    check("every sample renders and encodes", errors == 0, f"{errors} errors")
    check(f"{len(deep)} samples: mask decodes to exactly the generated text, ends on <|im_end|>, "
          f"no straddles, image tokens as expected", not deep_failures, "; ".join(deep_failures[:3]))

    def summary(label: str, values: list[int]) -> None:
        if values:
            print(f"  {label:<34} total {sum(values):>12,} | mean {int(statistics.mean(values)):>7,} | "
                  f"p50 {pct(values, .5):>7,} | p90 {pct(values, .9):>7,} | max {max(values):>7,}")

    print("\n=== exact token counts (Qwen3.8 tokenizer)")
    summary("uncapped: sequence tokens", raw_tokens)
    summary("uncapped: target tokens", raw_targets)
    for cap in (8192, 12288, 16384, 24576, 32768):
        print(f"  samples longer than {cap:>6,}: {sum(t > cap for t in raw_tokens):>5}")
    print(f"  --- capped at {args.max_tokens:,} (oldest history dropped first) ---")
    summary("capped: sequence tokens", capped_tokens)
    summary("capped: target tokens", capped_targets)
    print(f"  samples kept {len(capped_tokens)} | skipped (own turn too long) {skipped} | "
          f"mean history turns dropped {statistics.mean(dropped_turns) if dropped_turns else 0:.2f}")
    check("the cap keeps at least 90% of samples", len(capped_tokens) >= 0.9 * n_samples,
          f"{len(capped_tokens)}/{n_samples}")
    check("the cap keeps at least 90% of target tokens", sum(capped_targets) >= 0.9 * max(1, sum(raw_targets)),
          f"{sum(capped_targets):,}/{sum(raw_targets):,}")

    train = HERE / "train_pilot.py"
    if train.is_file():
        try:
            compile(train.read_text(encoding="utf-8"), str(train), "exec")
            check("train_pilot.py compiles", True)
        except SyntaxError as exc:
            check("train_pilot.py compiles", False, f"line {exc.lineno}: {exc.msg}")

    print(f"\n{ok} ok, {fail} failed")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
