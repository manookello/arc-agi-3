"""Build `sft-data-v3.ipynb`: the SFT v3 corpus, built and checked on a Kaggle CPU session (no GPU quota).

    python kaggle_sft_data_v3/build_notebook.py

Do not hand-edit the .ipynb. The tools are read off disk and inlined, so the notebook runs exactly the
builder, replay test and checker in the repo.

What v3 changes, and it is one thing: THE SELECTION.

v1 lost 40% of its levels by learning to act sooner. v2 rebalanced the action/inspection mix to the base
model's 43.6% and still carried 58% of v1's drift, and its post-mortem named why: the bias does not live
in the mix, it lives in *which calls are kept*. `segment_for()` returned a segment only when the call's
level was eventually COMPLETED, so v1 and v2 trained exclusively on levels the model beat -- short and
action-dense by construction, on any game. The trailing level a run gave up inside, where the probing and
the dead ends live, was never in the corpus at all.

v3 keeps those calls, at a reduced loss weight (`--failed-weight`). Measured on baseline3x_v23's train
half, with no rebalancing whatsoever:

    completed segments   797 samples   56.8% action-calling targets   <- all v1/v2 ever saw
    unfinished segments 1,165 samples   38.6%                         <- what they discarded
    v3 combined         1,962 samples   45.9%   (base model: 43.6%)

+2.3 pp from base, against v1's +13.2 pp. The corpus also grows 2.5x, and 13 of 13 train games contribute
instead of 11 -- two games never completed a level, so they were invisible to v1 and v2.

Two deliberate differences from `kaggle_sft_data/build_notebook.py`, so this stays a one-variable change:
  * NO `--action-share`. Rebalancing is what v2 proved to be cosmetic, and the selection fix is supposed
    to make it unnecessary. Applying both would confound the experiment.
  * the HELD-OUT corpus is built exactly as v2 built it (`--failed-weight 0`, no rebalance), so held-out
    loss stays comparable across v1, v2 and v3. Only the training corpus changes.

Steps, each stopping the notebook on failure:
  1. replay fidelity: `test_sft_replay.py` against baseline3x_v23's own prompt snapshots
  2. train corpus: the train games, unfinished levels kept at FAILED_WEIGHT, no rebalance
  3. held-out corpus: the held-out games, completed-only -- identical to v2's, never trained on
  4. `check_sft_corpus.py` on both, each forbidding the other half's games
  5. the v3 assertion: the train corpus's action share must land near the base model's, WITHOUT
     rebalancing, or the selection fix did not do what the CPU measurement said it does
Outputs land in /kaggle/working for the training notebook to attach as a kernel source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "sft-data-v3.ipynb"
METADATA = HERE / "kernel-metadata.json"
TOOLS = ("build_sft_dataset.py", "test_sft_replay.py", "check_sft_corpus.py")
# The split is v2's, unchanged and not copied: the same 13/12 game partition, so v2 and v3 are
# measured on exactly the same held-out games.
SPLIT = REPO / "kaggle_sft_data" / "public25_split.json"
SOURCE_RUNS = ["baseline3x_v23", "calib_keithtyser_fp8_LB2.18", "compaction_v23"]
# Loss weight for a call inside a level the run never completed. Not 1.0: those turns are genuine
# play but they did not demonstrably lead anywhere, so they inform style and pacing more than they
# should inform what to do. Not 0.0 either -- that is v2, and it is what failed.
FAILED_WEIGHT = 0.3
BASE_ACTION_SHARE = 0.436  # Qwen3.8-27B-FP8's own share of python tool calls containing action()
ACTION_SHARE_TOLERANCE = 0.06  # the train corpus must land within this of the base rate, unrebalanced

INTRO = """# ARC-AGI-3 SFT v3 -- corpus build (CPU)

Builds the v3 fine-tuning corpus. One change from v2: calls inside a level the run never completed are
**kept**, at loss weight 0.3, instead of being discarded. That selection -- not the action/inspection
mix -- is what v2's post-mortem identified as the cause of the act-sooner drift that cost v1 40% of its
levels.

No `--action-share` rebalancing: the selection fix is supposed to make it unnecessary, and cell 5
asserts that it did. The held-out corpus is built exactly as v2 built it, so held-out loss stays
comparable across versions.

Built by `kaggle_sft_data_v3/build_notebook.py` -- do not edit by hand."""

LOCATE = r'''import json, os, subprocess, sys, time
from pathlib import Path

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
TOOLS_DIR = WORK / "tools"
TOOLS_DIR.mkdir(parents=True, exist_ok=True)


def find_dir(name, must_contain):
    for path in INPUT.rglob(name):
        if path.is_dir() and (path / must_contain).exists():
            return path
    raise FileNotFoundError(f"no {name}/ containing {must_contain} under {INPUT}")


TRACES = find_dir("baseline3x_v23", "transcripts").parent
HARNESS = next(p.parent for p in INPUT.rglob("tool_agent.py") if (p.parent / "vision_context.py").exists())
for run in SOURCE_RUNS:
    counts = {sub: len(list((TRACES / run / sub).glob("*"))) for sub in ("transcripts", "artifacts", "prompts")}
    print(run, counts)
    assert counts["transcripts"] and counts["artifacts"], f"{run} is incomplete"
print("traces :", TRACES)
print("harness:", HARNESS)
print("python :", sys.version.split()[0])
try:
    import PIL
    print("PIL    :", PIL.__version__, "(exact image costing in the trim replay)")
except ImportError:
    print("PIL    : missing -- the trim replay will use a stand-in image cost")'''

RUN = r'''ENV = dict(os.environ, SFT_HARNESS_DIR=str(HARNESS), PYTHONUNBUFFERED="1")


def step(label, *args):
    started = time.time()
    print(f"\n===== {label} =====", flush=True)
    result = subprocess.run([sys.executable, *map(str, args)], env=ENV, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout[-12000:], flush=True)
    print(f"----- {label}: exit {result.returncode} in {time.time() - started:.0f}s", flush=True)
    if result.returncode:
        raise SystemExit(f"{label} failed")


builder, tester, checker = (TOOLS_DIR / n for n in ("build_sft_dataset.py", "test_sft_replay.py", "check_sft_corpus.py"))
runs = [TRACES / r for r in SOURCE_RUNS]
train_out, heldout_out = WORK / "sft_public25_v3_train.jsonl", WORK / "sft_public25_v3_heldout.jsonl"

step("1. replay fidelity against baseline3x_v23's own prompt snapshots", tester, TRACES / "baseline3x_v23")
step("2. train corpus (unfinished levels kept at the failed weight, NO rebalance)", builder, *runs,
     "--holdout", "--split", SPLIT_PATH, "--games", "train", "--failed-weight", FAILED_WEIGHT,
     "--out", train_out, "--stats-out", WORK / "stats_train.json")
step("3. held-out corpus (completed-only, exactly as v2 built it)", builder, *runs, "--holdout",
     "--split", SPLIT_PATH, "--games", "heldout", "--out", heldout_out,
     "--stats-out", WORK / "stats_heldout.json")
step("4a. check train corpus (no held-out game may appear)", checker, train_out, "--holdout",
     "--split", SPLIT_PATH, "--forbid", "heldout")
step("4b. check held-out corpus (no train game may appear)", checker, heldout_out, "--holdout",
     "--split", SPLIT_PATH, "--forbid", "train")
for path in (train_out, heldout_out):
    print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MB, {sum(1 for _ in path.open()):,} samples")'''

ASSERT = r'''# 5. The v3 assertion. The whole premise is that fixing the SELECTION removes the act-sooner bias
# without any rebalancing. If the train corpus does not land near the base model's action share on
# its own, the premise is wrong and there is no point spending 5-6 GPU-hours to find that out.
stats = json.loads((WORK / "stats_train.json").read_text())["stats"]
targets = stats["loss targets"]
share = stats["action-calling targets"] / targets
completed = stats.get("loss targets (completed)", 0)
unfinished = stats.get("loss targets (unfinished)", 0)
share_completed = stats.get("action-calling targets (completed)", 0) / max(1, completed)
share_unfinished = stats.get("action-calling targets (unfinished)", 0) / max(1, unfinished)

print(f"samples           {stats['samples']:,}")
print(f"loss targets      {targets:,}  ({completed:,} completed / {unfinished:,} unfinished)")
print(f"action share      {share:.1%}   base model {BASE_ACTION_SHARE:.1%}   delta {share - BASE_ACTION_SHARE:+.1%}")
print(f"  completed       {share_completed:.1%}    <- all v1/v2 ever trained on")
print(f"  unfinished      {share_unfinished:.1%}    <- what they discarded")

assert unfinished > 0, "no unfinished-level targets: --failed-weight did not take effect"
assert share_completed > share_unfinished, (
    "unfinished segments are not the inspection-heavy half -- the v3 premise does not hold on this corpus")
delta = abs(share - BASE_ACTION_SHARE)
assert delta <= ACTION_SHARE_TOLERANCE, (
    f"action share {share:.1%} is {delta:.1%} from the base model's {BASE_ACTION_SHARE:.1%}, "
    f"over the {ACTION_SHARE_TOLERANCE:.0%} tolerance -- the selection fix did not remove the bias, "
    f"and v2 already showed that rebalancing on top of it only hides the symptom")
print(f"\nOK: within {ACTION_SHARE_TOLERANCE:.0%} of the base rate with no rebalancing.")
print(json.dumps({"train": stats,
                  "heldout": json.loads((WORK / "stats_heldout.json").read_text())["stats"]}, indent=1))'''


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": source.splitlines(keepends=True)}


def main() -> int:
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    need = {"amosokello451/corvid-source", "nancyadhiambo/arc3-public25-traces-v1"}
    if not need <= set(metadata.get("dataset_sources", [])):
        raise SystemExit(f"kernel-metadata.json must attach {sorted(need)}")
    if metadata.get("enable_gpu") or metadata.get("enable_internet") or metadata.get("code_file") != OUT.name:
        raise SystemExit("kernel-metadata.json: CPU only, internet off, code_file must name this notebook")

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    if set(split["train"]) & set(split["heldout"]) or len(split["train"]) + len(split["heldout"]) != 25:
        raise SystemExit("public25_split.json must partition the 25 public games")
    if not 0.0 < FAILED_WEIGHT < 1.0:
        raise SystemExit("FAILED_WEIGHT must sit strictly between 0 (that is v2) and 1 (unfinished "
                         "levels weighted the same as completed ones)")

    texts = {name: (REPO / "tools" / name).read_text(encoding="utf-8") for name in TOOLS}
    # The builder must be the one that understands --failed-weight, or the notebook silently builds
    # a v2 corpus under a v3 name.
    if "--failed-weight" not in texts["build_sft_dataset.py"]:
        raise SystemExit("tools/build_sft_dataset.py has no --failed-weight: it predates v3")

    write = (f"SOURCE_RUNS = {SOURCE_RUNS!r}\nFAILED_WEIGHT = {FAILED_WEIGHT!r}\n"
             f"BASE_ACTION_SHARE = {BASE_ACTION_SHARE!r}\nACTION_SHARE_TOLERANCE = {ACTION_SHARE_TOLERANCE!r}\n")
    for name, text in texts.items():
        write += f"(TOOLS_DIR / {name!r}).write_text({text!r}, encoding='utf-8')\n"
    write += (f"SPLIT_PATH = TOOLS_DIR / 'public25_split.json'\n"
              f"SPLIT_PATH.write_text({SPLIT.read_text(encoding='utf-8')!r}, encoding='utf-8')\n"
              "print('wrote', sorted(p.name for p in TOOLS_DIR.iterdir()))")

    # SOURCE_RUNS must exist before LOCATE uses it, so the source-writing cell comes first.
    cells = ["import json, os, subprocess, sys, time\nfrom pathlib import Path\n"
             "WORK = Path('/kaggle/working')\nTOOLS_DIR = WORK / 'tools'\nTOOLS_DIR.mkdir(parents=True, exist_ok=True)\n"
             + write, LOCATE, RUN, ASSERT]
    for index, source in enumerate(cells):
        compile(source, f"cell {index}", "exec")
    for name, text in texts.items():
        compile(text, name, "exec")

    notebook = {
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
                  *map(code_cell, cells)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}: {len(cells)} code cells, inlined {sorted(texts)} + {SPLIT.name}; "
          f"train {len(split['train'])} / heldout {len(split['heldout'])} games; "
          f"failed-weight {FAILED_WEIGHT}, no rebalance, "
          f"asserting action share within {ACTION_SHARE_TOLERANCE:.0%} of {BASE_ACTION_SHARE:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
