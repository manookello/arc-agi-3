"""Build `sft-data-v2.ipynb`: the SFT v2 corpus, built and checked on a Kaggle CPU session (no GPU quota).

    python kaggle_sft_data/build_notebook.py

Do not hand-edit the .ipynb. The tools are read off disk and inlined, so the notebook runs exactly the
builder, replay test and checker in the repo.

What v2 changes, and why (the v1 adapter lost 40% of levels by learning to act sooner):
  * data from the difficulty the scored rerun plays: Qwen3.8-27B-FP8's own winning play on the PUBLIC 25
    (baseline3x_v23, calib_keithtyser_fp8_LB2.18, compaction_v23), not the easier community games
  * a game-level split (`public25_split.json`): train on 13 games, measure only on the other 12
  * action-calling targets rebalanced to 43.6%, the base model's own share of tool calls that act
    (v1's corpus was 57%)

Steps, each stopping the notebook on failure:
  1. replay fidelity: `test_sft_replay.py` against baseline3x_v23's own prompt snapshots
  2. train corpus: the train games, rebalanced
  3. held-out corpus: the held-out games, untouched -- for measuring loss and behaviour, never for training
  4. `check_sft_corpus.py` on both, each forbidding the other half's games
Outputs land in /kaggle/working for the training notebook to attach as a kernel source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "sft-data-v2.ipynb"
METADATA = HERE / "kernel-metadata.json"
TOOLS = ("build_sft_dataset.py", "test_sft_replay.py", "check_sft_corpus.py")
SPLIT = HERE / "public25_split.json"
SOURCE_RUNS = ["baseline3x_v23", "calib_keithtyser_fp8_LB2.18", "compaction_v23"]
ACTION_SHARE = 0.436  # the base model's share of python tool calls containing action(), baseline3x_v23

INTRO = """# ARC-AGI-3 SFT v2 -- corpus build (CPU)

Builds the v2 fine-tuning corpus from Qwen3.8-27B-FP8's own winning play on the public 25, split by game
(train on 13, measure on 12), with action-calling targets rebalanced to the base model's 43.6%. The replay
is verified against the runs' own prompt snapshots before anything is built.

Built by `kaggle_sft_data/build_notebook.py` -- do not edit by hand."""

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
train_out, heldout_out = WORK / "sft_public25_v2_train.jsonl", WORK / "sft_public25_v2_heldout.jsonl"

step("1. replay fidelity against baseline3x_v23's own prompt snapshots", tester, TRACES / "baseline3x_v23")
step("2. train corpus (train games, action share rebalanced)", builder, *runs, "--holdout", "--split", SPLIT_PATH,
     "--games", "train", "--action-share", ACTION_SHARE, "--out", train_out, "--stats-out", WORK / "stats_train.json")
step("3. held-out corpus (held-out games, untouched)", builder, *runs, "--holdout", "--split", SPLIT_PATH,
     "--games", "heldout", "--out", heldout_out, "--stats-out", WORK / "stats_heldout.json")
step("4a. check train corpus (no held-out game may appear)", checker, train_out, "--holdout",
     "--split", SPLIT_PATH, "--forbid", "heldout")
step("4b. check held-out corpus (no train game may appear)", checker, heldout_out, "--holdout",
     "--split", SPLIT_PATH, "--forbid", "train")
for path in (train_out, heldout_out):
    print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MB, {sum(1 for _ in path.open()):,} samples")
print(json.dumps({"train": json.loads((WORK / "stats_train.json").read_text())["stats"],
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

    texts = {name: (REPO / "tools" / name).read_text(encoding="utf-8") for name in TOOLS}
    write = f"SOURCE_RUNS = {SOURCE_RUNS!r}\nACTION_SHARE = {ACTION_SHARE!r}\n"
    for name, text in texts.items():
        write += f"(TOOLS_DIR / {name!r}).write_text({text!r}, encoding='utf-8')\n"
    write += (f"SPLIT_PATH = TOOLS_DIR / 'public25_split.json'\n"
              f"SPLIT_PATH.write_text({SPLIT.read_text(encoding='utf-8')!r}, encoding='utf-8')\n"
              "print('wrote', sorted(p.name for p in TOOLS_DIR.iterdir()))")

    # SOURCE_RUNS must exist before LOCATE uses it, so the source-writing cell comes first.
    cells = ["import json, os, subprocess, sys, time\nfrom pathlib import Path\n"
             "WORK = Path('/kaggle/working')\nTOOLS_DIR = WORK / 'tools'\nTOOLS_DIR.mkdir(parents=True, exist_ok=True)\n"
             + write, LOCATE, RUN]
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
          f"train {len(split['train'])} / heldout {len(split['heldout'])} games; action share {ACTION_SHARE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
