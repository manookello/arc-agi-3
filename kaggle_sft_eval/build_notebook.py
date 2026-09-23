"""Build a Corvid evaluation notebook that serves an SFT LoRA adapter.

    python kaggle_submission_corvid/build_notebook.py   # the base notebook this derives from
    python kaggle_sft_eval/build_notebook.py            # v1: all 25 games, adapter from arc3-sft-train-v1
    python kaggle_sft_eval/build_notebook.py --label v2 --train-kernel nancyadhiambo/arc3-sft-train-v2 \
        --split kaggle_sft_data/public25_split.json --games heldout

Why a separate notebook rather than a Corvid arm. Arms patch `setup_commands.json` inside the SHARED
`amosokello451/corvid-source` dataset, which every notebook attaching it mounts, daily submissions
included. LoRA serving needs an adapter attached, so shipping it that way would break every notebook
that attaches the dataset without one. Here the dataset is untouched: the eval notebook rewrites the
setup command IN MEMORY, just before cell 8 runs it, and nowhere else.

The four setup rewrites, each asserted to match exactly once or the notebook stops before vLLM starts:
  * a helper block before `start_vllm_server`: find the adapter under /kaggle/input, build the LoRA flags
  * the vLLM command gains `--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules corvid-sft=<dir>`
  * after the stock smoke test, a LoRA smoke test: /v1/models must list `corvid-sft`, and a chat request
    against it must answer, so a failure to serve LoRA stops the run ~20 minutes in
  * the analyzer's model id becomes `corvid-sft`, so every harness request is routed through the adapter

With --split/--games (v2), the benchmark plays ONLY those games -- the adapter's held-out half -- and the
notebook refuses to start unless exactly that many games matched. The wall-clock guard only clamps the
per-game budget down, so fewer games keep the control's 7,920 s per game.

Everything else is byte-identical to the Corvid notebook: same bundle, novelty-gate tree, 3 passes, full
budget, serving flags, FP8 model. Mechanism check after the run: prompts/*.log headers must read
`model: corvid-sft`.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASE_NB = REPO / "kaggle_submission_corvid" / "corvid-arc3-solver.ipynb"
BASE_METADATA = REPO / "kaggle_submission_corvid" / "kernel-metadata.json"
BUNDLE_SETUP = REPO / "notebooks" / "corvid-source" / "setup_commands.json"
V1_TRAIN_KERNEL = "nancyadhiambo/arc3-sft-train-v1"
LORA_NAME = "corvid-sft"

HELPERS = f"""SFT_LORA_NAME = {LORA_NAME!r}


def find_sft_adapter() -> Path:
    candidates = []
    # Kernel outputs have mounted under /kaggle/input/notebooks, and the Corvid notebook's own
    # _kernel_mount_candidates expects /kaggle/usr/lib/notebooks; search both, then all of /kaggle/input.
    for root in (Path('/kaggle/input/notebooks'), Path('/kaggle/usr/lib/notebooks'), Path('/kaggle/input/kernels'),
                 Path('/kaggle/input')):
        if root.is_dir():
            candidates = [c.parent for c in root.rglob('adapter_config.json')
                          if (c.parent / 'adapter_model.safetensors').exists()]
        if candidates:
            break
    final = sorted(c for c in candidates if c.name == 'sft_adapter')
    chosen = final or sorted(candidates)
    if not chosen:
        raise FileNotFoundError('sft-lora: no adapter (adapter_config.json + adapter_model.safetensors) under /kaggle/input')
    print(f'sft-lora: adapter candidates {{[str(c) for c in candidates]}}', flush=True)
    return chosen[0]


def sft_lora_args() -> list:
    adapter = find_sft_adapter()
    rank = int(json.loads((adapter / 'adapter_config.json').read_text()).get('r', 16))
    print(f'sft-lora: serving {{adapter}} (rank {{rank}}) as {{SFT_LORA_NAME}}', flush=True)
    return ['--enable-lora', '--max-lora-rank', str(max(16, rank)), '--max-loras', '1',
            '--lora-modules', f'{{SFT_LORA_NAME}}={{adapter}}']


def run_sft_lora_smoke_test() -> None:
    models = request_json(f'{{VLLM_BASE_URL}}/models', timeout=30)
    ids = [m.get('id') for m in models.get('data', [])]
    print('sft-lora: served models', ids, flush=True)
    if SFT_LORA_NAME not in ids:
        raise RuntimeError(f'sft-lora: {{SFT_LORA_NAME}} is not served; models = {{ids}}')
    payload = {{'model': SFT_LORA_NAME,
               'messages': [{{'role': 'user', 'content': 'Answer in one short sentence: what is 2 + 2?'}}],
               'temperature': 0.0, 'max_tokens': 96, 'chat_template_kwargs': {{'enable_thinking': False}}}}
    response = request_json(f'{{VLLM_BASE_URL}}/chat/completions', payload=payload, timeout=180)
    reply = response['choices'][0]['message'].get('content', '').strip()
    print('sft-lora: adapter reply:', reply, flush=True)
    if not reply:
        raise RuntimeError('sft-lora: the adapter returned an empty reply')


"""

PATCHES = [
    ("helpers", "def start_vllm_server() -> None:\n", HELPERS + "def start_vllm_server() -> None:\n"),
    ("lora flags",
     "        '--kv-cache-dtype',\n        'fp8',\n    ]\n",
     "        '--kv-cache-dtype',\n        'fp8',\n        *sft_lora_args(),\n    ]\n"),
    ("lora smoke test",
     "start_vllm_server()\nrun_vllm_api_smoke_test()\n",
     "start_vllm_server()\nrun_vllm_api_smoke_test()\nrun_sft_lora_smoke_test()\n"),
    ("route analyzer to adapter",
     "    'LOCAL_ANALYZER_MODEL_ID': SERVED_MODEL_NAME,\n    'INFERENCE_ANALYZER_MODEL': SERVED_MODEL_NAME,\n",
     "    'LOCAL_ANALYZER_MODEL_ID': SFT_LORA_NAME,\n    'INFERENCE_ANALYZER_MODEL': SFT_LORA_NAME,\n"),
]

SETUP_LOOP = 'for command in json.loads((BUNDLE_DIR / "setup_commands.json").read_text()):\n'
PATCHED_LOOP = f'''# sft-lora: rewrite the setup command in memory; the shared dataset is never modified.
SFT_LORA_PATCHES = {PATCHES!r}


def _apply_sft_lora(command):
    for label, anchor, replacement in SFT_LORA_PATCHES:
        hits = command.count(anchor)
        if hits != 1:
            raise RuntimeError(f"sft-lora: anchor {{label!r}} matched {{hits}} times -- the bundle changed")
        command = command.replace(anchor, replacement)
    return command


_sft_commands = json.loads((BUNDLE_DIR / "setup_commands.json").read_text())
if len(_sft_commands) != 1:
    raise RuntimeError(f"sft-lora: expected 1 setup command, found {{len(_sft_commands)}}")
print("corvid: sft-lora patches applied:", [label for label, _, _ in SFT_LORA_PATCHES], flush=True)
for command in [_apply_sft_lora(c) for c in _sft_commands]:
'''

OFFLINE_GAMES = "    bm.games = _offline_games(competition_env_files)\n"


def games_filter(games: list[str]) -> str:
    return (OFFLINE_GAMES +
            "    # sft-eval: play ONLY the adapter's held-out games -- never the games it trained on.\n"
            f"    _held = set({sorted(games)!r})\n"
            "    _codes = {g.split('-')[0] for g in _held}\n"
            "    bm.games = [g for g in bm.games if g.env_name in _held or g.env_name.split('-')[0] in _codes]\n"
            "    if len(bm.games) != len(_held):\n"
            "        raise RuntimeError(f\"sft-eval: expected {len(_held)} held-out games, matched \"\n"
            "                           f\"{sorted(g.env_name for g in bm.games)}\")\n"
            "    print(f\"corvid: sft-eval held-out games only: {sorted(g.env_name for g in bm.games)}\", flush=True)\n")


def apply_patches(command: str) -> str:
    for label, anchor, replacement in PATCHES:
        hits = command.count(anchor)
        if hits != 1:
            raise SystemExit(f"anchor {label!r} matched {hits} times in the bundle's setup command")
        command = command.replace(anchor, replacement)
    return command


def read_base(path: Path, rev: str | None) -> str:
    """A base file from the working tree, or as it stood at git revision `rev`."""
    if rev is None:
        return path.read_text(encoding="utf-8")
    rel = path.relative_to(REPO).as_posix()
    git = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=REPO, capture_output=True, check=True)
    return git.stdout.decode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", help="omit for v1 (all games, this directory); e.g. v2 -> kaggle_sft_eval/v2/")
    parser.add_argument("--train-kernel", default=V1_TRAIN_KERNEL)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--games", help="which list in --split to play (e.g. heldout)")
    # The Corvid notebook moves on (phase0 added a 13-game filter and 5 passes to it on 09-16), but
    # an adapter evaluation must run the CONTROL's harness. Pin the base to the revision the control
    # comparison was built from; v2 used bcc0474.
    parser.add_argument("--base-rev", help="git revision to read the Corvid base notebook, metadata and "
                                           "setup command from (default: working tree)")
    args = parser.parse_args()
    games = None
    if args.split or args.games:
        if not (args.split and args.games and args.label):
            raise SystemExit("--split, --games and --label go together")
        games = json.loads(args.split.read_text(encoding="utf-8"))[args.games]

    commands = json.loads(read_base(BUNDLE_SETUP, args.base_rev))
    if len(commands) != 1:
        raise SystemExit(f"expected one setup command, found {len(commands)}")
    patched = apply_patches(commands[0])
    heredoc = re.search(r"<<'PYSETUP'\n(.*?)\nPYSETUP", patched, re.S)
    if not heredoc:
        raise SystemExit("patched setup command has no PYSETUP heredoc")
    compile(heredoc.group(1), "setup_commands[0] (sft-lora)", "exec")
    for needle in ("*sft_lora_args()", "run_sft_lora_smoke_test()\n", "'LOCAL_ANALYZER_MODEL_ID': SFT_LORA_NAME"):
        if needle not in heredoc.group(1):
            raise SystemExit(f"patched setup script is missing {needle!r}")

    notebook = json.loads(read_base(BASE_NB, args.base_rev))
    base_source = "".join("".join(c.get("source", [])) for c in notebook["cells"])
    if "PHASE0_GAMES" in base_source:
        raise SystemExit("the base notebook carries phase0's 13-game filter, which would collide with the held-out "
                         "filter and abort the run after the vLLM install -- pass --base-rev bcc0474")
    cells = copy.deepcopy(notebook["cells"])
    edits = [(SETUP_LOOP, PATCHED_LOOP), ("KERNEL_SOURCES = []\n", f"KERNEL_SOURCES = [{args.train_kernel!r}]\n")]
    if games is not None:
        edits.append((OFFLINE_GAMES, games_filter(games)))
    for old, new in edits:
        hits = [i for i, c in enumerate(cells) if old in "".join(c.get("source", []))]
        if len(hits) != 1:
            raise SystemExit(f"base notebook changed: {old.strip()[:60]!r} found in cells {hits}")
        source = "".join(cells[hits[0]]["source"])
        if source.count(old) != 1:
            raise SystemExit(f"cell {hits[0]}: {old.strip()[:60]!r} is not unique")
        cells[hits[0]]["source"] = source.replace(old, new).splitlines(keepends=True)
        cells[hits[0]]["outputs"], cells[hits[0]]["execution_count"] = [], None
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            if source.lstrip().startswith(("!", "%")):
                continue
            compile(source.replace("await ", ""), f"cell {index}", "exec")

    scope = f"only the {len(games)} `{args.games}` games of `{args.split.name}`" if games else "all 25 public games"
    intro = f"""# ARC-AGI-3 Corvid -- SFT adapter evaluation{f' ({args.label})' if args.label else ''}

The Corvid harness (novelty-gate tree, FP8 Qwen3.8-27B, 3 passes, full budget) with one change: every
analyzer request is served through the LoRA adapter trained by `{args.train_kernel}`, loaded into vLLM as
`{LORA_NAME}`. Plays {scope}. The setup command is rewritten in memory -- the shared corvid-source dataset
is untouched. The run stops right after vLLM starts if the adapter cannot be served.

Built by `kaggle_sft_eval/build_notebook.py` from `kaggle_submission_corvid/corvid-arc3-solver.ipynb` --
do not edit by hand."""
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)})
    notebook["cells"] = cells

    base_meta = json.loads(read_base(BASE_METADATA, args.base_rev))
    if args.label:
        out_dir = HERE / args.label
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"corvid-sft-eval-{args.label}.ipynb"
        meta = {**json.loads((HERE / "kernel-metadata.json").read_text(encoding="utf-8")),
                "id": f"nancyadhiambo/arc3-sft-eval-{args.label}", "title": f"arc3-sft-eval-{args.label}",
                "code_file": out.name, "kernel_sources": [args.train_kernel]}
        (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    else:
        out = HERE / "corvid-sft-eval.ipynb"
        meta = json.loads((HERE / "kernel-metadata.json").read_text(encoding="utf-8"))
    for key in ("dataset_sources", "model_sources", "competition_sources", "docker_image", "machine_shape",
                "enable_gpu", "enable_internet"):
        if meta.get(key) != base_meta.get(key):
            raise SystemExit(f"kernel-metadata {key} differs from the Corvid notebook's: {meta.get(key)!r}")
    if meta.get("kernel_sources") != [args.train_kernel] or meta.get("code_file") != out.name:
        raise SystemExit("kernel-metadata must attach exactly the training kernel and name this notebook")
    if not meta.get("id", "").startswith("nancyadhiambo/"):
        raise SystemExit("the evaluation runs on the teammate account's quota")

    # ASCII-escaped: the Kaggle CLI on Windows reads the notebook with the locale codec (cp1252), and a
    # raw non-ASCII character from the base notebook made the first push fail with "'charmap' codec
    # can't decode byte 0x9d". The Corvid notebook stays pushable the same way.
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(REPO)}: {len(cells)} cells; setup patches {[p[0] for p in PATCHES]} verified and "
          f"compiled; adapter from {args.train_kernel}; plays {scope}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
