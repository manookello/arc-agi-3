"""Build `corvid-sft-eval.ipynb`: the Corvid harness serving the SFT LoRA adapter, for a 3-pass evaluation.

    python kaggle_submission_corvid/build_notebook.py   # the base notebook this derives from
    python kaggle_sft_eval/build_notebook.py

Why a separate notebook rather than a Corvid arm. Arms patch `setup_commands.json` inside the SHARED
`amosokello451/corvid-source` dataset, which every notebook attaching it mounts, daily submissions
included. LoRA serving needs an adapter attached, so shipping it that way would break every notebook
that attaches the dataset without one. Here the dataset is untouched: the eval notebook rewrites the
setup command IN MEMORY, just before cell 8 runs it, and nowhere else.

The four rewrites, each asserted to match exactly once or the notebook stops before vLLM starts:
  * a helper block before `start_vllm_server`: find the adapter under /kaggle/input, build the LoRA flags
  * the vLLM command gains `--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules corvid-sft=<dir>`
  * after the stock smoke test, a LoRA smoke test: /v1/models must list `corvid-sft`, and a chat request
    against it must answer. This is the serving check -- if LoRA cannot be served on the FP8 base, the
    run stops here, ~20 minutes in, instead of producing a baseline run labelled as SFT.
  * the analyzer's model id becomes `corvid-sft`, so every harness request is routed through the adapter

Everything else is byte-identical to the Corvid notebook: same bundle, novelty-gate tree, 3 passes, full
budget, serving flags, FP8 model. The only independent variable is the adapter.
Mechanism check after the run: prompts/*.log headers must read `model: corvid-sft`.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASE_NB = REPO / "kaggle_submission_corvid" / "corvid-arc3-solver.ipynb"
BASE_METADATA = REPO / "kaggle_submission_corvid" / "kernel-metadata.json"
BUNDLE_SETUP = REPO / "notebooks" / "corvid-source" / "setup_commands.json"
OUT = HERE / "corvid-sft-eval.ipynb"
METADATA = HERE / "kernel-metadata.json"
TRAIN_KERNEL = "nancyadhiambo/arc3-sft-train-v1"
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

INTRO = f"""# ARC-AGI-3 Corvid -- SFT adapter evaluation

The Corvid harness (novelty-gate tree, FP8 Qwen3.8-27B, 3 passes, full budget) with one change: every
analyzer request is served through the LoRA adapter trained by `{TRAIN_KERNEL}`, loaded into vLLM as
`{LORA_NAME}`. The setup command is rewritten in memory -- the shared corvid-source dataset is untouched.
The run stops right after vLLM starts if the adapter cannot be served.

Built by `kaggle_sft_eval/build_notebook.py` from `kaggle_submission_corvid/corvid-arc3-solver.ipynb` --
do not edit by hand."""


def apply_patches(command: str) -> str:
    for label, anchor, replacement in PATCHES:
        hits = command.count(anchor)
        if hits != 1:
            raise SystemExit(f"anchor {label!r} matched {hits} times in the bundle's setup command")
        command = command.replace(anchor, replacement)
    return command


def main() -> int:
    commands = json.loads(BUNDLE_SETUP.read_text(encoding="utf-8"))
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

    notebook = json.loads(BASE_NB.read_text(encoding="utf-8"))
    cells = copy.deepcopy(notebook["cells"])
    loop_cells = [i for i, c in enumerate(cells) if SETUP_LOOP in "".join(c.get("source", []))]
    kernel_cells = [i for i, c in enumerate(cells) if "KERNEL_SOURCES = []\n" in "".join(c.get("source", []))]
    if len(loop_cells) != 1 or len(kernel_cells) != 1:
        raise SystemExit(f"base notebook changed: setup loop in {loop_cells}, KERNEL_SOURCES in {kernel_cells}")
    for index, old, new in ((loop_cells[0], SETUP_LOOP, PATCHED_LOOP),
                            (kernel_cells[0], "KERNEL_SOURCES = []\n", f"KERNEL_SOURCES = [{TRAIN_KERNEL!r}]\n")):
        source = "".join(cells[index]["source"])
        if source.count(old) != 1:
            raise SystemExit(f"cell {index}: {old.strip()!r} is not unique")
        cells[index]["source"] = source.replace(old, new).splitlines(keepends=True)
        cells[index]["outputs"], cells[index]["execution_count"] = [], None
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            if source.lstrip().startswith(("!", "%")):
                continue
            compile(source.replace("await ", ""), f"cell {index}", "exec")
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)})
    notebook["cells"] = cells

    base_meta = json.loads(BASE_METADATA.read_text(encoding="utf-8"))
    meta = json.loads(METADATA.read_text(encoding="utf-8"))
    for key in ("dataset_sources", "model_sources", "competition_sources", "docker_image", "machine_shape",
                "enable_gpu", "enable_internet"):
        if meta.get(key) != base_meta.get(key):
            raise SystemExit(f"kernel-metadata {key} differs from the Corvid notebook's: {meta.get(key)!r}")
    if meta.get("kernel_sources") != [TRAIN_KERNEL] or meta.get("code_file") != OUT.name:
        raise SystemExit("kernel-metadata must attach exactly the training kernel and name this notebook")
    if not meta.get("id", "").startswith("nancyadhiambo/"):
        raise SystemExit("the evaluation runs on the teammate account's quota")

    # ASCII-escaped: the Kaggle CLI on Windows reads the notebook with the locale codec (cp1252), and a
    # raw non-ASCII character from the base notebook made the first push fail with "'charmap' codec
    # can't decode byte 0x9d". The Corvid notebook stays pushable the same way.
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}: {len(cells)} cells; setup patches {[p[0] for p in PATCHES]} verified against "
          f"the bundle and compiled; kernel source {TRAIN_KERNEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
