"""Static checks on the built probe notebook, run before every push.

Eight probe runs have died on configuration mistakes, several of which were visible in the
notebook without a GPU. This catches that class: cells present, the intended experiment actually
encoded, and no name used before the cell that defines it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NB = Path(__file__).resolve().parent / "ttt_probe.ipynb"
cells = [c["source"] for c in json.loads(NB.read_text(encoding="utf-8"))["cells"]]
joined = "\n".join(cells)
fails: list[str] = []


def want(label: str, cond: bool) -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {label}")
    if not cond:
        fails.append(label)


print(f"{NB.name}: {len(cells)} cells")

want("boot matrix present", "MATRIX = [" in joined)
want("tries LoRA first", joined.index('"lora"') < joined.index('"nolora"'))
want("no-LoRA control included", '"nolora"' in joined)
want("eager fallback included", "--enforce-eager" in joined)
want("uses production arg set", "qwen3_coder" in joined and "--enable-prefix-caching" in joined)
want("production env vars set", "TRANSFORMERS_NO_TORCHVISION" in joined)
# Only code counts here: the phrase legitimately appears in a comment explaining that production
# does NOT pass the flag, and matching that would be a false positive.
code_only = "\n".join(l for l in joined.splitlines() if not l.lstrip().startswith("#"))
want("no --gpu-memory-utilization override", "gpu-memory-utilization" not in code_only)
want("synthetic adapter built", "synth_adapter" in joined)
want("hot-load actually generates", "GENERATED THROUGH ADAPTER" in joined)
want("Path A not re-run (settled in run 8)", "dequantize" not in joined)
want("libcuda linker fix retained", "/usr/local/nvidia/lib64" in joined)

# Cross-cell definition order: a name defined in a later cell than it is used is a run-killer.
for name, needle in (("PORT", "PORT = 1234"), ("FP8", "FP8 = None"),
                     ("RESULT", "RESULT = {"), ("vram", "def vram(")):
    define = next((i for i, s in enumerate(cells) if needle in s), None)
    uses = [i for i, s in enumerate(cells) if name in s and i != define]
    want(f"{name} defined (cell {define}) before all uses {uses}",
         define is not None and all(u > define for u in uses))

for i, src in enumerate(cells):
    try:
        compile(src, f"cell{i}", "exec")
    except SyntaxError as exc:
        want(f"cell {i} compiles ({exc})", False)

print()
print("FAILURES: " + ", ".join(fails) if fails else "all checks passed")
sys.exit(1 if fails else 0)
