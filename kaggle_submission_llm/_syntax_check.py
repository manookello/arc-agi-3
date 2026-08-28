"""Syntax-only sanity check of every code cell before spending Kaggle GPU
time on this notebook. Cannot exercise runtime behavior (needs the real GPU,
vLLM, and 36GB model weights), but catches copy/paste or JSON-roundtrip
corruption early."""

import ast
import json
from pathlib import Path

nb = json.loads((Path(__file__).resolve().parent / "arc_agi_3_duck_llm_solver.ipynb").read_text())
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

errors = []
for i, cell in enumerate(code_cells):
    source = "".join(cell["source"])
    try:
        compile(source, f"<cell {i}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    except SyntaxError as e:
        errors.append((i, e, source))

if errors:
    for i, e, source in errors:
        print(f"--- Cell {i}: {e} ---")
        print(source)
    raise SystemExit(f"{len(errors)} cell(s) failed to parse")

print(f"All {len(code_cells)} code cells parse cleanly.")
