"""Diff public competition notebooks against Franzen's sha-pinned Milestone 2 notebook.

    python kaggle_submission_franzen/public_notebooks.py [notebooks/public_2810] [--lines 40]

For each pulled notebook (one directory per kernel, from `kaggle kernels pull -m`): the scores its own text
claims, whether every code cell is byte-identical to Franzen's (a copy, whose LB spread is pure luck), and if not,
which cells changed. Then the changed lines: notebook-level config (setup env, CFG, bm settings) and the embedded
harness patch.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_notebook as bn  # noqa: E402

SCORE = re.compile(r"(?:LB|lb|leaderboard|Leaderboard|public|Public|score|Score)[^\n]{0,40}?\b([1-9]\d\.\d{1,2})\b"
                   r"|\b([1-9]\d\.\d{1,2})\b[^\n]{0,25}?(?:LB|lb|leaderboard|public score|Public Score)")


def cells(path: Path) -> tuple[list[str], list[str]]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = [bn.cell_text(c) for c in nb["cells"] if c.get("cell_type") == "code"]
    md = [bn.cell_text(c) for c in nb["cells"] if c.get("cell_type") == "markdown"]
    return code, md


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=str(bn.REPO_ROOT / "notebooks" / "public_2810"))
    parser.add_argument("--lines", type=int, default=40, help="changed lines shown per notebook")
    args = parser.parse_args()
    ref = bn.code_cells(bn.load_upstream())
    ref_all = "\n".join(ref)
    for d in sorted(Path(args.root).iterdir()):
        nbs = list(d.glob("*.ipynb"))
        if not nbs:
            continue
        code, md = cells(nbs[0])
        text = "\n".join(md) + "\n" + nbs[0].stem
        claims = sorted({m.group(1) or m.group(2) for m in SCORE.finditer(text)}, key=float, reverse=True)
        same = [c for c in code if c in ref]
        verdict = ("COPY (every code cell byte-identical to Franzen v1)" if code == ref
                   else f"{len(same)}/{len(code)} code cells identical to Franzen ({len(ref)} in his)")
        print(f"\n=== {d.name}\n    claims: {', '.join(claims[:8]) or '-'}\n    {verdict}")
        if code == ref:
            continue
        mine = "\n".join(code)
        diff = [ln for ln in difflib.unified_diff(ref_all.splitlines(), mine.splitlines(), lineterm="", n=0)
                if ln[:1] in "+-" and not ln.startswith(("+++", "---")) and ln[1:].strip()]
        added = sum(1 for ln in diff if ln.startswith("+"))
        removed = len(diff) - added
        print(f"    changed lines: +{added} / -{removed}")
        for ln in diff[:args.lines]:
            print("      " + ln[:150])
        if len(diff) > args.lines:
            print(f"      ... {len(diff) - args.lines} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
