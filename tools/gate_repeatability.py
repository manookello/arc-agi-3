"""Is the SFT behavioural gate repeatable? Compare two proxy runs model by model, prompt by prompt.

Usage: `python tools/gate_repeatability.py OLD/proxy_report.json NEW/proxy_report.json`

Both runs decode greedily, so the same model on the same prompt "should" give the same answer. If it
does not, the disagreement rate between two runs of one model is the instrument's own noise floor, and
any adapter-vs-base delta smaller than it is unreadable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: Path) -> dict[tuple[str, str], dict]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {(r["model"], r["id"]): r for r in report["results"] if "error" not in r}


def main() -> int:
    old, new = (load(Path(p)) for p in sys.argv[1:3])
    for model in sorted({m for m, _ in old} & {m for m, _ in new}):
        shared = sorted(i for m, i in old if m == model and (model, i) in new)
        if not shared:
            continue
        a = [old[(model, i)]["acts"] for i in shared]
        b = [new[(model, i)]["acts"] for i in shared]
        flips = sum(x != y for x, y in zip(a, b))
        print("%-22s shared %3d | act share %.1f%% -> %.1f%% (%+.1f pp) | disagree on %d (%.1f%%)"
              % (model, len(shared), 100 * sum(a) / len(a), 100 * sum(b) / len(b),
                 100 * (sum(b) - sum(a)) / len(a), flips, 100 * flips / len(shared)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
