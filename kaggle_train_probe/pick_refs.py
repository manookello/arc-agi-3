"""Rendered prompt length of every G0-F state, and the ones nearest the probe's targets (5K / 15K / 25K tokens).

    python kaggle_train_probe/pick_refs.py [data/g0f/kaggle_states/states.jsonl]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render  # noqa: E402

STATES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data/g0f/kaggle_states/states.jsonl"
TARGETS = (5000, 15000, 25000)


def lengths(path: Path = STATES) -> dict[str, int]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(render.TOKENIZER_DIR / "tokenizer.json"))
    template = render.load_template()
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            state = json.loads(line)
            out[state["id"]] = render.count_tokens(render.render(state["request"], template), tok)[0]
    return out


if __name__ == "__main__":
    n = lengths()
    for target in TARGETS:
        best = sorted(n.items(), key=lambda kv: abs(kv[1] - target))[:3]
        print(target, best)
