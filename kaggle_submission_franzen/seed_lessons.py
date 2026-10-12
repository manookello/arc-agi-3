"""Build lever `seednotes`' dataset: the general lessons that several different games taught the model.

    python kaggle_submission_franzen/seed_lessons.py              # review: the top candidates and their support
    python kaggle_submission_franzen/seed_lessons.py --write      # seed_lessons/seed_lessons.json

Input: RUN_DIR/lessons.jsonl from harvest_lessons.py, for every run in RUNS. Most lessons belong to one game (ar25's
are all about mirrors), so a lesson's generality is measured, not judged: its SUPPORT is the number of distinct game
codes on which the model wrote a similar lesson (TF-IDF cosine >= SIM over stemmed content words). Candidates must be
complete (under the lever's 240-char cut) and must have reached the visible reply. They are ranked by support; one
that resembles a lesson already picked (cosine >= DISTINCT) is skipped. Each seed carries every game code that
supports it, and the lever
never shows a seed to those games, so on the public 25 a game cannot read what it taught (the scored rerun's games
are all new, so they see every seed).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACES = HERE.parent / "data" / "run_traces"
RUNS = ("franzen_solvedmem_truth_notes_rerun4_v1", "franzen_solvedmem_truth_sched_notes_rerun4_v1")
OUT_DIR = HERE / "seed_lessons"
OUT_FILE = "seed_lessons.json"
# Cosine at which two lessons count as the same lesson. Read off 3,090 cross-game pairs (sched+notes, 2026-10-11):
# at 0.20-0.25 nearly every pair states one lesson twice (selection toggles; reading the animation timeline; bitmask
# set cover), at 0.16-0.20 about half do, below 0.16 few.
SIM = 0.20
# A seed must stay below this against every seed picked before it. Word overlap misses paraphrase: at 0.15 three of
# the top seven were "a click may only change which object the controls drive"; at 0.10 two of the top six are.
DISTINCT = 0.10
COUNT = 12          # seeds written (the lever shows the first 6 a game may see)
MIN_SUPPORT = 3     # distinct game codes
CUT = 240           # solved_levels.NOTE_CHARS: a lesson this long was cut mid-sentence
STOP = set("""a an the and or but if then than that this these those there their them they it its is are was were be
been being to of in on at by for with from as into onto over under about after before when while where which who whom
what why how all any each every some many more most less least other another same such only just not no nor so too very
can could may might must should would will shall do does did done have has had having you your yours one two three use
used using game games level levels""".split())


def stem(word: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def terms(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3 and w not in STOP]


def load() -> list[dict]:
    rows = []
    for run in RUNS:
        path = TRACES / run / "lessons.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("lesson"):
                rows.append({**row, "run": run})
    return rows


def vectors(texts: list[str]) -> list[dict[str, float]]:
    docs = [Counter(terms(t)) for t in texts]
    df = Counter(term for d in docs for term in d)
    n = len(docs)
    out = []
    for d in docs:
        v = {t: (1 + math.log(c)) * math.log(n / df[t]) for t, c in d.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out.append({t: x / norm for t, x in v.items()})
    return out


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


def select(rows: list[dict]) -> list[dict]:
    # one row per distinct lesson text; the games and passes that wrote it
    by_key: dict[str, dict] = {}
    for r in rows:
        key = re.sub(r"[^a-z0-9]", "", r["lesson"].lower())
        # markdown the model wrapped the line in ("** When a ..."); the cut test below still reads the raw length
        text = re.sub(r"^[\s*_`]+|[\s*_`]+$", "", r["lesson"])
        entry = by_key.setdefault(key, {"text": text, "raw_len": len(r["lesson"]), "games": set(),
                                        "in_content": False, "runs": set()})
        entry["games"].add(r["game"])
        entry["runs"].add(r["game_run"])
        entry["in_content"] = entry["in_content"] or bool(r.get("in_content"))
    lessons = list(by_key.values())
    vecs = vectors([l["text"] for l in lessons])
    # the games behind each lesson's near-duplicates (its own included)
    index = defaultdict(list)
    for i, v in enumerate(vecs):
        for t in v:
            index[t].append(i)
    for i, (lesson, v) in enumerate(zip(lessons, vecs)):
        near = {j for t in v for j in index[t]}
        lesson["similar"] = [j for j in near if cosine(v, vecs[j]) >= SIM]
        lesson["support_games"] = sorted(set().union(*(lessons[j]["games"] for j in lesson["similar"])))
    candidates = [i for i, l in enumerate(lessons)
                  if l["raw_len"] < CUT and l["in_content"] and len(l["support_games"]) >= MIN_SUPPORT]
    candidates.sort(key=lambda i: (-len(lessons[i]["support_games"]), -len(lessons[i]["similar"]), lessons[i]["text"]))
    picked: list[int] = []
    for i in candidates:
        if all(cosine(vecs[i], vecs[j]) < DISTINCT for j in picked):
            picked.append(i)
    return [{"text": lessons[i]["text"], "games": lessons[i]["support_games"],
             "support": len(lessons[i]["support_games"]), "similar": len(lessons[i]["similar"])} for i in picked]


def render(seeds: list[dict]) -> str:
    """seed_lessons.json, exactly as the dataset carries it."""
    doc = {"method": " ".join(__doc__.split("\n\n")[2].split()), "runs": list(RUNS), "sim": SIM,
           "lessons": [{"text": s["text"], "games": s["games"], "support": s["support"]} for s in seeds[:COUNT]]}
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--show", type=int, default=30)
    args = parser.parse_args()
    rows = load()
    seeds = select(rows)
    print(f"{len(rows)} lesson rows from {len({r['game_run'] for r in rows})} game-runs, "
          f"{len({r['game'] for r in rows})} games; {len(seeds)} distinct candidates with support >= {MIN_SUPPORT}")
    for k, s in enumerate(seeds[:args.show], 1):
        print(f"{k:2d}. support {s['support']:2d} games, {s['similar']:3d} similar | {s['text']}")
    if args.write:
        OUT_DIR.mkdir(exist_ok=True)
        (OUT_DIR / OUT_FILE).write_text(render(seeds), encoding="utf-8")
        print(f"wrote {OUT_DIR / OUT_FILE} ({min(COUNT, len(seeds))} lessons)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
