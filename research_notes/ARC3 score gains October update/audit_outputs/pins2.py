import json, glob, os, re, sys, collections, statistics
sys.stdout.reconfigure(encoding="utf-8")
RUN = sys.argv[1]
# rule truncation
rules = []
for p in sorted(glob.glob(os.path.join(RUN, "artifacts", "*_solved_levels.json"))):
    d = json.load(open(p, encoding="utf-8"))
    for r in d.get("records", []):
        if r.get("rule"): rules.append(r["rule"])
cut = [r for r in rules if not re.search(r"[.!?)\"'”]\s*$", r.strip())]
print(f"rules: {len(rules)}; ending mid-sentence (no terminal punctuation): {len(cut)} ({len(cut)/len(rules):.0%}); at exactly 600 chars: {sum(1 for r in rules if len(r) >= 598)}")
print("  example cut rule tail:", rules[[i for i, r in enumerate(rules) if r in cut][0]][-160:])
# lessons
les = [json.loads(l) for l in open(os.path.join(RUN, "lessons.jsonl"), encoding="utf-8")]
les = [x for x in les if isinstance(x.get("lesson"), str) and x["lesson"].strip()]
print("\nlessons (non-empty):", len(les))
def words(s): return set(re.findall(r"[a-z]{4,}", s.lower()))
W = [words(x["lesson"]) for x in les]
pairs = []
for i in range(len(les)):
    for j in range(i):
        a, b = W[i], W[j]
        if a and b and len(a & b) / len(a | b) >= 0.5:
            pairs.append((j, i))
same_run = sum(1 for j, i in pairs if les[i]["game_run"] == les[j]["game_run"])
print("near-duplicate lesson pairs (Jaccard>=0.5):", len(pairs), "of which within the same game-run:", same_run)
for j, i in pairs[:4]:
    print("  -", les[j]["game_run"], "|", les[j]["lesson"][:140], "\n    ", les[i]["game_run"], "|", les[i]["lesson"][:140])
trunc = [x for x in les if not re.search(r"[.!?)\"'”]\s*$", x["lesson"].strip())]
L = [len(x["lesson"]) for x in les]
print("lessons ending mid-sentence:", len(trunc), f"({len(trunc)/len(les):.0%}); len median {statistics.median(L)} max {max(L)}")
md = [x for x in les if x["lesson"].lstrip().startswith(("*", "#", "\"", "`"))]
print("lessons starting with markdown/quote artifacts:", len(md))
COL = re.compile(r"\b(red|blue|green|yellow|orange|purple|pink|magenta|cyan|gray|grey|white|black)\b|\(\d+, ?\d+\)", re.I)
print("lessons naming a colour or coordinate despite the ask:", sum(1 for x in les if COL.search(x["lesson"])))
# RESET actions per game in benchmark history (automatic resets after game over)
d = json.load(open(os.path.join(RUN, "benchmark.json"), encoding="utf-8"))
res = collections.Counter(); runs = collections.Counter(); runs_with = collections.Counter()
for g in d["game_runs"]:
    gm = g["game_id"].split("-")[0]; runs[gm] += 1
    n = sum(1 for h in g.get("history") or [] if (h.get("action") or {}).get("id") == "RESET")
    res[gm] += n; runs_with[gm] += 1 if n else 0
print("\nRESET actions in history per game (shipping run, 4 passes): game total(runs_with_any)")
print(" ".join(f"{gm}:{res[gm]}({runs_with[gm]})" for gm in sorted(runs)))
print("game-runs with >=1 RESET:", sum(runs_with.values()), "of", sum(runs.values()))
