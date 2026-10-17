"""Audit pinned rules (artifacts/*_solved_levels.json) and cross-game lessons (lessons.jsonl). Read-only."""
import json, glob, os, re, sys, collections, statistics
sys.stdout.reconfigure(encoding="utf-8")
RUN = sys.argv[1]
recs = []
for p in sorted(glob.glob(os.path.join(RUN, "artifacts", "*_solved_levels.json"))):
    d = json.load(open(p, encoding="utf-8"))
    gr = os.path.basename(p).split("_solved")[0]
    for r in d.get("records", []):
        recs.append(dict(gr=gr, game=gr.split("-")[0], level=r.get("level"), rule=r.get("rule") or "", n=r.get("n_actions")))
rules = [r for r in recs if r["rule"]]
L = [len(r["rule"]) for r in rules]
print("records", len(recs), "with rule", len(rules), "rule len median", statistics.median(L), "max", max(L))
for cut in (400, 500, 600, 800):
    print(f"  rules longer than {cut} chars: {sum(1 for x in L if x > cut)} ({sum(1 for x in L if x > cut)/len(L):.0%})")
# absolute / over-general claims in rules
ABS = re.compile(r"\b(always|never|only|must|every|all|cannot|can't|impossible)\b", re.I)
print("rules containing absolute words:", sum(1 for r in rules if ABS.search(r["rule"])), "of", len(rules))
# contradictions within a game-run: later rule says an earlier assumption was wrong
CORR = re.compile(r"(wrongly|was wrong|turned out|not as (in|on) level|unlike (in )?level|contrary|did NOT|instead of|rather than (the )?(previous|level))", re.I)
corr = [r for r in rules if CORR.search(r["rule"]) and r["level"] and r["level"] >= 2]
print("rules (level>=2) that record a correction of earlier belief:", len(corr), "of", sum(1 for r in rules if r['level'] and r['level'] >= 2))
for r in corr[:12]:
    m = CORR.search(r["rule"])
    print(f"  {r['gr']} L{r['level']}: ...{r['rule'][max(0, m.start()-220): m.end()+160]}...")
# lessons
les = [json.loads(l) for l in open(os.path.join(RUN, "lessons.jsonl"), encoding="utf-8")]
print("\nlessons", len(les), "distinct game-runs", len({x['game_run'] for x in les}))
def words(s): return set(re.findall(r"[a-z]{4,}", s.lower()))
dups = 0; pairs = []
W = [words(x["lesson"]) for x in les]
for i in range(len(les)):
    for j in range(i):
        a, b = W[i], W[j]
        if a and b and len(a & b) / len(a | b) >= 0.5:
            dups += 1; pairs.append((les[j]["lesson"][:150], les[i]["lesson"][:150], les[i]['game_run'], les[j]['game_run']))
print("near-duplicate lesson pairs (Jaccard>=0.5):", dups)
for a, b, g1, g2 in pairs[:5]:
    print("  -", g2, "|", a, "\n   ", g1, "|", b)
trunc = [x for x in les if not re.search(r"[.!?)\"'”]\s*$", x["lesson"].strip())]
print("lessons without terminal punctuation (likely cut):", len(trunc), f"({len(trunc)/len(les):.0%})", "len median", statistics.median(len(x['lesson']) for x in les), "max", max(len(x['lesson']) for x in les))
md = [x for x in les if x["lesson"].lstrip().startswith(("*", "#", "\"", "`"))]
print("lessons starting with markdown/quote artifacts:", len(md))
COL = re.compile(r"\b(red|blue|green|yellow|orange|purple|pink|magenta|cyan|gray|grey|white|black)\b|\(\d+, ?\d+\)", re.I)
print("lessons that mention a colour or coordinate despite the ask:", sum(1 for x in les if COL.search(x["lesson"])))
