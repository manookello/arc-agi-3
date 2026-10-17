"""Per-game depth variance across Franzen-stack runs (read-only on the repo)."""
import json, os, re, statistics, collections, sys

ROOT = r"D:\ARC AGI 3\data\run_traces"
RERUN = [  # rerun-profile runs (~242 min/game, all 25 games in flight)
    "franzen_own_v3_4pass", "franzen_solvedmem_truth_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v1",
    "franzen_solvedmem_truth_sched_rerun_v2", "franzen_solvedmem_truth_sched_assay_rerun_v1",
    "franzen_solvedmem_truth_plan_rerun_v1", "franzen_solvedmem_truth_longhist_rerun_v1",
    "franzen_solvedmem_truth_notes_rerun4_v1", "franzen_solvedmem_truth_sched_notes_rerun4_v1",
    "franzen_sched_notes_rawhist_richmem_rerun4_v1", "franzen_sched_notes_seed_rerun4_v1",
    "franzen_sched_notes_temp10_rerun4_v1",
]
EVAL = ["franzen_baseline_eval_v1", "franzen_solvedmem_eval_v1", "franzen_solvedmem_eval_v2",
        "franzen_solvedmem_compact_eval_v1", "franzen_sched_notes_lean_eval_v1"]
SHIP = "franzen_solvedmem_truth_sched_notes_rerun4_v1"

def score(acts, bases, lc, n):
    tot = 0.0; tw = n * (n + 1) // 2; sw = 0
    for i in range(n):
        if i >= lc or i >= len(acts) or not acts[i]:
            continue
        b = bases[i] if bases and i < len(bases) and bases[i] else None
        if b is None: continue
        ls = min(115, (b / acts[i]) ** 2 * 100.0)
        if ls > 0: tot += ls * (i + 1); sw += i + 1
    return min(tot / tw, sw / tw * 100.0) if tw else 0.0

def load(run):
    d = json.load(open(os.path.join(ROOT, run, "benchmark.json"), encoding="utf-8"))
    out = []
    for g in d["game_runs"]:
        m = re.search(r"_p(\d+)\.html", g.get("solver_analysis_html") or "")
        p = int(m.group(1)) if m else -1
        toks = sum(h.get("generated_tokens") or 0 for h in g.get("history") or [])
        # tokens spent on the level that was never cleared (after the last level-up)
        apl = g["actions_per_level"]; lc = g["levels_completed"]
        cleared_actions = sum(apl[:lc])
        hist = g.get("history") or []
        t_last = sum((h.get("generated_tokens") or 0) for h in hist[cleared_actions:])
        out.append(dict(run=run, p=p, game=g["game_id"].split("-")[0], lc=lc, n=g["number_of_levels"],
                        fs=g["final_score"], apl=apl, base=g["base_actions_per_level"], toks=toks,
                        t_stuck=t_last if lc < g["number_of_levels"] else 0, nhist=len(hist),
                        rescore=score(apl, g["base_actions_per_level"], lc, g["number_of_levels"])))
    return out

runs = {r: load(r) for r in RERUN + EVAL if os.path.exists(os.path.join(ROOT, r, "benchmark.json"))}

# sanity: per-pass score = mean final_score over 25 games?
print("== per-run summary (mean per-pass score, levels/pass, passes) ==")
for r, rows in runs.items():
    by_p = collections.defaultdict(list)
    for x in rows: by_p[x["p"]].append(x)
    sc = [sum(x["fs"] for x in v) / len(v) * 1 for v in by_p.values()]
    lv = [sum(x["lc"] for x in v) for v in by_p.values()]
    mism = sum(1 for x in rows if abs(x["fs"] - x["rescore"]) > 0.05)
    print(f"{r:48s} passes={len(by_p)} games/pass={[len(v) for v in by_p.values()]} score/pass={[round(s,2) for s in sc]} "
          f"levels/pass={lv} rescore_mismatch={mism}")

def table(pool_runs, label):
    rows = [x for r in pool_runs for x in runs[r]]
    games = sorted({x["game"] for x in rows})
    npass = len({(x["run"], x["p"]) for x in rows})
    print(f"\n== {label}: {npass} passes, {len(rows)} game-runs ==")
    print("game  n  depth: min/med/max  mean  sd   P(0)  dist                       meanScore  gain_to_med  gain_to_max  tokM/run stuckTokShare")
    tot_med = tot_max = 0.0
    res = {}
    for gm in games:
        xs = [x for x in rows if x["game"] == gm]
        d = [x["lc"] for x in xs]
        n = xs[0]["n"]
        med = statistics.median_low(d) if len(d) % 2 == 0 else statistics.median(d)
        med = int(med)
        # empirical value of reaching depth k: mean final score of runs that ended exactly at k
        val = {}
        for k in set(d):
            val[k] = statistics.mean(x["fs"] for x in xs if x["lc"] == k)
        gain_med = statistics.mean(max(0.0, val[med] - x["fs"]) if x["lc"] < med else 0.0 for x in xs)
        mx = max(d)
        gain_max = statistics.mean(max(0.0, val[mx] - x["fs"]) for x in xs)
        dist = collections.Counter(d)
        ds = " ".join(f"{k}:{dist[k]}" for k in sorted(dist))
        sd = statistics.pstdev(d)
        tok = statistics.mean(x["toks"] for x in xs) / 1e6
        stuck = sum(x["t_stuck"] for x in xs) / max(1, sum(x["toks"] for x in xs))
        tot_med += gain_med; tot_max += gain_max
        res[gm] = dict(n=n, min=min(d), med=med, max=mx, sd=sd, p0=d.count(0) / len(d), dist=ds,
                       ms=statistics.mean(x["fs"] for x in xs), gmed=gain_med, gmax=gain_max)
        print(f"{gm:5s} {n:2d}   {min(d)}/{med}/{mx}            {statistics.mean(d):4.2f} {sd:4.2f} {d.count(0)/len(d):4.2f}  {ds:26s} {res[gm]['ms']:7.2f}   {gain_med/25:7.3f}     {gain_max/25:7.3f}    {tok:5.2f}   {stuck:4.2f}")
    print(f"TOTAL per-pass score gain (mean over 25 games) if every run below median reached median: +{tot_med/25:.2f}; "
          f"if every run reached best-observed depth: +{tot_max/25:.2f}")
    return res

r_ship = table([SHIP], "shipping arm sched+notes rerun4 (4 passes)")
fam = [r for r in RERUN if r in runs]
r_fam = table(fam, "all rerun-profile Franzen-stack runs (pooled)")
# lottery/floor classification on the pooled family
print("\n== classification on pooled rerun family ==")
floor = [g for g, v in r_fam.items() if v["max"] == 0]
near_floor = [g for g, v in r_fam.items() if v["max"] > 0 and v["p0"] >= 0.75]
lottery = sorted([g for g, v in r_fam.items() if (v["max"] - v["min"]) >= 3 or v["sd"] >= 1.0], key=lambda g: -r_fam[g]["gmed"])
solid = [g for g, v in r_fam.items() if v["min"] == v["n"]]
print("floor (0 levels in every run):", floor)
print("near-floor (0 levels in >=75% of runs):", [(g, round(r_fam[g]['p0'], 2), r_fam[g]['dist']) for g in near_floor])
print("lottery (range>=3 or sd>=1):", [(g, r_fam[g]['dist'], round(r_fam[g]['gmed']/25, 2)) for g in lottery])
print("always fully solved:", solid)
print("lottery share of median-gain:", round(sum(r_fam[g]['gmed'] for g in lottery) / max(1e-9, sum(v['gmed'] for v in r_fam.values())), 3))

# How much score is in the floor games' level 1 alone (weight 1/T of 100)
print("\n== value of clearing level 1 on floor/near-floor games (at baseline pace) ==")
for g in floor + [x for x in near_floor]:
    n = r_fam[g]["n"]
    print(g, "n_levels", n, "level-1 worth (pts/game at 100%)", round(100 / (n * (n + 1) / 2), 2), "-> per-pass", round(100 / (n * (n + 1) / 2) / 25, 3))
