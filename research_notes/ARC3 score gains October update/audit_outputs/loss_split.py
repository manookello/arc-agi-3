"""Split each game's lost points into 'levels never reached' vs 'reached but slower than baseline'."""
import json, os, statistics, collections, sys
sys.path.insert(0, os.path.dirname(__file__))
ROOT = r"D:\ARC AGI 3\data\run_traces"
RUNS = sys.argv[1:] or ["franzen_solvedmem_truth_sched_notes_rerun4_v1"]
rows = []
for r in RUNS:
    d = json.load(open(os.path.join(ROOT, r, "benchmark.json"), encoding="utf-8"))
    for g in d["game_runs"]:
        n = g["number_of_levels"]; k = g["levels_completed"]; tw = n * (n + 1) / 2
        cap = 100 * k * (k + 1) / 2 / tw
        # per-level efficiency of cleared levels
        effs = [min(1.15, (b / a) ** 2) if a else 0 for a, b in zip(g["actions_per_level"][:k], g["base_actions_per_level"][:k])]
        rows.append(dict(game=g["game_id"].split("-")[0], n=n, k=k, fs=g["final_score"], cap=cap, effs=effs))
npass = len(rows) / 25
games = sorted({x["game"] for x in rows})
tot_unreached = tot_slow = 0
print("game  meanScore  lost_unreached/pass  lost_slow/pass  meanLevelEff(cleared)")
for gm in games:
    xs = [x for x in rows if x["game"] == gm]
    un = sum(100 - x["cap"] for x in xs) / len(xs) / 25
    sl = sum(x["cap"] - x["fs"] for x in xs) / len(xs) / 25
    e = [v for x in xs for v in x["effs"]]
    tot_unreached += un; tot_slow += sl
    print(f"{gm:5s} {statistics.mean(x['fs'] for x in xs):7.2f}   {un:6.2f}   {sl:6.2f}   {statistics.mean(e) if e else float('nan'):.2f} (n={len(e)}, <1.0: {sum(1 for v in e if v < 1.0)})")
print(f"per-pass points lost: unreached levels {tot_unreached:.2f}, slower-than-baseline on reached levels {tot_slow:.2f}; passes={npass}")
