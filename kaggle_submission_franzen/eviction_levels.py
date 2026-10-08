"""Do the hard levels lose their own history to trims? Map each eviction in a request log to the level it hit.

    python kaggle_submission_franzen/eviction_levels.py data/run_traces/<run>

Uses <game>_p0_requests.jsonl (an eviction = the message count falling between consecutive requests) and pass 0
of benchmark.json (actions_per_level, per-action generated tokens). A mid-level eviction is one where the level
did not change between the two requests. For each level: cleared or not, mid-level evictions, the tokens spent on
it, and the tokens spent after its first mid-level eviction.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
run = Path(sys.argv[1])
bench = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
p0 = {}
for gr in bench["game_runs"]:
    p0.setdefault(gr["game_id"], gr)  # first occurrence = pass 0


def level_of(actions_taken: int, per_level: list[int], done: int) -> int:
    acc = 0
    for lvl, n in enumerate(per_level[:done]):
        acc += n
        if actions_taken < acc:
            return lvl
    return done


agg = {"cleared": [0, 0, 0, 0], "frontier": [0, 0, 0, 0]}  # levels, levels w/ evict, tokens, tokens after evict
for log in sorted(run.glob("*_p0_requests.jsonl")):
    gid = log.name.split("_p0")[0]
    gr = p0[gid]
    per_level, done = list(gr["actions_per_level"]), int(gr["levels_completed"])
    tok = [int(h.get("generated_tokens") or 0) for h in gr["history"]]
    evicts = {}  # level -> list of actions_taken at mid-level evictions
    prev_n, prev_lvl = None, None
    with log.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            n = len(row.get("messages") or [])
            taken = max(int(row.get("action") or 1) - 1, 0)
            lvl = level_of(taken, per_level, done)
            if prev_n is not None and n < prev_n and lvl == prev_lvl:
                evicts.setdefault(lvl, []).append(taken)
            prev_n, prev_lvl = n, lvl
    start = 0
    parts = []
    for lvl in range(min(done + 1, len(per_level))):
        n_act = per_level[lvl] if lvl < done else len(tok) - start
        spent = sum(tok[start:start + n_act])
        ev = evicts.get(lvl, [])
        after = sum(tok[ev[0]:start + n_act]) if ev else 0
        kind = "cleared" if lvl < done else "frontier"
        a = agg[kind]
        a[0] += 1
        a[1] += bool(ev)
        a[2] += spent
        a[3] += after
        if ev or kind == "frontier":
            parts.append(f"L{lvl + 1}{'*' if kind == 'frontier' else ''} {spent // 1000}k tok, {len(ev)} evict")
        start += n_act
    print(f"{gid[:4]} done {done}/{gr['number_of_levels']}: " + "; ".join(parts))
for kind, (lv, lv_ev, spent, after) in agg.items():
    print(f"{kind:9s} levels {lv:3d}, with a mid-level eviction {lv_ev:3d} ({lv_ev / max(lv, 1):.0%}); "
          f"tokens {spent / 1e6:.2f}M, spent after the level's first eviction {after / 1e6:.2f}M "
          f"({after / max(spent, 1):.0%})")
