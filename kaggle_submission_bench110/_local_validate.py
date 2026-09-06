"""Validate the 110-game rehearsal before it costs a 9-hour GPU slot.

Checks the three things that would waste the run if wrong: the games actually load
through arc_agi's offline arcade, the sample is exactly 110 unseen games and is
deterministic, and the wall-clock guard's own arithmetic lands four waves inside the
budget rather than starving the last one.

Run: python kaggle_submission_bench110/_local_validate.py
"""
from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

STAGE_ENV = HERE / "_stage" / "environment_files"
MARKER = HERE / "_stage" / "arc3-unseen-games.json"
NB = HERE / "arc3-bench110.ipynb"
META = HERE / "kernel-metadata.json"

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


print("=== the staged bundle ===")
chk("stage exists", STAGE_ENV.is_dir(), str(STAGE_ENV))
manifest = json.loads(MARKER.read_text(encoding="utf-8")) if MARKER.is_file() else {}
staged = sorted(p.name for p in STAGE_ENV.iterdir() if p.is_dir()) if STAGE_ENV.is_dir() else []
chk("249 unseen games staged", len(staged) == 249, f"{len(staged)}")
chk("manifest agrees with disk", manifest.get("games") == len(staged))
public = {p.name.split("-")[0] for p in (REPO / "data" / "environment_files").iterdir() if p.is_dir()}
leaked = sorted(g for g in staged if g.split("-")[0] in public)
chk("no public-25 game leaked in", not leaked, str(leaked))

print("\n=== the games load through arc_agi's offline arcade ===")
try:
    import arc_agi

    arcade = arc_agi.Arcade(
        operation_mode=arc_agi.OperationMode.OFFLINE,
        environments_dir=str(STAGE_ENV),
    )
    envs = arcade.get_environments()
    ids = [e.game_id for e in envs]
    chk("arcade enumerated the pool", len(ids) == len(staged), f"{len(ids)} environments")
    chk("every id is unique", len(set(ids)) == len(ids))
    baselines = {e.game_id: list(e.baseline_actions or []) for e in envs}
    missing_base = [g for g, b in baselines.items() if not b]
    chk("every game exposes baseline_actions", not missing_base,
        f"{len(missing_base)} without" if missing_base else "")
    lv = [len(b) for b in baselines.values() if b]
    if lv:
        print(f"        levels per game: min {min(lv)}  median {sorted(lv)[len(lv)//2]}  max {max(lv)}")
except Exception as exc:  # pragma: no cover - environment dependent
    chk("arcade enumerated the pool", False, repr(exc)[:160])
    ids = staged

print("\n=== the sample the notebook will draw ===")
src = json.loads(NB.read_text(encoding="utf-8"))
code = "\n".join(
    "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    for c in src["cells"] if c.get("cell_type") == "code"
)
seed = int(next(t for t in ast.literal_eval("['" + code.split('BENCH_SEED", "')[1].split('"')[0] + "']")))
n = int(code.split('BENCH_GAMES", "')[1].split('"')[0])
chk("sample size is 110", n == 110, str(n))
picked = sorted(random.Random(seed).sample(sorted(ids), n))
chk("sample is drawable from the pool", len(picked) == n)
chk("sample is deterministic",
    picked == sorted(random.Random(seed).sample(sorted(ids), n)))
chk("sample contains no public-25 game",
    not [g for g in picked if g.split("-")[0] in public])
print(f"        first 8: {', '.join(picked[:8])}")

print("\n=== wave arithmetic (the reason the last wave must not starve) ===")
BUDGET = 32400.0
MARGIN = 600.0
CONCURRENCY = 28
for setup_s in (400.0, 700.0, 1200.0):
    remaining = BUDGET - setup_s - MARGIN
    waves = -(-n // CONCURRENCY)
    fitted = remaining / waves
    ends = setup_s + waves * fitted
    soft_end = BUDGET - MARGIN
    chk(f"setup {setup_s:.0f}s -> {waves} waves x {fitted:.0f}s fits",
        ends <= soft_end + 1.0, f"ends {ends:.0f}s vs soft end {soft_end:.0f}s")
chk("110 games is 4 waves, not 3 or 5", -(-n // CONCURRENCY) == 4)
chk("per-game budget stays in the 25-game run's league",
    6000 <= (BUDGET - 700 - MARGIN) / 4 <= 8200,
    f"{(BUDGET - 700 - MARGIN) / 4:.0f}s vs 7920s on the public 25")

print("\n=== metadata matches what the cells reference ===")
meta = json.loads(META.read_text(encoding="utf-8"))
chk("unseen dataset attached", "amosokello451/arc3-unseen-games" in meta["dataset_sources"])
chk("corvid source attached", "amosokello451/corvid-source" in meta["dataset_sources"])
chk("wheelhouse attached", any("wheelhouse" in d for d in meta["dataset_sources"]))
chk("a model is attached", bool(meta["model_sources"]))
chk("gpu enabled, internet off", meta["enable_gpu"] and not meta["enable_internet"])
chk("right machine", meta["machine_shape"] == "NvidiaRtxPro6000")

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
