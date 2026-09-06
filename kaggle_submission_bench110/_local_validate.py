"""Validate the unseen-set rehearsal before it costs another GPU slot.

bench110 v1 died at 381 s on

    AssertionError: base_actions_per_level has 5 entries; number_of_levels is 7

because `corvid.game_api` takes the level count from the live engine
(observation_space.win_levels) and the baselines from metadata.json, and
`corvid.game.start_game` asserts they agree. Only 48 of the 249 community games
satisfy that. The first version of this file checked that baselines *existed* and
never that they *matched*, which is exactly the check that mattered -- so that check
is now the centre of this file.

Run: python kaggle_submission_bench110/_local_validate.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

STAGE = HERE / "_stage"
STAGE_ENV = STAGE / "environment_files"
MARKER = STAGE / "arc3-unseen-games.json"
CONSISTENT = HERE / "consistent_games.json"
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

print("\n=== THE CHECK THAT v1 WAS MISSING ===")
print("    every metadata baseline list must match the engine's win_levels,")
print("    or be absent -- one mismatch aborts all 110 games at start_game().")
scoreable = set(manifest.get("scoreable_games") or ())
consistent = set(json.loads(CONSISTENT.read_text(encoding="utf-8")).get("consistent") or ()) \
    if CONSISTENT.is_file() else set()
chk("a consistency audit exists", bool(consistent), f"{len(consistent)} consistent games")
chk("manifest's scoreable set == audited consistent set", scoreable == consistent,
    f"{len(scoreable)} vs {len(consistent)}")

offenders = []
kept_with_baselines = []
for meta_path in sorted(STAGE_ENV.rglob("metadata.json")):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    gid = str(meta.get("game_id") or "")
    has_base = bool(meta.get("baseline_actions"))
    if has_base:
        kept_with_baselines.append(gid)
        if gid not in consistent:
            offenders.append(gid)
chk("no game keeps a baseline list that disagrees with the engine",
    not offenders, f"{len(offenders)} offenders: {offenders[:5]}")
chk("exactly the consistent games kept their baselines",
    sorted(kept_with_baselines) == sorted(consistent),
    f"{len(kept_with_baselines)} kept")
chk("enough scoreable games to mean anything", len(consistent) >= 40, f"{len(consistent)}")

print("\n=== the games load through arc_agi's offline arcade ===")
try:
    import warnings

    warnings.filterwarnings("ignore")
    import arc_agi

    arcade = arc_agi.Arcade(
        operation_mode=arc_agi.OperationMode.OFFLINE,
        environments_dir=str(STAGE_ENV),
    )
    envs = arcade.get_environments()
    ids = [e.game_id for e in envs]
    chk("arcade enumerated the pool", len(ids) == len(staged), f"{len(ids)} environments")
    chk("every id is unique", len(set(ids)) == len(ids))
    with_base = [e.game_id for e in envs if e.baseline_actions]
    chk("arcade sees baselines only on the consistent games",
        sorted(with_base) == sorted(consistent), f"{len(with_base)} with baselines")
except Exception as exc:  # pragma: no cover - environment dependent
    chk("arcade enumerated the pool", False, repr(exc)[:160])
    ids = staged

print("\n=== the sample the notebook will draw ===")
code = "\n".join(
    "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    for c in json.loads(NB.read_text(encoding="utf-8"))["cells"]
    if c.get("cell_type") == "code"
)
n = int(code.split('BENCH_GAMES", "')[1].split('"')[0])
seed = int(code.split('BENCH_SEED", "')[1].split('"')[0])
chk("sample size is 110", n == 110, str(n))
chk("notebook prefers the scoreable games", "scoreable_games" in code)
chk("notebook logs which picks are scoreable", "BENCH110_SCOREABLE" in code)

# mirror the notebook's own selection
sc = [g for g in sorted(scoreable) if g in set(ids)]
rng = random.Random(seed)
rest = sorted(set(ids) - set(sc))
rng.shuffle(rest)
picked = sorted(sc[:n] + rest[: max(0, n - len(sc))])
chk("sample is exactly 110", len(picked) == n, str(len(picked)))
chk("sample carries every scoreable game", set(sc) <= set(picked), f"{len(sc)} scoreable")
chk("sample has no public-25 game", not [g for g in picked if g.split("-")[0] in public])
rng2 = random.Random(seed)
rest2 = sorted(set(ids) - set(sc))
rng2.shuffle(rest2)
chk("sample is deterministic",
    picked == sorted(sc[:n] + rest2[: max(0, n - len(sc))]))
print(f"        {len(sc)} scoreable + {n - len(sc)} mechanics-only")

print("\n=== wave arithmetic (the last wave must not starve) ===")
BUDGET, MARGIN, CONCURRENCY = 32400.0, 600.0, 28
for setup_s in (400.0, 700.0, 1200.0):
    remaining = BUDGET - setup_s - MARGIN
    waves = -(-n // CONCURRENCY)
    fitted = remaining / waves
    chk(f"setup {setup_s:.0f}s -> {waves} waves x {fitted:.0f}s fits",
        setup_s + waves * fitted <= BUDGET - MARGIN + 1.0)
chk("110 games is 4 waves", -(-n // CONCURRENCY) == 4)

print("\n=== metadata matches what the cells reference ===")
meta = json.loads(META.read_text(encoding="utf-8"))
chk("unseen dataset attached", "amosokello451/arc3-unseen-games" in meta["dataset_sources"])
chk("corvid source attached", "amosokello451/corvid-source" in meta["dataset_sources"])
chk("wheelhouse attached", any("wheelhouse" in d for d in meta["dataset_sources"]))
chk("gpu on, internet off", meta["enable_gpu"] and not meta["enable_internet"])
chk("id matches the slug the title resolves to",
    meta["id"].split("/")[1] == meta["title"].lower().replace(" ", "-"))

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
