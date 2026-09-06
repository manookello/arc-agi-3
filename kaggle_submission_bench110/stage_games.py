"""Stage the unseen community games as a Kaggle dataset.

Why this exists. Every offline number this project has ever produced comes from the
25 games bundled with the competition, and those 25 are the wrong instrument twice
over: they are saturated (18 of 25 are winnable by a repeated ACTION6(0,0) engine
bypass) and their mean is *anti*-correlated with the leaderboard -- r = -0.617 across
our own archive, r = -0.445 across six other teams' self-reported pairs. Our last run
is the demonstration: 4.848 offline, 2.99 on the board.

The scored rerun plays 110 games we have never seen. `poonszesen/arc-interactive-community`
(MIT) carries 252 community environments, 249 of which are not in the public 25. Those
249 are the only generalisation proxy available, and this script packages them so a
Kaggle notebook can play a 110-game sample in exactly the submission's shape.

Run: python kaggle_submission_bench110/stage_games.py [--push -m "..."]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
COMMUNITY = REPO / "data" / "arc_interactive_community" / "environment_files"
PUBLIC25 = REPO / "data" / "environment_files"
STAGE = HERE / "_stage"
DATASET = "amosokello451/arc3-unseen-games"
MARKER = "arc3-unseen-games.json"


def _consistent_games(env_dir: Path) -> set[str]:
    """Game ids whose metadata baselines match the engine's level count.

    Reads win_levels the same way `corvid.game_api` does -- by making the env and
    looking at observation_space -- because that is the number the assert compares
    against. Nothing else in the metadata predicts it.
    """
    cached = HERE / "consistent_games.json"
    if cached.is_file():
        data = json.loads(cached.read_text(encoding="utf-8"))
        return set(data.get("consistent") or ())
    raise SystemExit(
        f"missing {cached.name}. Run first:\n"
        "  python kaggle_submission_bench110/check_levels.py --write\n"
        "(it must run against a freshly staged _stage, before baselines are stripped)"
    )


def game_ids(root: Path) -> set[str]:
    if not root.is_dir():
        raise SystemExit(f"missing: {root}")
    return {p.name for p in root.iterdir() if p.is_dir()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", action="store_true", help="upload a new dataset version")
    parser.add_argument("-m", "--message", default="unseen community games", help="version note")
    args = parser.parse_args()

    community = game_ids(COMMUNITY)
    public = game_ids(PUBLIC25)
    # A community id is a bare slug ("ab01"); a competition id carries a hash suffix
    # ("lf52-271a04aa"). Compare on the slug so the overlap check is real.
    public_slugs = {gid.split("-")[0] for gid in public}
    unseen = sorted(g for g in community if g.split("-")[0] not in public_slugs)
    overlap = sorted(g for g in community if g.split("-")[0] in public_slugs)

    print(f"community games : {len(community)}")
    print(f"public-25 slugs : {len(public_slugs)}")
    print(f"overlap removed : {len(overlap)}  {overlap}")
    print(f"UNSEEN staged   : {len(unseen)}")
    if len(unseen) < 110:
        raise SystemExit(f"need at least 110 unseen games, have {len(unseen)}")

    if STAGE.exists():
        shutil.rmtree(STAGE)
    dest = STAGE / "environment_files"
    dest.mkdir(parents=True)

    files = 0
    digest = hashlib.sha256()
    for gid in unseen:
        shutil.copytree(COMMUNITY / gid, dest / gid)

    # `corvid.game_api` takes number_of_levels from the live engine
    # (observation_space.win_levels) but base_actions_per_level from metadata.json, and
    # `corvid.game.start_game` asserts the two agree. Only 48 of the 249 community games
    # actually do -- most declare 1-4 baselines for a 5- or 7-level game -- and ONE
    # disagreement aborts the whole run before any game plays. That is how bench110 v1
    # died at 381 s.
    #
    # The assert explicitly permits base_actions_per_level=None (R11.02: submission mode
    # hides baselines), so strip the bad lists rather than dropping the games. A stripped
    # game still exercises the queue, the waves and the wall clock -- which is most of what
    # a rehearsal is for -- it just cannot contribute a score. Never pad or truncate a
    # baseline list to fit: that fabricates the denominator RHAE is computed against.
    scoreable = sorted(_consistent_games(dest))
    stripped = []
    for meta_path in sorted(dest.rglob("metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        gid = str(meta.get("game_id") or "")
        if gid in scoreable:
            continue
        if meta.pop("baseline_actions", None) is not None:
            meta["baseline_actions_removed"] = (
                "metadata disagreed with engine win_levels; see check_levels.py"
            )
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            stripped.append(gid)
    print(f"scoreable (baselines match) : {len(scoreable)}")
    print(f"baselines stripped          : {len(stripped)}")

    for path in sorted(dest.rglob("*")):
        if path.is_file():
            files += 1
            digest.update(path.relative_to(dest).as_posix().encode())
            digest.update(path.read_bytes())

    (STAGE / MARKER).write_text(
        json.dumps(
            {
                "schema": "arc3-unseen-games",
                "source_dataset": "poonszesen/arc-interactive-community",
                "source_license": "MIT",
                "games": len(unseen),
                "files": files,
                "content_sha256": digest.hexdigest(),
                "excluded_public_25_overlap": overlap,
                # Only these can contribute an RHAE score; the rest kept their engine
                # but lost a baseline list that disagreed with the engine's level count.
                "scoreable_games": scoreable,
                "baselines_stripped": stripped,
                "game_ids": unseen,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (STAGE / "dataset-metadata.json").write_text(
        json.dumps({"title": "arc3-unseen-games", "id": DATASET,
                    "licenses": [{"name": "MIT"}]}, indent=2) + "\n",
        encoding="utf-8",
    )

    size = sum(p.stat().st_size for p in STAGE.rglob("*") if p.is_file())
    print(f"staged {files} files, {size / 1024 / 1024:.2f} MB -> {STAGE}")
    print(f"content sha256: {digest.hexdigest()[:16]}")

    if not args.push:
        print("\n(dry run -- pass --push to upload)")
        return 0

    # `datasets status` answers 403 (not 404) for a slug that does not exist yet, and a
    # non-zero exit for anything else that went wrong. Treat only a clean exit as proof the
    # dataset is there; otherwise create it. Guessing wrong the other way uploads the whole
    # bundle and then fails on CreateDatasetVersion, which is how the first push went.
    exists = subprocess.run(
        ["kaggle", "datasets", "status", DATASET],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if exists.returncode != 0:
        cmd = ["kaggle", "datasets", "create", "-p", str(STAGE), "--dir-mode", "zip"]
    else:
        cmd = ["kaggle", "datasets", "version", "-p", str(STAGE),
               "-m", args.message, "--dir-mode", "zip"]
    print("+ " + " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
