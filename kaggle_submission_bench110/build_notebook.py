"""Build the 110-game unseen-set rehearsal notebook.

What this is for. The scored rerun plays 110 games we have never seen, in four waves
of 28 concurrent games inside a 9-hour wall clock. We have never executed that shape.
Every offline number this project owns comes from a single wave of the 25 bundled
games -- a set that is saturated and whose mean runs *anti*-correlated with the
leaderboard (r = -0.617 ours, -0.445 across six other teams). Our last run scored
4.848 offline and 2.99 on the board.

So this notebook is a dress rehearsal, not an arm. It answers questions the 25-game
run structurally cannot:

  * do all 110 games actually get played, or does the fourth wave get starved?
  * does our competence survive games we have not tuned on?
  * does a 110-unseen score predict the leaderboard scores we already own
    (stock 2.18 / 2.16 / 1.57, compaction 2.99) where the 25 demonstrably does not?

It is derived from the BUILT Corvid notebook rather than from upstream, so the policy
under test is byte-identical to the arm whose leaderboard score we are trying to
predict. The only change is where the games come from. If the two ever drift, the
rehearsal stops being evidence about the arm.

The per-game budget needs no patch: Corvid's own wall-clock guard already sizes it as
(remaining / waves) from len(bm.games), so 110 games through 28 slots lands on ~7500 s
a game by itself -- the submission's own shape.

Run: python kaggle_submission_bench110/build_notebook.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

SOURCE_NB = REPO / "kaggle_submission_corvid" / "corvid-arc3-solver.ipynb"
OUT = HERE / "arc3-bench110.ipynb"
METADATA = HERE / "kernel-metadata.json"

UNSEEN_DATASET = "amosokello451/arc3-unseen-games"
CORVID_DATASET = "amosokello451/corvid-source"
WHEELHOUSE = "driessmit1/arc3-vllm-h100-wheelhouse-v3"
MODEL = "foysalemonshanto/qwen3-8-27b-fp8-repacked-v1/PyTorch/hf-fp8/1"
DOCKER = ("gcr.io/kaggle-private-byod/python@sha256:"
          "57e612b484cf3df5026ee4dcc3cb176974b22b2bc0937fb1e16132a8be4cb13c")

BENCH_GAMES_DEFAULT = 110
BENCH_SEED_DEFAULT = 20260906

# The anchor is Corvid's offline branch. It must appear exactly once; a patch that
# matches zero or many places is a build failure, never a silent no-op.
ANCHOR = (
    '    # Interactive run: play the bundled competition environments offline (no gateway).\n'
    '    # The competition\'s environment files ship alongside the wheelhouse in the competition dataset.\n'
    '    competition_env_files = str(Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels").parent / "environment_files")\n'
    '    bm.games = _offline_games(competition_env_files)\n'
)

REPLACEMENT = '''    # Rehearsal run: play a fixed sample of games this solver has never seen.
    #
    # The bundled 25 are saturated (18 are winnable by a repeated ACTION6(0,0) engine
    # bypass) and their mean is anti-correlated with the leaderboard, so a score on them
    # is not evidence about the scored rerun. These come from the community environment
    # set with the public-25 overlap removed, so nothing here has ever been tuned on.
    import random as _bench_random

    _bench_games = int(os.environ.get("BENCH_GAMES", "{games}"))
    _bench_seed = int(os.environ.get("BENCH_SEED", "{seed}"))

    def _find_unseen_env_dir() -> str:
        marker = "arc3-unseen-games.json"
        for root in (Path("/kaggle/input"), Path.cwd()):
            if not root.exists():
                continue
            for hit in root.rglob(marker):
                env_dir = hit.parent / "environment_files"
                if env_dir.is_dir():
                    return str(env_dir)
        # The bundle may be mounted without its marker; fall back to the slug path.
        for cand in (Path("/kaggle/input/arc3-unseen-games/environment_files"),
                     Path("/kaggle/input/datasets/{unseen_owner}/arc3-unseen-games/environment_files")):
            if cand.is_dir():
                return str(cand)
        raise RuntimeError("unseen-games dataset is not attached ({unseen})")

    _unseen_dir = _find_unseen_env_dir()
    _all_unseen = _offline_games(_unseen_dir)
    _by_id = {{game.env_name: game for game in _all_unseen}}
    if len(_by_id) != len(_all_unseen):
        raise RuntimeError("the unseen game list contains duplicate ids")
    if len(_by_id) < _bench_games:
        raise RuntimeError(
            f"need {{_bench_games}} unseen games, dataset has {{len(_by_id)}}"
        )

    # Only 48 of the 249 community games ship a baseline list that matches the engine's
    # level count; the rest had theirs stripped at stage time so the run does not abort
    # (see stage_games.py). A stripped game still exercises the queue, the waves and the
    # wall clock, but contributes no RHAE. So take every scoreable game first and fill the
    # rest of the queue from the remainder: mechanics are measured on all 110, score on
    # as many as the set can honestly support.
    _manifest_path = Path(_unseen_dir).parent / "arc3-unseen-games.json"
    _scoreable = []
    if _manifest_path.is_file():
        _scoreable = [
            gid for gid in json.loads(_manifest_path.read_text()).get("scoreable_games", [])
            if gid in _by_id
        ]
    _rng = _bench_random.Random(_bench_seed)
    _rest = sorted(set(_by_id) - set(_scoreable))
    _rng.shuffle(_rest)
    _picked = sorted(_scoreable[:_bench_games] + _rest[: max(0, _bench_games - len(_scoreable))])
    bm.games = [_by_id[gid] for gid in _picked]
    print(
        f"BENCH110 dir={{_unseen_dir}} pool={{len(_by_id)}} sampled={{len(bm.games)}} "
        f"scoreable={{len([g for g in _picked if g in set(_scoreable)])}} seed={{_bench_seed}}",
        flush=True,
    )
    print("BENCH110_GAMES " + ",".join(_picked), flush=True)
    print("BENCH110_SCOREABLE " + ",".join(g for g in _picked if g in set(_scoreable)), flush=True)
'''.format(
    games=BENCH_GAMES_DEFAULT,
    seed=BENCH_SEED_DEFAULT,
    unseen=UNSEEN_DATASET,
    unseen_owner=UNSEEN_DATASET.split("/")[0],
)

HEADER = """# ARC-AGI-3 — 110-game unseen rehearsal

A dress rehearsal for the scored rerun, not an arm. It runs the **Corvid solver unchanged**
over 110 games drawn from the community environment set with the public-25 overlap removed,
in the submission's own shape: 28 concurrent games, four waves, a 9-hour wall clock.

It exists because every offline number this project has is measured on the 25 bundled games,
and those 25 are saturated and anti-correlated with the leaderboard. The scored rerun plays
110 games nobody here has seen. This is the first instrument that measures the same thing.

**Note**: if you copy this notebook you must select the RTX Pro 6000 GPU manually.
"""


def cell_text(cell: dict) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def set_cell(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True) if isinstance(cell["source"], list) else text


def main() -> int:
    if not SOURCE_NB.is_file():
        raise SystemExit(
            f"missing {SOURCE_NB}\n"
            "Build the Corvid notebook first: python kaggle_submission_corvid/build_notebook.py"
        )
    nb = json.loads(SOURCE_NB.read_text(encoding="utf-8"))

    code = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    hits = sum(cell_text(c).count(ANCHOR) for c in code)
    if hits != 1:
        raise SystemExit(
            f"game-selection anchor matched {hits} times, expected exactly 1.\n"
            "The Corvid notebook's offline branch changed -- re-read it and update ANCHOR "
            "rather than loosening the match."
        )
    for c in code:
        text = cell_text(c)
        if ANCHOR in text:
            set_cell(c, text.replace(ANCHOR, REPLACEMENT, 1))
            break

    # Replace the leading markdown header so the rehearsal cannot be mistaken for the arm.
    for c in nb["cells"]:
        if c.get("cell_type") == "markdown":
            set_cell(c, HEADER)
            break

    # --- assertions: fail the build, not the run -----------------------------------
    joined = "\n".join(cell_text(c) for c in nb["cells"] if c.get("cell_type") == "code")
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        try:
            # Notebook cells legitimately use top-level `await bm.run(...)`, which plain
            # compile() rejects; Jupyter allows it via the same flag.
            compile(cell_text(cell), "<bench110>", "exec",
                    ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except SyntaxError as exc:
            raise SystemExit(f"generated cell does not compile: {exc}")
    checks = [
        ("rehearsal reads the unseen dataset", "arc3-unseen-games.json" in joined),
        ("bundled competition env dir is gone", "arc_agi_3_wheels\").parent" not in joined),
        ("the sample size is overridable", 'os.environ.get("BENCH_GAMES"' in joined),
        ("the sample is seeded", 'os.environ.get("BENCH_SEED"' in joined),
        ("the picked game ids are logged", "BENCH110_GAMES" in joined),
        ("the submission branch is untouched", "bm.games = _competition_games()" in joined),
        ("wall-clock guard still fits the queue", "waves = -(-len(bm.games) // slots)" in joined),
        ("interactive budget stays uncapped", "CORVID_INTERACTIVE_BUDGET_S" in joined),
    ]
    bad = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    if bad:
        raise SystemExit("build assertions failed: " + ", ".join(bad))

    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    METADATA.write_text(
        json.dumps(
            {
                # The id must equal the slug Kaggle derives from the title, or the first
                # push lands on a different kernel than every push after it. Corvid hit
                # this once already (commit 8c38179).
                "id": "amosokello451/arc3-bench110-unseen",
                "title": "ARC3 Bench110 Unseen",
                "code_file": OUT.name,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": False,
                "keywords": ["gpu"],
                "dataset_sources": [WHEELHOUSE, CORVID_DATASET, UNSEEN_DATASET],
                "kernel_sources": [],
                "competition_sources": ["arc-prize-2026-arc-agi-3"],
                "model_sources": [MODEL],
                "docker_image": DOCKER,
                "machine_shape": "NvidiaRtxPro6000",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {OUT}")
    print(f"  games   : {BENCH_GAMES_DEFAULT} sampled from the unseen pool, seed {BENCH_SEED_DEFAULT}")
    print(f"  datasets: {WHEELHOUSE}, {CORVID_DATASET}, {UNSEEN_DATASET}")
    print(f"  policy  : identical to {SOURCE_NB.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
