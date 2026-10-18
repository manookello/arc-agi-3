"""Build arms from Daniel Franzen's pinned public Milestone 2 notebook.

    python kaggle_submission_franzen/build_notebook.py --arm baseline
    python kaggle_submission_franzen/build_notebook.py --arm baseline --eval
    python kaggle_submission_franzen/build_notebook.py --arm baseline --rerun
    python kaggle_submission_franzen/build_notebook.py --all

Upstream is `dfranzen/arc-agi-3-milestone-2-solution` (LB 27.89). Our byte-identical copy
`nancyadhiambo/arc-agi-3-milestone-2-solution` drew 27.94 on 2026-10-01; hundreds of one-shot copies by the
field average 25.77, sd 3.93 (forum 745062), so a single draw cannot show a change smaller than ~8 points.
It is Tufa's Duck harness plus Franzen's patch (cell 2, `git apply`-ed in cell 4 onto an unchanged TAAF
bundle that is byte-identical to notebooks/taaf-source-stock), served by SGLang Pennyroyal v2.5.3 with
Intel's W4A16 AutoRound Qwen3.8-Flash-Next, an INT4 MTP draft, FP8 KV, 10 streams x 128K context and a
priority scheduler. Write-up and option reference: notebooks/milestone2/dfranzen/.

Every arm builds in two profiles. Neither touches the scored-rerun branch (asserted below):
  submit  `<arm>/`       upstream's Save & Run, a 10-game, 25-minute demo. `baseline` here is
                         byte-identical in every code cell to the notebook that drew 27.94.
  eval    `<arm>-eval/`  Save & Run plays all 25 public games for EVAL_MINUTES, with an arm banner and a
                         stdout tee (our only run of this notebook left a 21-second kernel log and no
                         output files). This is the offline measurement. It is also a valid submission.
  rerun   `<arm>-rerun/` the eval profile at the rerun's crowding: RERUN_PASSES passes of all 25 games play at
                         once and each game gets upstream's own `532*60 * concurrency // 110` seconds, the same
                         per-game stream share as eval. Franzen's live v3 does this at 4 passes (8 h). Our 120-min
                         eval matched its totals but not its per-game results (tn36 1/1/1/1 vs his 7/2/1/7), so
                         per-game claims need this profile. 2 passes is ~4.2 h with setup, inside the 6 h/week quota.
  long    `<arm>-long/`  one pass of all 25 games for LONG_MINUTES, ~4x the eval's time per game: how far each game
                         gets with time to spare (the user's 2026-10-16 call). A ceiling probe, not the rerun's regime.

A lever changes the scored rerun in one of three ways (see LEVER_SPECS):
  env    keys merged into the harness setup env (cell 4) right before it is exported
  cfg    values in the SGLang launcher's CFG dict (cell 12)
  patch  a unified diff against the Franzen-patched tree, in patches/. It gets its own %%writefile cell and
         is `git apply`-ed right after Franzen's patch. patches/ is generated from levers/ by make_patches.py.
_local_validate.py proves all three mechanisms on synthetic levers as well as on the real ones.

Arms:
  baseline   upstream, untouched (the 27.94 notebook)
  solvedmem  levers/solved_levels.py: each cleared level's facts (actions, the winning attempt, the reasoning
             of the clearing turn) and the model's own "Rule for level N:" stay pinned at the end of the system
             prompt for the rest of the game. A port of rellik13's M85, the one text addition that helped him
             (7.14 -> 9.96). The pin is spliced in only when the trimmer evicts, so it costs no extra prefill.
             LB 30.17 (2026-10-02); offline 111 levels vs baseline 109.
  solvedmem-compact  + levers/compaction.py: at an eviction, older turns lose their thinking, board images
             and the standing instructions every opener repeats, but keep their code, results and per-turn
             facts. Then the trimmer drains to its usual target. Replayed on 18 real evictions from
             franzen_baseline_eval_v1, the same ~58K budget keeps 1.43-1.98x the tool results.
  solvedmem-truth-sched  solvedmem + truthfix + levers/priority_index.py: the stream gate gives a freed slot to the
             waiting game with the best expected score per token (a Gittins-style index from our logged level
             costs, pooled by level number) instead of Franzen's (a + b) * c. scheduler_replay.py, cross-validated
             by game: +1.6 score at 50 in flight, +1.9 at 100, levels unchanged. Judge it on score, rerun profile.
             Drew 53.84 / 113 levels vs the control's 47.15 / 104.5 (2026-10-05).
  solvedmem-truth-sched-assay  + levers/assay_sandbox.snippet: assay(step) replays the level's recorded moves
             through the model's own simulator; after 60 moves on one level, multi-action plans need a step() that
             explains 90% of them and then run move by move, stopping at the first unpredicted board.
Do not hand-edit the generated notebooks -- edit this file and rebuild.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
UPSTREAM_DIR = REPO_ROOT / "notebooks" / "milestone2" / "dfranzen"
UPSTREAM_NB = UPSTREAM_DIR / "arc-agi-3-milestone-2-solution.ipynb"
UPSTREAM_NB_SHA256 = "7b76c194b478faa0309b01e5fba05840f1314da7f288e05e5f4b09972e4f9b4c"
UPSTREAM_META = UPSTREAM_DIR / "kernel-metadata.json"
UPSTREAM_REF = "dfranzen/arc-agi-3-milestone-2-solution"
OWNER = "nancyadhiambo"
SLUG_PREFIX = "franzen"
NOTEBOOK_NAME = "notebook.ipynb"
PATCH_DIR = HERE / "patches"

# The scored rerun gives 110 games 10 streams x 532 min, ~48 stream-minutes per game. 25 public games at the
# same share on 10 streams is 25 x 48 / 10 = ~121 min of wall clock, so eval runs give each game what the
# rerun does. Fixed across arms: it is the measuring instrument, not a lever.
EVAL_MINUTES = 120
# long profile (2026-10-16): the eval profile with as much of the 9 h notebook budget as fits. 500 min of play plus
# ~15 min of server start ends before the soft stop at 8 h 50 min, which would otherwise cut the games mid-request
LONG_MINUTES = 500
# rerun profile: game-runs in flight = 25 x RERUN_PASSES (the rerun has ~110 on the same 10 streams)
RERUN_PASSES = 2
PROFILES = {"submit": "", "eval": "-eval", "rerun": "-rerun", "rerun4": "-rerun4",  # profile -> dir/slug suffix
            "long": "-long"}
# Save & Run passes per crowded profile. rerun4 (2026-10-10) is Franzen's own live v3 setting: 100 game-runs in
# flight (the scored rerun has ~110), 483 min each, ~8.3 h. Two passes of one notebook differed by 12 levels
# (franzen_solvedmem_truth_plan_rerun_v1: 92 / 104), so 2 passes resolve only effects of ~8+ levels.
PASSES_BY_PROFILE = {"rerun": RERUN_PASSES, "rerun4": 4}

# Kaggle datasets a lever reads (its "dataset" key), with the local folder each is uploaded from. Kaggle mounts one
# at /kaggle/input/datasets/<owner>/<slug>, the path the lever's env names; the validator mounts the local folder there.
SEED_DATASET = "nancyadhiambo/arc3-seed-lessons"
LEVER_DATASET_DIRS = {SEED_DATASET: HERE / "seed_lessons"}

# lever name -> {"env": {KEY: value}, "cfg": {CFG_KEY: python literal}, "patch": "<file in patches/>",
#                "dataset": "<owner>/<slug>" (attached to the kernel)}
LEVER_SPECS: dict[str, dict] = {
    # levers.patch adds every lever module plus one import-time hook in tool_agent.py; each lever's env switch
    # is what turns it on, so the patch alone changes nothing
    "solvedmem": {"patch": "levers.patch", "env": {"ARC3_SOLVED_LEVEL_MEMORY": "1"}},
    "compact": {"patch": "levers.patch", "env": {"ARC3_EVICTION_COMPACTION": "1"}},
    # the stream gate ranks waiting games by an expected-score-per-token index (levers/priority_index.py)
    "schedidx": {"patch": "levers.patch", "env": {"ARC3_PRIORITY_INDEX": "1"}},
    # sandbox edits (no env switch reaches the sandbox child): the patch itself is the switch
    "truthfix": {"patch": "truthfix.patch"},
    "assay": {"patch": "assay.patch"},
    # more of each game's own history. Upstream fills to ~116K of input and drains 58K, so a trim leaves ~58K;
    # this fills to ~132K and drains 52K, leaving ~80K (+38%) with about the same trims per token. In the rerun
    # profile 11 of 12 logged frontier levels were trimmed mid-level, and 56% of their tokens came after the
    # first trim, while the KV pool ran 62-64% full (p90 83%), so the room exists without dropping a stream.
    # The model's native context is 262K. The server keeps upstream's 8K margin over the harness window.
    "longhist": {"env": {"LOCAL_ANALYZER_CONTEXT_WINDOW": (132 + 12) * 1024, "ARC3_CONTEXT_DRAIN_TOKENS": 52 * 1024},
                 "cfg": {"CTX": (132 + 12 + 8) * 1024}},
    # 2026-10-08, levers/plan_tools.py. A one-line nudge at the END of the opener after a turn whose actions all
    # changed the play area (35% of our tokens are spent on such turns); the end keeps the cached prefix intact,
    # where a per-request reasoning_effort would not (the template writes it at the top of the system message)
    "brief": {"patch": "levers.patch", "env": {"ARC3_BRIEF_TURNS": "1"}},
    # 2026-10-08: opt-in assay(step) / checked_plan(actions, step, goal) in the sandbox (levers/checked_plans.snippet,
    # its own patch) plus their description in the system prompt (levers/plan_tools.py, in levers.patch)
    "checkplan": {"patch": ["levers.patch", "checkplan.patch"], "env": {"ARC3_CHECKED_PLANS": "1"}},
    # 2026-10-10: Csaky's cross-game notes on solvedmem's machinery (levers/solved_levels.py): the level-up ask adds
    # one 'General lesson:' line, lessons are shared across games in the process, and the pin carries the OTHER
    # games' lessons, spliced in at evictions only. Needs solvedmem.
    "notes": {"patch": "levers.patch", "env": {"ARC3_CROSS_GAME_NOTES": "1"}},
    # 2026-10-11, levers/raw_history.py: history keeps the model's own reply text instead of the normalized copy,
    # so the next request re-uses the cached prefix (amosokello451's screen: reuse 93.0 -> 95.1%, 52 vs 42 levels)
    "rawhist": {"patch": "levers.patch", "env": {"ARC3_RAW_HISTORY": "1"}},
    # 2026-10-11, levers/solved_levels.py: whole rules (41% were cut at 600 chars, in the plan that won) and the
    # screen's structured level-up ask. Needs solvedmem; wants rawhist (blank lines end a rule)
    "richmem": {"patch": "levers.patch", "env": {"ARC3_MEMORY_EMPHASIS": "1"}},
    # 2026-10-11, levers/solved_levels.py: lessons from our earlier notes runs (seed_lessons.py), read from an attached
    # dataset and in the system prompt from a game's first request; never shown to a game code that wrote them.
    # Needs notes
    "seednotes": {"patch": "levers.patch", "env": {"ARC3_SEED_NOTES_DIR": f"/kaggle/input/datasets/{SEED_DATASET}"},
                  "dataset": SEED_DATASET},
    # 2026-10-12: the model card's thinking-mode sampling (temperature 1.0, top_p 0.95, top_k 20); upstream runs 0.7,
    # the card's non-thinking value. The one model-side setting never measured here (Corvid's temp-03 was cancelled)
    "temp10": {"env": {"LOCAL_ANALYZER_TEMPERATURE": "1.0"}},
    # 2026-10-12: temp10 DROPPED (47.63 vs 52.86, -4.2 levels at equal tokens), so the other side of upstream's 0.7
    "temp05": {"env": {"LOCAL_ANALYZER_TEMPERATURE": "0.5"}},
    # 2026-10-12, levers/lean_prompts.py: "less prompting". Ten standing tool rules repeated in every opener (all
    # restating the system prompt) were 13-15% of a full late-game context; openers after a game's first drop them
    "lean": {"patch": "levers.patch", "env": {"ARC3_LEAN_OPENERS": "1"}},
    # 2026-10-15, levers/retro.py + patches/retro.patch: Retrodict's framework (the user's call after reading its harness).
    # Per-action `expect` that stops a batch at the first failed prediction, board_objects/cell_diff/level_moves/
    # retrodict(step) in the sandbox, the audit's C1/C3/C4 prompt corrections plus its retrodict-predict-commit method,
    # a play-area snap-back fact, and its escalation directive on levels past 60K tokens. Exclusive with assay/checkplan
    "retro": {"patch": ["levers.patch", "retro.patch"], "env": {"ARC3_RETRO": "1"}},
    # 2026-10-17, levers/solved_levels.py: the user's "persistent memory". Before a trim that would cut the current
    # level's own first turns (32 of 85 levels in 18 rerun-profile game-runs; they cleared 17 of 32), the opener asks
    # for 'Notes for level N:'; the newest notes join solvedmem's pin at the eviction. Needs solvedmem
    "levelnotes": {"patch": "levers.patch", "env": {"ARC3_LEVEL_NOTES": "1"}},
    # 2026-10-17, levers/keep_data.py + patches/keepdata.patch: literal data typed into a python snippet (button maps,
    # move offsets) is restored in later calls on the same level, and retained functions may read it. Upstream keeps
    # functions only: 48 NameErrors and ~330 refused functions in levelnotes rerun v1's 4,468 calls
    "keepdata": {"patch": ["levers.patch", "keepdata.patch"], "env": {"ARC3_KEEP_DATA": "1"}},
    # 2026-10-17, levers/solved_levels.py: after a deliberated plan (>= 5 actions, >= 6K chars of reasoning) ends on the
    # same level, the opener asks for 'Check for level N:' (expected vs observed, the belief refuted, the cheapest next
    # probe); the checks join the pin at evictions. 27% of reasoning was prose-simulated plans, 15% of which reached a
    # level-up within three replies. Needs solvedmem
    "failcheck": {"patch": "levers.patch", "env": {"ARC3_FAIL_CHECK": "1"}},
}
ARMS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    "solvedmem": ("solvedmem",),
    "solvedmem-compact": ("solvedmem", "compact"),
    "solvedmem-truth": ("solvedmem", "truthfix"),
    "solvedmem-truth-sched": ("solvedmem", "truthfix", "schedidx"),
    "solvedmem-truth-sched-assay": ("solvedmem", "truthfix", "schedidx", "assay"),
    "solvedmem-truth-longhist": ("solvedmem", "truthfix", "longhist"),
    "solvedmem-truth-brief": ("solvedmem", "truthfix", "brief"),
    "solvedmem-truth-checkplan": ("solvedmem", "truthfix", "checkplan"),
    "solvedmem-truth-plan": ("solvedmem", "truthfix", "brief", "checkplan"),
    "solvedmem-truth-notes": ("solvedmem", "truthfix", "notes"),
    # 2026-10-10: the shipping candidate. schedidx (+4.0 over 6 passes) with notes (108.4 vs 104.2 levels/pass,
    # not established); the two hook different classes (the stream gate vs the agent's trimmer and prompts)
    "solvedmem-truth-sched-notes": ("solvedmem", "truthfix", "schedidx", "notes"),
    # 2026-10-11: on top of the shipping candidate. The names drop "solvedmem-truth-" (always on from here) to keep
    # the rerun4 slug within Kaggle's 50-char title
    "sched-notes-rawhist": ("solvedmem", "truthfix", "schedidx", "notes", "rawhist"),
    "sched-notes-rawhist-richmem": ("solvedmem", "truthfix", "schedidx", "notes", "rawhist", "richmem"),
    # seeded lessons on whichever of the two bases the richmem run keeps
    "sched-notes-seed": ("solvedmem", "truthfix", "schedidx", "notes", "seednotes"),
    "sched-notes-rawhist-richmem-seed": ("solvedmem", "truthfix", "schedidx", "notes", "rawhist", "richmem", "seednotes"),
    # the shipping candidate at the model card's thinking temperature
    "sched-notes-temp10": ("solvedmem", "truthfix", "schedidx", "notes", "temp10"),
    "sched-notes-temp05": ("solvedmem", "truthfix", "schedidx", "notes", "temp05"),
    "sched-notes-lean": ("solvedmem", "truthfix", "schedidx", "notes", "lean"),
    # the shipping candidate adapted to Retrodict's framework
    "sched-notes-retro": ("solvedmem", "truthfix", "schedidx", "notes", "retro"),
    # 2026-10-17: retro drew 20.83 and schedidx's LB draws sit below the rest, so the base is notes without schedidx
    "notes-levelnotes": ("solvedmem", "truthfix", "notes", "levelnotes"),
    # 2026-10-17: levelnotes v3, the user's "persistent memory, better reasoning and tools": kept data (memory inside
    # the python tool) and the failure check (recovery from a wrong assumption, kept in the pin)
    "notes-levelnotes-keepcheck": ("solvedmem", "truthfix", "notes", "levelnotes", "keepdata", "failcheck"),
}

# The scored-rerun branch of cell 16, and the rest of the solver contract. Every arm and profile keeps
# these byte for byte; a lever that needs to move one of them must say so here first.
RUN_CONTRACT = (
    "bm.solver.analyzer_timeout = 900.0\n",
    "bm.solver.max_actions_per_game = None\n",
    "if TRUE_SUBMISSION:  # overrides for contest run\n"
    "    bm.solver.save_request_logs = False\n"
    "    bm.n_passes = 1\n"
    "    if USE_PRIORITY_SCHEDULING:\n"
    "        bm.solver.concurrency = 120  # game count should be 110\n"
    "        bm.solver.max_runtime_s_per_game = 532*60\n",
    "USE_PRIORITY_SCHEDULING = True\n",
    'TRUE_SUBMISSION = os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true"}\n',
)
FRANZEN_PATCH_HEAD = "%%writefile /kaggle/harness-changes.patch\n"
FRANZEN_APPLIED = "print('harness patch applied successfully')\n"
ENV_EXPORT = "os.environ.update({k: str(v) for k,v in setup_env.items()})"
SUBMISSION_LINE = 'print(f"taaf.kaggle: TRUE_SUBMISSION={TRUE_SUBMISSION}")\n'
DEMO_GAMES_LINE = ("demo_excluded_games = [] if TRUE_SUBMISSION else ['bp35', 'cd82', 'cn04', 'dc22', 'g50t', 'ka59', "
                   "'lf52', 'ls20', 'm0r0', 's5i5', 'sk48', 'sp80', 'su15', 'tn36', 'wa30']\n")
DEMO_RUNTIME_LINE = "        bm.solver.max_runtime_s_per_game = 25*60 #532*60 * bm.solver.concurrency // 110\n"
# the Save & Run pass count; the scored branch sets its own (indented, so this anchor cannot match it)
PASSES_LINE = "bm.solver.save_request_logs = True\nbm.n_passes = 1\n"
RUN_LINE = "await bm.run(soft_end_time=soft_end, runtime_environment=target, minimal_diagnostics=TRUE_SUBMISSION)\n"


def slug(arm: str, profile: str) -> str:
    return f"{SLUG_PREFIX}-{arm}{PROFILES[profile]}"


def lever_patch_path(patch_file: str) -> str:
    """Where a lever patch lands on Kaggle (written by its %%writefile cell). Keyed by the patch file, not the
    lever: levers that share a patch (levers.patch carries every lever module) write and apply it once."""
    return f"/kaggle/franzen-{Path(patch_file).stem}.patch"


def patches_of(spec: dict) -> list[str]:
    """A lever's patch files: `patch` is one file or a list (a lever with a host part in levers.patch and a
    sandbox part of its own)."""
    patch = spec.get("patch")
    return [] if patch is None else [patch] if isinstance(patch, str) else list(patch)


def arm_patches(arm: str) -> list[str]:
    """The arm's patch files in first-use order, each once."""
    return list(dict.fromkeys(p for lv in ARMS[arm] for p in patches_of(LEVER_SPECS[lv])))


# ----------------------------------------------------------------------------------------- patches
# Each patch is (name, anchor, replacement). The anchor must occur in exactly one code cell, exactly
# once; anything else is a build failure rather than a silent no-op.

def profile_patches(arm: str, profile: str) -> list[tuple[str, str, str]]:
    if profile == "submit":
        return []
    banner = f"FRANZEN_ARM name={arm} profile={profile} levers={','.join(ARMS[arm]) or 'none'} upstream={UPSTREAM_REF}"
    if profile == "eval":
        timing = [("eval-runtime", DEMO_RUNTIME_LINE,
                   f"        # eval profile: {EVAL_MINUTES} min gives each of 25 games the rerun's ~48 stream-minutes per game\n"
                   f"        # (upstream demo: 25 min). Built by kaggle_submission_franzen/build_notebook.py.\n"
                   f"        bm.solver.max_runtime_s_per_game = {EVAL_MINUTES}*60\n")]
    elif profile == "long":
        timing = [("long-runtime", DEMO_RUNTIME_LINE,
                   f"        # long profile: {LONG_MINUTES} min per game, ~4x the eval's, to see how far each game gets\n"
                   f"        # (upstream demo: 25 min). Built by kaggle_submission_franzen/build_notebook.py.\n"
                   f"        bm.solver.max_runtime_s_per_game = {LONG_MINUTES}*60\n")]
    else:
        passes = PASSES_BY_PROFILE[profile]
        timing = [("rerun-passes", PASSES_LINE,
                   "bm.solver.save_request_logs = True\n"
                   f"# {profile} profile: {passes} passes of all 25 games in flight at once, closer to the rerun's ~110\n"
                   "# games on the same 10 streams (Franzen's live v3 runs 4). Built by kaggle_submission_franzen/build_notebook.py.\n"
                   f"bm.n_passes = {passes}\n"),
                  ("rerun-runtime", DEMO_RUNTIME_LINE,
                   "        # rerun profile: upstream's own formula, the rerun's ~48 stream-minutes per game (upstream demo: 25 min)\n"
                   "        bm.solver.max_runtime_s_per_game = 532*60 * bm.solver.concurrency // 110\n")]
    return [
        ("eval-banner", SUBMISSION_LINE,
         SUBMISSION_LINE + f"_FRANZEN_ARM_BANNER = {banner!r}\nprint(_FRANZEN_ARM_BANNER, flush=True)\n"),
        ("eval-games", DEMO_GAMES_LINE,
         f"# {profile} profile: the Save & Run plays all 25 public games (upstream: a 10-game demo). The scored rerun\n"
         "# plays the gateway's games either way, so this line only changes the interactive run.\n"
         "demo_excluded_games = []\n"),
        *timing,
        ("eval-tee", RUN_LINE,
         f"# {profile} profile: mirror stdout/stderr into /kaggle/working/stdout.log. Our only run of this notebook\n"
         "# came back with a 21-second kernel log and no output files.\n"
         "class _Tee:\n"
         "    def __init__(self, *streams):\n"
         "        self._streams = streams\n"
         "\n"
         "    def write(self, data):\n"
         "        count = 0\n"
         "        for stream in self._streams:\n"
         "            count = stream.write(data)\n"
         "        return count\n"
         "\n"
         "    def flush(self):\n"
         "        for stream in self._streams:\n"
         "            stream.flush()\n"
         "\n"
         "    def isatty(self):\n"
         "        return any(getattr(s, 'isatty', lambda: False)() for s in self._streams)\n"
         "\n"
         "\n"
         "_run_log = open(WORKING_DIR / 'stdout.log', 'a', buffering=1, encoding='utf-8')\n"
         "_stdout, _stderr = sys.stdout, sys.stderr\n"
         "sys.stdout, sys.stderr = _Tee(_stdout, _run_log), _Tee(_stderr, _run_log)\n"
         "print(_FRANZEN_ARM_BANNER, flush=True)\n"
         "try:\n"
         "    " + RUN_LINE +
         "finally:\n"
         "    sys.stdout, sys.stderr = _stdout, _stderr\n"
         "    _run_log.close()\n"),
    ]


def cfg_values(cell12: str) -> dict[str, str]:
    """CFG = dict(KEY=<expr>, ...) in the launcher cell, as source text per key."""
    for node in ast.walk(ast.parse(cell12)):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "CFG" and isinstance(node.value, ast.Call)):
            return {kw.arg: ast.get_source_segment(cell12, kw.value) for kw in node.value.keywords}
    raise SystemExit("could not find `CFG = dict(...)` in the launcher cell")


def lever_patches(arm: str, cells: list[str]) -> list[tuple[str, str, str]]:
    levers = ARMS[arm]
    out: list[tuple[str, str, str]] = []
    env = {k: v for lever in levers for k, v in LEVER_SPECS[lever].get("env", {}).items()}
    if env:
        block = "".join(f"    {k!r}: {v!r},\n" for k, v in env.items())
        out.append(("lever-env", ENV_EXPORT,
                    f"# kaggle_submission_franzen arm `{arm}`: lever env, merged last so it overrides upstream\n"
                    f"setup_env.update({{\n{block}}})\n\n" + ENV_EXPORT))
    launcher = next(c for c in cells if "CFG = dict(" in c)
    upstream_cfg = cfg_values(launcher)
    for lever in levers:
        for key, value in LEVER_SPECS[lever].get("cfg", {}).items():
            if key not in upstream_cfg:
                raise SystemExit(f"lever {lever!r}: CFG has no key {key!r} (keys: {sorted(upstream_cfg)})")
            old = upstream_cfg[key]
            out.append((f"cfg-{key}", f"    {key}={old},\n",
                        f"    {key}={value!r},  # kaggle_submission_franzen lever `{lever}` (upstream {old})\n"))
    applies = "".join(
        f'subprocess.run(["git", "apply", "--include=ARC3-Inference/*", "-v", "{lever_patch_path(name)}"], '
        f'cwd=f"{{BUNDLE_DIR}}/src", check=True)\n'
        f"print('lever patch {Path(name).stem} applied successfully')\n"
        for name in arm_patches(arm))
    if applies:
        out.append(("lever-patch-apply", FRANZEN_APPLIED, FRANZEN_APPLIED + applies))
    return out


def lever_patch_cells(arm: str) -> list[dict]:
    """One %%writefile code cell per patch file, inserted right after Franzen's patch cell."""
    new = []
    for name in arm_patches(arm):
        text = (PATCH_DIR / name).read_text(encoding="utf-8")
        if not text.startswith("diff --git a/ARC3-Inference/"):
            raise SystemExit(f"patches/{name}: must be a git diff rooted at ARC3-Inference/ (as Franzen's is)")
        new.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                    "source": (f"%%writefile {lever_patch_path(name)}\n" + text.rstrip("\n")).splitlines(keepends=True)})
    return new


# ----------------------------------------------------------------------------------------- helpers

def cell_text(cell: dict) -> str:
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def set_cell(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True) if isinstance(cell["source"], list) else text


def code_cells(nb: dict) -> list[str]:
    return [cell_text(c) for c in nb["cells"] if c.get("cell_type") == "code"]


def load_upstream() -> dict:
    if not UPSTREAM_NB.exists():
        raise SystemExit(f"missing {UPSTREAM_NB}; pull it: kaggle kernels pull {UPSTREAM_REF} -p {UPSTREAM_DIR} -m")
    raw = UPSTREAM_NB.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != UPSTREAM_NB_SHA256:
        raise SystemExit(f"upstream notebook changed: {actual} != {UPSTREAM_NB_SHA256}; re-read the diff before bumping the pin")
    return json.loads(raw.decode("utf-8"))


def apply_patches(nb: dict, patches: list[tuple[str, str, str]], *, verbose: bool = True) -> None:
    for name, anchor, replacement in patches:
        hits = [c for c in nb["cells"] if c.get("cell_type") == "code" and anchor in cell_text(c)]
        if len(hits) != 1 or cell_text(hits[0]).count(anchor) != 1:
            raise SystemExit(f"patch {name!r}: anchor must occur exactly once in exactly one code cell")
        set_cell(hits[0], cell_text(hits[0]).replace(anchor, replacement))
        if verbose:
            print(f"  patch {name}: applied")


def build(arm: str, profile: str = "submit", *, verbose: bool = True) -> tuple[dict, dict]:
    """(notebook, kernel-metadata) for one arm and profile. Pure: writes nothing."""
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
    if profile not in PROFILES:
        raise SystemExit(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    unknown = [lv for lv in ARMS[arm] if lv not in LEVER_SPECS]
    if unknown:
        raise SystemExit(f"arm {arm!r} names undefined levers {unknown}")
    nb = load_upstream()
    upstream_codes = code_cells(nb)
    patches = lever_patches(arm, upstream_codes) + profile_patches(arm, profile)
    apply_patches(nb, patches, verbose=verbose)
    at = next(i for i, c in enumerate(nb["cells"]) if cell_text(c).startswith(FRANZEN_PATCH_HEAD))
    nb["cells"][at + 1:at + 1] = lever_patch_cells(arm)
    for cell in nb["cells"]:                       # a built notebook carries no stale outputs
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    upstream_meta = json.loads(UPSTREAM_META.read_text(encoding="utf-8"))
    name = slug(arm, profile)
    meta = {
        "id": f"{OWNER}/{name}",
        "title": name,
        "code_file": NOTEBOOK_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": list(dict.fromkeys([*upstream_meta["dataset_sources"],
                                               *(LEVER_SPECS[lv]["dataset"] for lv in ARMS[arm]
                                                 if "dataset" in LEVER_SPECS[lv])])),
        "kernel_sources": [],
        "competition_sources": list(upstream_meta["competition_sources"]),
        "model_sources": list(upstream_meta["model_sources"]),
        "docker_image": upstream_meta["docker_image"],
        "machine_shape": upstream_meta["machine_shape"],
    }
    check(nb, meta, arm, profile, upstream_codes)
    return nb, meta


def check(nb: dict, meta: dict, arm: str, profile: str, upstream_codes: list[str]) -> None:
    levers = ARMS[arm]
    cells = code_cells(nb)
    code = "\n".join(cells)

    # Franzen's harness patch rides along untouched, and it is still the first thing applied
    franzen = [c for c in cells if c.startswith(FRANZEN_PATCH_HEAD)]
    if franzen != [next(c for c in upstream_codes if c.startswith(FRANZEN_PATCH_HEAD))]:
        raise SystemExit("Franzen's harness patch cell changed")
    # the zero-lever submit build IS the notebook that drew 27.94
    if not levers and profile == "submit" and cells != upstream_codes:
        raise SystemExit("baseline submit build differs from upstream in a code cell")

    # metadata <-> notebook: every mounted path the notebook reads is a declared source
    if meta["machine_shape"] != "NvidiaRtxPro6000":
        raise SystemExit("machine_shape must be NvidiaRtxPro6000")
    if meta["enable_internet"] is not False:
        raise SystemExit("enable_internet must be false: the scored rerun has no network")
    if meta["competition_sources"] != ["arc-prize-2026-arc-agi-3"]:
        raise SystemExit("competition_sources must be exactly the competition")
    for ds in meta["dataset_sources"]:
        if f"/kaggle/input/datasets/{ds}'" not in code:
            raise SystemExit(f"dataset source {ds} is not the path the notebook reads")
    for model in meta["model_sources"]:
        owner, name, framework, variation, version = model.split("/")
        path = f"/kaggle/input/models/{owner}/{name}/{framework.lower()}/{variation}/{version}'"
        if path not in code:
            raise SystemExit(f"model source {model} is not the path the notebook reads ({path})")

    # the scored rerun is the same in every arm and profile
    for line in RUN_CONTRACT:
        if line not in code:
            raise SystemExit(f"run contract changed: expected {line.strip()[:80]!r}")

    # each profile's evidence is present iff the profile is eval or rerun
    measuring = profile != "submit"
    for present, what in ((DEMO_GAMES_LINE in code, "upstream demo game list"),
                          (DEMO_RUNTIME_LINE in code, "upstream 25-min demo runtime"),
                          ("_FRANZEN_ARM_BANNER" not in code, "no arm banner"),
                          ("stdout.log" not in code, "no stdout tee")):
        if present == measuring:
            raise SystemExit(f"{profile} profile: `{what}` should be {'gone' if measuring else 'present'}")
    if (PASSES_LINE in code) == (profile in PASSES_BY_PROFILE):
        raise SystemExit(f"{profile} profile: the Save & Run pass count should be "
                         f"{PASSES_BY_PROFILE.get(profile, 1)}")

    # each lever's evidence is present iff the arm has the lever
    launcher = next(c for c in cells if "CFG = dict(" in c)
    cfg = cfg_values(launcher)
    for lever, spec in LEVER_SPECS.items():
        on = lever in levers
        for key, value in spec.get("cfg", {}).items():
            if on and cfg.get(key) != repr(value):
                raise SystemExit(f"lever {lever}: CFG {key}={cfg.get(key)}, expected {value!r}")
        for key, value in spec.get("env", {}).items():
            if (f"    {key!r}: {value!r},\n" in code) != on:
                raise SystemExit(f"lever {lever}: env {key} present={not on}, arm {arm} levers={levers}")
        if "dataset" in spec and (spec["dataset"] in meta["dataset_sources"]) != on:
            raise SystemExit(f"lever {lever}: dataset {spec['dataset']} attached={not on}, arm {arm} levers={levers}")
    # each patch file is written and applied exactly once iff some lever of the arm uses it
    used = arm_patches(arm)
    for name in {p for spec in LEVER_SPECS.values() for p in patches_of(spec)}:
        path = lever_patch_path(name)
        want = 1 if name in used else 0
        if code.count(f"%%writefile {path}\n") != want or code.count(f'"{path}"') != want:
            raise SystemExit(f"patch {name}: written/applied {code.count(f'%%writefile {path}')}x, expected {want}x")
    # lever patches apply after Franzen's, in arm order
    order = [code.find(f'"{lever_patch_path(name)}"') for name in used]
    if order and (order != sorted(order) or min(order) < code.find(FRANZEN_APPLIED)):
        raise SystemExit("lever patches must apply after Franzen's patch, in arm order")


def write(arm: str, profile: str, nb: dict, meta: dict) -> Path:
    out_dir = HERE / (arm + PROFILES[profile])
    out_dir.mkdir(parents=True, exist_ok=True)
    # ensure_ascii=True: the Kaggle CLI reads the notebook with the machine's ANSI codepage, and upstream
    # carries curly quotes and em dashes (see the corvid_nvfp4 and sheet builds).
    (out_dir / NOTEBOOK_NAME).write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=sorted(ARMS))
    group.add_argument("--all", action="store_true", help="every arm, every profile")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--eval", action="store_true", help="build the eval profile (with --arm)")
    which.add_argument("--rerun", action="store_true", help="build the rerun profile (with --arm)")
    which.add_argument("--rerun4", action="store_true", help="build the 4-pass rerun profile (with --arm)")
    which.add_argument("--long", action="store_true", help="build the long single-pass profile (with --arm)")
    args = parser.parse_args()
    profile = ("eval" if args.eval else "rerun" if args.rerun else "rerun4" if args.rerun4 else "long" if args.long
               else "submit")
    targets = [(a, p) for a in sorted(ARMS) for p in PROFILES] if args.all else [(args.arm, profile)]
    for arm, profile in targets:
        print(f"arm {arm} profile {profile} (levers: {', '.join(ARMS[arm]) or 'none'})")
        nb, meta = build(arm, profile)
        out_dir = write(arm, profile, nb, meta)
        print(f"  wrote {out_dir.relative_to(REPO_ROOT)}/{NOTEBOOK_NAME} + kernel-metadata.json  id={meta['id']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
