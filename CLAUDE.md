# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Development workspace for a Kaggle competition entry: **arc-prize-2026-arc-agi-3**
(competition rerun has **no internet access**, which drives most of the design here —
see "Internet-disabled constraint" below). Two solver strategies are being developed in
parallel:

- **classical** — a zero-cost, no-LLM search agent. This is the only strategy that can
  actually run inside the real scored (internet-disabled) Kaggle rerun.
- **claude** — a headless-Claude-CLI-backed agent, used for local dev/testing/benchmarking
  only. It shells out to the `claude` CLI, so it is *not* submittable to Kaggle.

## Repo layout

- `agent/` — the actual solver package, developed from scratch here. This is what you'll
  be editing for solver-logic changes.
  - `segmentation.py` — connected-component segmentation of a 64x64 board layer into
    objects (color, translation-invariant shape hash, boundary, adjacency, containment).
    Ported from the Tufa Labs "Duck" harness (stdlib only, no deps).
  - `board_view.py` — turns a raw frame into a `FrameView` (segmented objects + ascii
    render + diff against the previous frame). Shared by both solvers.
  - `grid_utils.py` — ARC color legend/char mapping and ascii grid formatting.
  - `classical_solver.py` / `classical_loop.py` — the no-LLM decision-maker: novelty-
    seeking search over the action graph (prefer untried actions from the current board
    state; fall back to least-visited resulting state; RESET to escape dead cycles).
    ACTION6 click candidates are restricted to segmentation-object centers, not the full
    64x64 coordinate space.
  - `claude_backend.py` / `game_loop.py` / `prompts.py` — the Claude-backed dev/testing
    agent. `claude_backend.py` calls the local `claude` CLI in headless print mode
    (`-p --tools "" --json-schema ...`) so it runs on an existing Claude Code subscription
    instead of a paid API key; each call is a stateless single turn.
  - `avo/` — the **research arm**: an AVO/VISTA/Tycho-style agent loop (inspect context →
    plan → implement → evaluate → diagnose → repair). Not submittable (it shells out to the
    `claude` CLI); it exists to measure how much of the gap to the published 100.00 RHAE
    results is the *harness* rather than the model. Corvid stays the frozen control.
    - The agent is a **workspace, not a prompt**: `claude -p` with tools enabled, rooted in
      a scratch dir holding `board.txt`, `GUIDE.md`/`WORKING.md`, `world_model.py`,
      `evidence/`, and `play.py`. `play.py` is the *only* route to the environment, so the
      action count — and therefore RHAE — stays honest.
    - Observation is **text-only 64x64** (the AVO configuration): no images, no image
      tokens. Segmentation is available on demand through `wmlib`, not pushed every turn.
    - **Direct interaction**: the agent gets action names and progress, and no description
      of the rules, objects, or goal. Do not add scene priors to `model_claude.SYSTEM_PROMPT`
      — that content is the thing being ablated.
    - `verifier.py` is the load-bearing piece: a background `Watcher` re-runs the agent's
      `world_model.py` against every recorded transition whenever it is saved, and writes
      coverage/accuracy/first-falsifying-transition to `report.md` **at no LLM cost**. It
      also flags degenerate models (an identity `transition` scores 99.4% cell accuracy).
    - `--policy` selects Tycho's ladder: `trigger` (harness invokes the builder on
      verification failure), `single` (agent repairs its own), `no_world_model` (control —
      disables the verifier entirely).
  - Both loops are written against `arc_agi.Arcade` generically — the loop code doesn't
    know or care whether the arcade is in OFFLINE (local files), ONLINE, or COMPETITION
    (live gateway) mode.

- `run_offline_test.py` — main local dev entry point. Plays bundled offline environments
  with either solver, no network/API key required, safe to run freely (no submission risk).

- `data/environment_files/` — bundled ARC-AGI-3 game environments (one dir per game id) for
  fully offline play via `arc_agi.Arcade(operation_mode=OFFLINE)`.

- `data/arc_agi_3_wheels/` — offline pip wheelhouse. The real Kaggle rerun has no internet,
  so the submission notebooks `pip install --no-index --find-links` against this directory
  instead of hitting PyPI.

- `data/ARC-AGI-3-Agents/` — a vendored clone of the official arcprize starter-kit repo
  (has its own `.git`, `pyproject.toml`, `uv.lock`, `pytest.ini`). Treat this as reference/
  upstream material, not part of this project's own code — only touch it if you're
  specifically working inside that subtree, and use its own tooling (`uv run ...`,
  `uv run pytest`) rather than mixing it with the top-level `agent/` package.

- `kaggle_submission/` — the classical solver's actual Kaggle notebook build:
  - `build_notebook.py` generates `arc_agi_3_classical_solver.ipynb` from Python string
    cells defined in the script. **Do not hand-edit the `.ipynb`** — edit the `CELL_*`
    strings in `build_notebook.py` and regenerate.
  - `_local_validate.py` dry-runs the notebook's actual code cells locally (skips the
    Linux-only wheel-install cell) against `data/environment_files` before anything is
    pushed to Kaggle.
  - `kernel-metadata.json` — kaggle CLI metadata (`enable_internet: false`,
    `competition_sources: ["arc-prize-2026-arc-agi-3"]`).
  - Per the competition rules, submission files are auto-generated by Kaggle from real
    gameplay against the live gateway during a scored rerun — the notebook does not
    hand-write a scored `submission.parquet`; the parquet-writing cell is only a
    placeholder for non-scored interactive "Save & Run" checks.

- `kaggle_submission_llm/` — a GPU-based LLM solver notebook (Qwen3 via vLLM,
  `enable_gpu: true`, dataset-sourced model weights/wheelhouse). `_syntax_check.py` does a
  cheap `compile()`-only sanity pass on every code cell before spending Kaggle GPU time,
  since it can't exercise runtime behavior locally (needs the real GPU + 36GB weights).

- `kaggle_submission_corvid/` — **the current leading arm** (Qwen3.8-27B-FP8 via vLLM on one
  RTX Pro 6000; LB 2.18/2.16). Derived from the upstream TAAF harness and rebranded to
  "Corvid", which is the name to use for anything we publish.
  - `build_notebook.py` builds `corvid-arc3-solver.ipynb` from
    `kaggle_submission_llm_stock/_upstream/` by applying `tools/rebrand_corvid.py`'s rules
    plus a short list of named `PATCHES`. **Do not hand-edit the `.ipynb`.**
  - `bundle_source.py` zips `notebooks/corvid-source/` to the `amosokello451/corvid-source`
    dataset, and refuses to build if a *policy* file (prompts, tool agent, solver) differs
    from its stock counterpart by more than the rename.
  - `_local_validate.py` — compiles every cell **and actually unpickles**
    `deploy_target.pkl` / `benchmark_initial.pkl` through the notebook's alias shim. Those
    pickles name `taaf.*` modules while the bundle now ships `corvid.*`, so a broken alias
    kills the run ~20 min in, after the vLLM install. Never push without this passing.

- `kaggle_submission_avo/` — the **AVO arm's submission notebook** (Qwen3.8-27B-FP8 via vLLM,
  same machine shape and serving config as Corvid). Runs `agent/avo/` with
  `backend="vllm"`.
  - `build_notebook.py` generates `avo-arc3-solver.ipynb`. **Do not hand-edit the
    `.ipynb`.** Unlike the other arms it has **no source dataset**: the 15 modules in
    `AGENT_MODULES` are read off disk at build time and inlined into a cell that writes
    them back out on Kaggle, so the notebook cannot drift from the repo. It attaches
    `amosokello451/corvid-source` *only* for `serving_wheels/` (transformers 5.8.0 +
    huggingface-hub 1.5.0, without which Qwen3.8 will not load) and `serving_reference/`.
    No TAAF or Corvid code is imported, and `_local_validate.py` asserts that.
  - `_stub_server.py` serves the OpenAI wire format from a script, so the vLLM backend can
    be exercised without a GPU.
  - `_local_validate.py` — far stronger than the LLM arm's `compile()`-only check. It
    compiles every cell, byte-compares the inlined source against the repo, cross-checks
    `kernel-metadata.json` against what the cells actually reference, **executes the real
    config/runtime/source/play/report cells** against bundled offline games plus the stub
    server, and asserts the notebook's `game_score` matches `run_offline_test.game_score`.
    Never push without it passing.
  ```
  python kaggle_submission_avo/build_notebook.py
  python kaggle_submission_avo/_local_validate.py
  ```

- `kaggle_submission_corvid_nvfp4/` — the **NVFP4 arm**: Corvid's policy tree on
  keithtyser's Qwen3.8-Flash-Next-NVFP4 serving stack (vLLM nightly extracted from container
  layers, CPU-offloaded n-gram PLE, native 3-token MTP). Differs from the Corvid arm in serving
  only; `ACTIVE_ARMS` and the whole `src/` tree are shared with it.
  - The three inputs are **indivisible**: the pinned vLLM nightly `0.1.dev20073+g8e685d198`
    (never published as wheels, hence the layer extraction), the 135 GB NVFP4 checkpoint, and
    `vllm-patches/radixark_nvfp4_ple_fp8.patch`, which is gated on the stock file's sha256. You
    take all three or none — there is no partial adoption and no wheelhouse path.
  - `serving_setup.py` **hashes itself** against `SOURCE_IDENTITY.json` at startup, so any edit
    (a rename included) makes it refuse to run. `tools/build_nvfp4_bundle.py` recomputes that
    hash and replicates all seven of the host-side `source_identity()` comparisons locally,
    because the failure is a hard stop ~30 min in with the quota already spent.
  - Host gates enforced by the setup script: **64 GiB host RAM** (the PLE is CPU-resident) and
    **34 GiB free disk** before the first layer extracts.
  - `_local_validate.py` compiles every cell, asserts the notebook and the serving layer agree
    on every env-var name (a mismatch silently serves on defaults rather than erroring), proves
    the bundle is reproducible from its generator, and **actually unpickles** both pickles
    through the alias shim. `bundle_source.py` refuses to stage unless it passes.
  ```
  python tools/build_nvfp4_bundle.py --force
  python kaggle_submission_corvid_nvfp4/build_notebook.py
  python kaggle_submission_corvid_nvfp4/_local_validate.py
  python kaggle_submission_corvid_nvfp4/bundle_source.py [--push -m "..."]
  ```

- `kaggle_submission_franzen/` — **the current baseline** (2026-10-02): Daniel Franzen's public Milestone 2
  notebook `dfranzen/arc-agi-3-milestone-2-solution` (LB 27.89; our byte-identical copy drew **27.94** on
  10-01; the field's one-shot copies average 25.77, sd 3.93, so one draw cannot show a change under ~8).
  Duck + Franzen's harness patch (notebook cell 2, `git apply`-ed in cell 4 onto a TAAF bundle that is
  byte-identical to `notebooks/taaf-source-stock`), SGLang Pennyroyal v2.5.3, Intel W4A16 AutoRound
  Flash-Next + INT4 MTP draft, FP8 KV, 10 streams x 128K, priority scheduler. Upstream and write-ups live
  in `notebooks/milestone2/dfranzen/` (sha256-pinned; never edit).
  - `build_notebook.py --arm A [--eval]` / `--all` builds `<arm>/` (submit profile: upstream's 10-game,
    25-min Save & Run; `baseline` is byte-identical in every code cell to the 27.94 notebook) and
    `<arm>-eval/` (Save & Run plays all 25 public games for `EVAL_MINUTES`=120, the rerun's per-game
    share, with an arm banner and a stdout tee). `--rerun` builds `<arm>-rerun/`: `RERUN_PASSES`=2 passes of all 25
    games in flight at once (50 game-runs, 242 min each by upstream's `532*60*concurrency//110`, ~4.2 h). It is
    closer to the rerun's crowding (~110 games on 10 streams). The 120-min eval matched Franzen's rerun-faithful
    4-pass totals but not its per-game results (tn36 1/1/1/1 vs 7/2/1/7), so per-game claims need `--rerun`. `--long` (2026-10-16) builds `<arm>-long/`: one pass of
    all 25 games at `LONG_MINUTES`=500 each, ending before the notebook's soft stop at 8 h 50 min. It is a ceiling probe
    (how far games get with ~4x the time), not the rerun's regime. **RETIRED 2026-10-17 by the user**: retro long
    read 67.37 offline and 20.83 on the LB. Local tests must run at the scored per-game share (`--eval`, `--rerun`,
    `--rerun4`). Never push a `-long` notebook. No profile touches the scored-rerun branch.
  - A lever is `env` (merged into the cell-4 setup env), `cfg` (the SGLang `CFG` dict in cell 12) or
    `patch` (a git diff in `patches/`, rooted at `ARC3-Inference/`, applied right after Franzen's).
    `patches/` is GENERATED by `make_patches.py` from `levers/` against Franzen-patched files. Edit
    `levers/`, rerun it, and never hand-edit a patch (the validator fails on drift).
  - Arm `solvedmem` (`levers/solved_levels.py`, switch `ARC3_SOLVED_LEVEL_MEMORY`): a port of rellik13's
    M85 solved-level memory, his one text addition that helped (+2.8 LB). Each cleared level's facts (the
    winning attempt after its last RESET, the reasoning tail) and the model's own "Rule for level N:" are
    pinned at the end of the system prompt. The pin is spliced in only when the trimmer evicts, so it costs
    no extra prefill. Each game writes `artifacts/<game>_solved_levels.json`.
  - First pair (2026-10-02, `data/run_traces/franzen_*_eval_v1`): baseline **109 levels** in 2 h on the public
    25 (sheetu12b: 41-45). solvedmem 111, inside the noise, but it fired cleanly (93% of rules captured,
    prefix reuse unchanged at 93.7%). solvedmem then drew **LB 30.17**, our best.
  - Arm `solvedmem-compact` (`levers/compaction.py`, switch `ARC3_EVICTION_COMPACTION`): at an eviction, older
    turns lose their thinking, images and repeated boilerplate but keep code, results and facts. **SHELVED
    2026-10-03.** It fired as designed (1.99x the messages kept, no prefill cost) but lost 6 levels to the
    control, and tokens/action rose 9%: the model re-derives its stripped reasoning. Both levers ship in one
    generated `patches/levers.patch`; the hook installs compaction innermost, solved-level memory outermost.
  - Noise: three same-config 120-min runs (109 / 111 / 108 levels) put the run-total sd at ~5 levels. One run
    per arm resolves only ~10+ levels.
  - Arm `solvedmem-truth` (lever `truthfix`, its own `patches/truthfix.patch`): two python-tool bugs from the
    2026-10-04 failure census, fixed inside the sandbox bootstrap. A NameError gets a fresh-namespace note, and
    lazy animation proxies become JSON-serializable. The validator runs the REAL sandbox (bootstrap from a file:
    ~66K chars is over Windows' argv limit) and requires the old failures to reproduce in every other arm.
    `failure_census.py`, `action_census.py` and `tool_errors.py` are the census tools. Their finding: the
    harness leaks only a few percent of tokens.
  - Arm `solvedmem-truth-sched` (lever `schedidx`, `levers/priority_index.py` + `priority_index_table.json`, switch
    `ARC3_PRIORITY_INDEX`): the stream gate gives a freed slot to the waiting game with the best expected score per
    token, from an index over our logged level costs, instead of Franzen's (a + b) * c. `level_costs.py` extracts the
    costs and `scheduler_replay.py` replays the gate. Cross-validated, the replay gives +1.6 score at 50 in flight
    with levels flat, but it does not reproduce the regime gap. The table must equal `scheduler_replay.table_text()`
    (validator). Judge it on score in the rerun profile. RESULT 2026-10-05: 53.84 and 113 levels per pass,
    against the control's 47.15 and 104.5. That is +7 (~9 se), and both passes beat every reference pass. It works by
    giving short (6-level) games more tokens. KEEP: our first own win over Franzen's stack. A second draw (the
    mostly-inert assay run) gave 47.35 / 48.80, so pooled it is ~51.0 / 108 levels (+4.3 points, +4 levels), with
    sd ~4.3 per pass: judge this family on >= 4 passes.
  - Arm `solvedmem-truth-sched-assay` (lever `assay`, `levers/assay_sandbox.snippet`): assay(step) plus
    simulator-gated, move-by-move plans after 60 moves on a level. NOT ADOPTED (2026-10-05). It fired in only 3/50
    game-runs, because HUD or counter cells (e.g. (63,63)) change every move and break the 90% assay. A retry must
    mask them.
  - Arm `solvedmem-truth-notes` (lever `notes`, switch `ARC3_CROSS_GAME_NOTES`, needs solvedmem): Csaky's cross-game
    notes. Each level-up also asks for a 'General lesson:' line. A game's pin carries the other games' lessons, never
    its own game code's. Profile `--rerun4` = 4 passes, 100 in flight, ~8.3 h, against `franzen_own_v3_4pass`
    (104.2 levels, 46.49). RESULT 2026-10-10: 108.4 levels / 51.08, +2.0 at equal tokens. That is NOT ESTABLISHED
    (KEEP needed >= 109).
  - Arm `solvedmem-truth-sched-notes` (schedidx + notes): the shipping candidate. Built and validated 2026-10-10,
    then pushed the same day as v1 (it started despite the spent quota). Pre-registered in the run archive README: on score, KEEP >= 52.0,
    DROP <= 49.0. RESULT 2026-10-11: KEEP, 52.86 / 111.8 levels, our best 4-pass run (schedidx v1's 2-pass 53.84
    did not repeat: 50.20). It is all allocation (+0.8 at
    equal tokens). schedidx's three LB draws (25.70, 28.19, and 28.43 for this arm) sit below the other Franzen-era
    draws (mean 29.40), so hedge the final picks.
  - Arms `sched-notes-rawhist` and `sched-notes-rawhist-richmem` (2026-10-11; the names drop "solvedmem-truth-" to fit
    Kaggle's 50-char title). Lever `rawhist` (`levers/raw_history.py`, `ARC3_RAW_HISTORY`) keeps the model's own reply
    text in history instead of the normalized copy, which the prefix cache misses. It is a port of the user's
    `amosokello451/franzen-history-screen`: reuse 93.0 -> 95.1%, 52 vs 42 levels in one 35-min pair. Lever `richmem`
    (`ARC3_MEMORY_EMPHASIS`, in `solved_levels.py`) keeps whole rules: 41% were cut at 600 chars, in the plan that won.
    It also uses the screen's structured level-up ask. Pre-registered against sched+notes: KEEP >= 55.5, DROP <= 50.5.
    RESULT 2026-10-11: DROP, 50.36 / 106.8 levels, -4.0 levels at equal tokens. Both levers fired: reuse +0.56 pp,
    0 rules cut. sched+notes stays the candidate.
    The validator drives rawhist through a fake server under its wrapper (`__wrapped__` is looked up per call).
  - Lever `seednotes` (2026-10-11, `ARC3_SEED_NOTES_DIR`, in `solved_levels.py`, needs notes). This is the first lever
    with its own Kaggle dataset: a LEVER_SPECS `dataset` key adds it to `dataset_sources`, and
    `LEVER_DATASET_DIRS` names the local folder it uploads from, which the validator mounts in its place.
    - `harvest_lessons.py` pulls 'General lesson:' lines from a run's request logs. It does one bulk download, because
      each `kernels output` call pages the whole ~1,000-file listing. It retries cut downloads.
    - `seed_lessons.py` keeps the 12 lessons that the most different games taught, into `seed_lessons/`.
    - Seeds enter at a game's first request and are never shown to a game code that wrote them.
    - Arms `sched-notes-seed` and `sched-notes-rawhist-richmem-seed`. Pre-registered in the run archive.
    - RESULT 2026-10-12: NOT ESTABLISHED, not shipped. 51.10 / 106.8 levels vs 52.86, -3.8 levels at equal tokens.
      It fired fully (12 seeds, 100/100 starts), but level 1 got no cheaper (x1.08 tokens). Lever counters are
      process-global: take the max over `_solved_levels.json` files, never the sum.
  - Lever `temp10` (2026-10-12, env only: `LOCAL_ANALYZER_TEMPERATURE=1.0`, the model card's thinking-mode value;
    Franzen runs 0.7). Arm `sched-notes-temp10`, pre-registered in the run archive against 52.86. Sampling is the one
    model-side setting never measured here. The validator expects each arm's own temperature. RESULT 2026-10-12
    (pushed as amosokello451): DROP, 47.63 / 102.5 levels, -4.2 levels at equal tokens. It fired: MTP accept
    2.69 -> 2.48. Keep 0.7.
  - Lever `lean` (2026-10-12, `levers/lean_prompts.py`, `ARC3_LEAN_OPENERS`): the user's "less prompting". Ten
    standing tool rules that every opener repeats (all restating the system prompt) were 13-15% of a full late-game
    context. Openers after a game's first drop them, cache-safe. The validator checks in every arm that the exact
    lines still occur in the patched opener. Arm `sched-notes-lean`. RESULT 2026-10-13 (2-hour run, as
    amosokello451): it fired cleanly (reminders 13-15% -> 1-2% of context, compliance held), but NO GAIN: 49.19 / 107
    levels against the older 120-min runs' 49.85 / 109.3. Not shipped. A temperature 0.5 arm,
    `sched-notes-temp05` (lever `temp05`), is built but shelved.
  - 2-hour prompt screens (2026-10-12, the user's call, to save quota): new arms run in the `--eval` profile as a
    same-day pair against `solvedmem-truth-sched-notes-eval` on the other account. A pair flags only gains of ~+4 or
    more. Rule: "2-hour prompt screens" in the run archive README.
  - Lever `retro` (2026-10-15, the user's call after reading github.com/ryanbbrown/Retrodict). It ports
    Retrodict's framework onto our arm. Files: `levers/retro.py` (agent half, `ARC3_RETRO`), and the sandbox and
    solver halves in `levers/retro_sandbox.snippet` / `patches/retro.patch`. Exclusive with assay and checkplan.
    - An action dict may carry `expect` ([row, col, letter] cells) and `expect_level`. The solver stops the batch at
      the first failed prediction, and the sandbox raises PredictionMismatchError (a BaseException).
    - The sandbox gains `board_objects()`, `cell_diff()`, `level_moves()` and `retrodict(step)`.
    - The system prompt gets the audit's C1/C3/C4 corrections and a retrodict/predict/commit Method section. The
      tool schema and two opener lines are reworded.
    - A snap-back FACT line appears when the play area returns to the level's start. It is not a death detector:
      replayed on our boards, that fired in 21 of 25 games.
    - Retrodict's escalation directive fires at 60K / 100K tokens on a level, or after 2 of the model's own RESETs.
    - Arm `sched-notes-retro`. Pre-registered as a 2-hour pair in the run archive README; staged for amosokello451
      in `_push_amos/`.
    - The validator drives the real sandbox, the real `step_env` on a fake game session, and the real ToolAgent, and
      (`retro_chain_live`) the whole path between them. Eval v1 (10-16: 53.80 / 109, inconclusive) never checked an
      `expect`: ToolAgent's `_normalize_python_actions` keeps only action/row/col. The lever now wraps it.
  - Lever `levelnotes` (2026-10-17, the user's "persistent memory"; `ARC3_LEVEL_NOTES` in `solved_levels.py`, needs
    solvedmem). The trimmer drains ~58K of ~116K at once, and 32 of 85 logged levels lost their own first turns that
    way. Before such a trim (request at 80% of the budget, and the level began inside the span the drain removes), the
    opener asks for 'Notes for level N:'. The newest notes join solvedmem's pin at the eviction (no extra prefill) and
    drop out after a level-up. Arm `notes-levelnotes` (no schedidx, after retro's LB 20.83). Pre-registered as a
    same-day 2-hour pair in the run archive; treatment staged in `_push_amos/`. Retro and LB results say gate offline
    only on harm and let the LB judge. Eval v1 pair (10-17): 50.87 / 107 vs control 43.47 / 99, notes captured 97%.
    v2 adds `LEVEL_NOTES_DRAIN_MARGIN` 1.3: a real trim removes up to 63% of the request, and the 4 levels that lost
    their start without notes began just past the drain. The 4-hour `--rerun` pair (10-17) passed every gate: 110.5 levels / 51.84
    per pass against 99 / 44.62, at equal tokens. Notes were pinned at 62 of 63 own-turn trims. Paired d is +7.2
    (t 1.9), and the control drew low twice. It is the best non-schedidx crowded run. LB draw 1 was submitted 10-17
    (ref 57326205); judge it on >= 2 draws.
  - Levers `keepdata` and `failcheck` (2026-10-17, levelnotes v3; arm `notes-levelnotes-keepcheck`). They came from a
    free audit of levelnotes rerun v1. The model acts only through the `python` tool, and reasoning is 89% of its
    output. 27% of reasoning was plans simulated in prose, and 15% of those reached a level-up soon after.
    `benchmark.json` histories replay exactly on the bundled games.
    - `keepdata` (`levers/keep_data.py` + `patches/keepdata.patch`, `ARC3_KEEP_DATA`): literal top-level snippet data
      is restored in later calls on the same level, and retained functions may read it. Any other binding of the name
      drops it. The pool clears at level-up. The sandbox half sees no env, so the patch is its switch.
    - `failcheck` (`ARC3_FAIL_CHECK`, in `solved_levels.py`): after a deliberated plan (>= 5 actions, >= 6K chars of
      reasoning) stays on the level, the opener asks for 'Check for level N:'. The checks join the pin at evictions.
    - Validated PASS through the real sandbox, ToolAgent, prompt builder and trimmer. Pre-registered as a 4 h pair
      against `notes-levelnotes-rerun` (also a levelnotes replicate); treatment staged in `_push_amos/`.
  - The schedidx table refit on 14 newer passes (`level_costs.py --with-new`, `scheduler_replay.py --refit`) LOST
    0.5-1.5 in every replay world. The shipped table stays.
  - Free analysis tools (run on `data/run_traces/<run>`): `serve_stats.py` (prefix reuse, throughput, pool),
    `batch_scaling.py` (tok/s vs running streams: saturated at ~700 at 8-10), `level_curve.py` (levels
    per 15 min), `forward_yield.py` (what a game's next tokens bank, by tokens on the level and stretch length; and
    what the last 5-10% of tokens bought: ~0.2-0.5 score, so throughput and long-stretch gate levers are closed), `context_trace.py` / `resume_profile.py` / `tool_profile.py` (per-game request logs:
    evictions, context composition, tool errors), `compaction_replay.py` (real evictions with vs without the
    lever). `tools/kaggle_quota.py` prints the GPU quota and its refresh time. Pull only what you need with
    `--file-pattern`; a game's request log is ~100 MB.
  - `_local_validate.py` checks the local tree against `bundle_manifest.json`, compiles every cell through
    IPython's transform, and **executes cells 4, 10, 14 and 16 for real**: the notebook's own `git apply`
    lines, the patched tool_agent import (128K / 12K / 10 streams), and the pickled solver in both
    branches. It also fails any exported env key that the patched tree never reads. Never push without it.
  ```
  python kaggle_submission_franzen/make_patches.py        # after editing levers/
  python kaggle_submission_franzen/build_notebook.py --all
  python kaggle_submission_franzen/_local_validate.py --all
  powershell -ExecutionPolicy Bypass -File tools\push_as_nancy.ps1 -Dir kaggle_submission_franzen\baseline-eval -DryRun
  ```

- `kaggle_submission_sheet/` — the previous baseline (2026-09-27): Scott Le Grand's public
  `taaf-flashnext-sheetu12b-0922` (LB 5.19; our byte-identical copy drew 4.55). Duck on
  keithtyser's NVFP4 stack plus Scott's "agentfix" runtime patches in cell 10 (2 history images, tolerant
  world-model parser, animation frames + a frame contact-sheet image, board upscale 12). It attaches
  keithtyser's datasets directly -- no source bundle of ours.
  - FP8 KV is impossible on keith's pinned vLLM nightly (`Qwen3.8-Flash-Next QSA requires a BF16 main KV
    cache`, killed `sheetu12b-kvfp8` at init); the build asserts `TAAF_VLLM_KV_CACHE_DTYPE=auto`. It works
    on SGLang Pennyroyal and vLLM main e975732, which is how the Franzen stack runs it.
  - Round 3 (Milestone-2 submission, target public-25 17): `stack` = throttle (upstream F10 re-armed at 16
    steps via a `LEVER_SPECS` `override`) + `agentfix_images.py` (F24, distinct previous boards) +
    `agentfix_reentry.py` (F25, yield re-entries send a continuation line) + chrono; `stack-mem` adds F21,
    `stack-lite` drops F25. Decision rule in the run archive README.
  - `build_notebook.py --arm {baseline,refresh,memory,chrono,img1,seqs8,stack,stack-mem,stack-lite,mem-noop,mem-idle,mem-tools}` builds `<arm>/notebook.ipynb` +
    `kernel-metadata.json` from the sha256-pinned `_upstream/` copy via named, exactly-once patches; each
    arm is one lever from `LEVER_SPECS`. **Do not hand-edit the built notebooks.** Every arm drops
    upstream's dead `LOCAL_ANALYZER_CONTEXT_WINDOW=16384` line (the setup env overrides it to 32768; really
    running 16K cost `nvfp4_v5` 43% of its levels), asserts 32768 in-cell, tees stdout to `stdout.log`,
    tags timing lines per game, and carries F22 (trim events).
  - Lever modules, inlined verbatim: `agentfix_refresh.py` (F20, fresh context after 16 stuck steps --
    neutral in v1, off since), `agentfix_memory.py` (F21, action model survives a level-up, tagged for
    re-test), `agentfix_chrono.py` (F23, chronological whole-step frame sheet), `agentfix_instrument.py`
    (F22, model-invisible trim events), `agentfix_noop.py` (F26, killed: inside the noise) and
    `agentfix_idle.py` (F27, killed: -8 levels), `agentfix_tools.py` (F28, `changes`/`tiles`/`search`/`path`
    pasted into the sandbox bootstrap -- arm `mem-tools`, pre-registered in the run archive README "Phase 4").
  - F28 runs in the sandbox child, so it prints nothing: `run_report.py` measures its use from the analysis
    transcripts (tool calls naming a helper; tool-code share of output, 15.2% in memory v1). The patched
    bootstrap is ~35k chars -- fine on Linux (128 KiB per argv string), over Windows' 32,767-char command
    line, so the validator runs the same bootstrap from a file on Windows.
  - `_local_validate.py` executes cells 3 and 10 **for real** against `notebooks/taaf-source-stock`
    (byte-identical to what keith ships) and unit-tests F20. Never push without it passing.
  - `run_report.py <run> <baselines...> --arm A` prints serving/steps/levels and the pre-registered
    gates. Baselines: `data/run_traces/sheetu12b_ours_0926`, `sheetu12b_scott_0922`.
  ```
  python kaggle_submission_sheet/build_notebook.py --all
  python kaggle_submission_sheet/_local_validate.py --all
  powershell -ExecutionPolicy Bypass -File tools\push_as_nancy.ps1 -Dir kaggle_submission_sheet\refresh -DryRun
  ```

- `notebooks/taaf-source-stock/` and `notebooks/nvfp4-serving-stock/` — the byte-identical
  upstream sources behind the 2.18 draw and the NVFP4 arm respectively. **Never edit either**;
  they are the only diff baselines we have, and each `SOURCE_IDENTITY.json` is a hash manifest
  that an in-place edit would invalidate. Our changes go in `notebooks/corvid-source/`
  (`python tools/rebrand_corvid.py --force`) and `notebooks/corvid-nvfp4-source/`
  (`python tools/build_nvfp4_bundle.py --force`).

- `notebooks/` — reference material from other competitors/frameworks (the Tufa Labs
  "Duck" harness winning notebook, the TAAF framework source bundle). This is inspiration/
  ported-from material, not code maintained as part of this project.
  `notebooks/milestone2/` holds the four public 20+ Milestone 2 solutions (Franzen, Lord Han Solo,
  rellik13, face-of-agi) with write-ups, source bundles and the forum comparison table. See its
  README for provenance. Lord Han Solo's kernel 404s since 10-02, so our copy is the only one.

## Commands

Local dev/testing (no network, no Kaggle risk):
```
python run_offline_test.py --solver classical --games 2
python run_offline_test.py --solver claude --model haiku --game-id wa30 --max-actions 40
python run_offline_test.py --solver claude --model sonnet --out results.json
```
`--solver classical` is free and matches what can actually run in the scored rerun;
`--solver claude` costs Claude usage and is dev/testing only.

The AVO research arm (also `--solver`, also dev-only — and the most expensive thing here):
```
python run_offline_test.py --solver avo --game-id lp85 --model sonnet --max-actions 200 --out avo.json
python run_offline_test.py --solver avo --game-id lp85 --policy no_world_model --no-supervisor   # control
```
Notes that will otherwise cost you a run:
- `--max-actions` defaults to **80, which is below the level-1 baseline** for dc22 (59),
  wa30 (71), sk48 (61) and g50t (78). Use 200. Below the baseline a level cannot complete,
  so RHAE is structurally 0 and the run measures nothing.
- Budget before starting: a 20-action haiku run cost **$1.24 and 16 minutes**. Scale that
  before launching 25 games.
- `--workspace DIR` keeps the per-game agent workspaces (notes, world model, evidence)
  instead of dropping them in a temp dir. They are the most informative artifact of a run.
- The runner prints RHAE using the official formula and **separately flags suspected engine
  bypasses** (`detect_bypass` in `run_offline_test.py`). 18 of the 25 public games are
  winnable via a repeated `ACTION6` at a fixed coordinate; a direct-interaction agent is
  exactly the thing that finds one, and that RHAE is meaningless. Headline the
  bypass-excluded number.
- Start on the 7 tier-A stable games (`tools/score_run.py:25-31`) — the rest flip between
  runs and need n>=4 passes to read at all.

Rebuild and validate the classical Kaggle notebook after editing `build_notebook.py`:
```
python kaggle_submission/build_notebook.py
python kaggle_submission/_local_validate.py
```

Sanity-check the LLM notebook's cells without spending GPU time:
```
python kaggle_submission_llm/_syntax_check.py
```

Rebuild the Corvid arm (the leading submission) after editing `notebooks/corvid-source/`:
```
python tools/rebrand_corvid.py --force        # only after the stock tree changes
python kaggle_submission_corvid/build_notebook.py
python kaggle_submission_corvid/_local_validate.py
python kaggle_submission_corvid/bundle_source.py [--push -m "..."]
```

Score a Kaggle run output. `cap efficiency` is the metric that separates the two ways we lose
points — levels never reached, versus levels reached above baseline pace:
```
python tools/score_run.py <run-output-dir> [<baseline-run-dir>]
```
Gate on dead-action rate, tokens/action, tier-A regression and non-zero count. **Never gate on
offline mean score** — across the archived runs it is anti-correlated with the leaderboard
(r = −0.617). See `data/run_archive/README.md`.

There is no lint/build/test suite for the top-level `agent/` package (no pytest/ruff
config at repo root) — `run_offline_test.py` and the `_local_validate.py`/`_syntax_check.py`
scripts above are the closest thing to verification.

The vendored `data/ARC-AGI-3-Agents/` has its own commands (uv-managed): `uv run main.py
--agent=random --game=ls20` to run an agent, `uv run pytest` for its test suite — these
apply only within that subtree.

## Internet-disabled constraint

The scored Kaggle rerun runs with no internet access. This is why:
- The classical solver has zero network/LLM dependency and is the only strategy that can
  be a real submission.
- `data/arc_agi_3_wheels/` exists so the notebook can `pip install --no-index` instead of
  reaching PyPI.
- `kernel-metadata.json` in both `kaggle_submission*/` dirs sets `enable_internet: false`.
- The Claude-backed agent (`agent/claude_backend.py`, `--solver claude`) is explicitly
  dev/testing-only and must never be treated as a candidate for the actual submission
  notebook.
