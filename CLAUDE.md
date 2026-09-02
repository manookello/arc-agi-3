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

- `notebooks/taaf-source-stock/` and `notebooks/nvfp4-serving-stock/` — the byte-identical
  upstream sources behind the 2.18 draw and the NVFP4 arm respectively. **Never edit either**;
  they are the only diff baselines we have, and each `SOURCE_IDENTITY.json` is a hash manifest
  that an in-place edit would invalidate. Our changes go in `notebooks/corvid-source/`
  (`python tools/rebrand_corvid.py --force`) and `notebooks/corvid-nvfp4-source/`
  (`python tools/build_nvfp4_bundle.py --force`).

- `notebooks/` — reference material from other competitors/frameworks (the Tufa Labs
  "Duck" harness winning notebook, the TAAF framework source bundle). This is inspiration/
  ported-from material, not code maintained as part of this project.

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
