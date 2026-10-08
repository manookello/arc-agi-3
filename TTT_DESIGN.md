# Test-time training — design (2026-09-24)

> **Update 2026-10-06:** G0 re-run on Qwen3.8-Flash-Next in Franzen's harness (G0-F) **PASSED**. c2 level
> hindsight gave +13.9 pp progress against a 12.1 floor. The Flash-Next version of Stage 1 is in `STAGE1_PLAN.md`.
> The 27B verdict below stands for the 27B.

**Status: CLOSED at G0, 2026-09-24.** The gate ran (`data/run_archive/README.md`, "TTT gate G0 —
result"): neither test-time context cleared its pre-registered floor, and even a literal level solution
improved the model's moves by only +4.3 pp on progress (CI includes zero). OPSD's ceiling is the
self-teacher's advantage, and there is almost none. Stages 1-2 were not built. The design is kept as the
record of what was tested and why.

## 1. Why this, and why now

Everything cheaper has been measured and closed this month: harness levers (serving, observation,
triage, AVO), and static post-training — three SFT adapters, held-out loss −15% each time, none beat the
base model in play (v3: 13.7 vs 15.3 levels/pass on the held-out 12). The teams above 12 on the board are
ARC's model-training establishment (NVARC, the ARChitects), whose published method both years is
test-time training, and Tufa's own research line is **on-policy self-distillation from world feedback**
(OPSD, arXiv 2605.30070).

**Timeline.** Milestone 2 closes 2026-09-30 — a checkpoint, not this design's target; until then the
production NVFP4 config is resubmitted daily. The competition closes **2026-11-02**, 5½ weeks out. The
winners' Milestone 2 disclosures (expected shortly after 09-30) are read the day they appear and can
change §3 before anything is trained.

## 2. Why OPSD rather than a fourth SFT

Our SFT failed the same way three times: off-policy imitation of *winning turns* teaches the model to act
sooner (v1 +8 pp act share, −40% levels), and fixing the data mix or the selection only shrank the damage.

OPSD changes the objective, not the data:

- **Student:** the model on the exact prompt the harness sends.
- **Self-teacher:** the same weights (an EMA of the student's LoRA), given **privileged context** `c` the
  student does not have — here, *world feedback*: what actions did, and how the level was eventually won.
- **Loss:** token-level reverse KL(student ‖ stopgrad teacher) on the **student's own** rollouts. The
  student is never shown someone else's winning turn; it is pulled, on its own outputs, toward what it
  would have said had it known the consequences. Reverse KL is mode-seeking, so it cannot copy a
  distribution of actions it would not itself produce.
- **The predictive law** (the paper's result, R² 0.95–0.996 across contexts and model families): the
  **student–teacher gap measured before training** linearly predicts the final gain. That gives a cheap
  go/no-go gate *before* building a trainer — the thing our SFT line never had (its proxy measured drift,
  not headroom, and proved non-repeatable).

Caveat on the record: the paper's evidence is code generation (LiveCodeBench) at ≤ 8B. Nobody has shown
OPSD on an interactive benchmark. G0 exists to find out cheaply.

## 3. Privileged contexts — only what a test-time agent could actually have

| `c` | content | available in the scored rerun? |
|---|---|---|
| **c1 consequence** | for the state's candidate actions: what each did (interior diff, HUD-only, dead) | yes — from the agent's own later record, or by probing |
| **c2 level hindsight** | the action sequence that completed this level, and the completion board | yes, for every level the agent itself cleared |
| **c3 oracle** (gate only) | the ground-truth solution of this level (`jihangli1121/arc-agi-3-replays-v1`) | **no** — upper bound only, to size the headroom |

c3 must never reach a trained adapter that ships: it is the public 25's answers (see
`tools/replay_solution.py`'s warning). It only calibrates how large a gap *could* be.

## 4. The ladder

### G0 — measure the gap (inference only, ~2 GPU-h, ~3 days of build)

The predictive law as an experiment. For a fixed set of states, sample the student's next tool call and
the teacher's (per `c`), execute each proposed action in the **offline engine** from that state, and score
it.

- **States — as built.** 163 real harness requests from the held-out corpus, each rebuilt in the engine
  and verified against the request's board (857/857 faithful). Moves are played out in the harness's own
  python sandbox until `action(...)` commits one. Solutions per level come from the shortest completing
  attempt in our archived runs, or a ground-truth replay where one downloaded. Primary reads: **progress**
  (playfield strictly closer to the level's goal board) over all states, and **on_path** over the 66
  on-path states — replay states alone were rejected because mid-level agents are almost never on the
  solution path, which would have made on_path ~0 for every condition and G0 void by construction.
  Tools: `tools/g0_build.py`, `kaggle_g0/`, `tools/g0_score.py` (with `--selftest`).
- **Engine replay first — DONE 2026-09-24.** `python tools/engine_replay_check.py
  data/run_traces/baseline3x_v23`: **74/75 game-runs reproduce exactly** from RESET, all 25 games, clicks
  included. The one exception (su15 p2) diverges only at its final action, a RESET after 45 matching
  moves — a terminal-reset recording artefact, not nondeterministic dynamics. The offline engine is a
  valid action oracle for G0.
- **Repeatability built in** — the v3 gate's lesson (greedy decoding changed 15–21% of answers between
  runs). Student and teacher are sampled **twice each**, same seeds, same server; the run-to-run
  disagreement is the instrument's noise, measured in the same run as the gap.
- **Metric.** Gap = teacher − student on on-path rate (a) and non-dead rate (b), per `c`, paired by state
  with a bootstrap CI.
- **Pass:** for c1 or c2, a primary-read gap ≥ max(5 pp, 2× measured noise) with the CI excluding zero.
  **c3 is the positive control:** if it clears neither primary read, G0 is VOID, not a kill.
- **Kill:** c1 and c2 both inside noise → OPSD has nothing to distil at test time; post-training closes
  entirely and the remaining weeks go to daily draws plus harness singles.

### Stage 1 — offline OPSD adapter (only if G0 passes; ~1 week, ~8 GPU-h)

Proves the objective moves *play*, using infrastructure that already works, before any in-run loop.

- **Model:** `Qwen3.8-27B-FP8`, LoRA r=16 on the bf16-dequantized base (`kaggle_ttt_probe` Path A: 1.77
  s/step at 4,096 tok, 60 GB; `kaggle_sft_train_v3`: 3.73M tok/GPU-h, cap 16,384).
- **Loop, one Kaggle session:** vLLM (with the current adapter, `--lora-modules`) generates student
  rollouts on train-split states → stop vLLM → HF computes teacher (EMA adapter + `c`) and student
  log-probs on those tokens, top-k=20 KL, backward → update EMA → restart vLLM. ~8–10 cycles of ~64
  rollouts; ~15 min fixed overhead per cycle (weight load 460 s + boot 445 s), so ~5–6 h per session.
- **Evaluation:** the existing held-out pipeline, unchanged — `kaggle_sft_eval/build_notebook.py
  --base-rev bcc0474`, 12 held-out games × 3 passes, `tools/heldout_levels.py`, 36/36 prompts through the
  adapter as the mechanism check. **Pass:** mean > 15.3 by ≥ 3.5 levels/pass (the SFT bar). **Kill:** ≤ 15.3.
- **Reported, not gated:** act share, dead-action rate, levels beyond the first.

### Stage 2 — in-run TTT (only if Stage 1 passes; ~1½ weeks)

The same objective, trained on the **private games' own feedback** during the scored rerun.

- **Shared adapter across games**, not one per game: 110 per-game trainings do not fit, and a shared
  adapter also learns the engine's conventions from the test set itself (NVARC's collective-TTT shape).
- **Schedule:** 110 games / 28 slots ≈ 4 waves. Training events at wave boundaries 1→2 and 2→3, on c1/c2
  built from waves so far; waves 2–4 play with the updated adapter. The pool refills continuously today
  (`solver.py:898`), so this needs a **barrier** at the boundary and **per-game clocks paused** during
  training, or in-flight games lose ~20 min each. Budget: 2 events × (~15 min overhead + ~15 min training)
  ≈ 1 h of the ~9 h rerun, taken from the per-game cap (`run.py:624`), which must be re-derived.
- **Serving:** Path A (stop → train → restart with `--lora-modules`). Runtime hot-load is optional; the
  probe proved the endpoint exists only with `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` and never proved
  generation through it.
- **Gate:** a full offline 25-game rehearsal at the rerun's shape (waves, barrier, 2 events) against the
  FP8 control, levels at n=2. Then submission.

## 5. The handicap this has to overcome

LoRA training and serving are proven on **FP8 27B** only. Production is **NVFP4 Flash-Next**, whose draws
run 2.6–3.8 against the FP8 family's ~2.2; its 81.8 GiB of weights leave no room to train on the card, and
LoRA on its pinned nightly vLLM is untested. So TTT must first **recover ~1 LB point** before it pays.
Stage 1's gate compares against the FP8 control (like for like), but the **submission decision compares
against the NVFP4 band**: an FP8+TTT config is submitted only if its offline levels exceed the NVFP4
stock run's (38 on the public 25).

## 6. Calendar (≈ 40 GPU-h of the remaining quota)

| dates | work | GPU |
|---|---|---|
| 09-24 → 09-27 | engine-replay check; G0 state set (replays + archived runs) and scorer; G0 notebook | 0 |
| 09-28 | **G0 run** | ~2 h |
| 09-30 → 10-01 | read Milestone 2 disclosures; revise §3–4 if they change the picture | 0 |
| 10-01 → 10-07 | Stage 1 trainer, one training session, held-out eval | ~10 h |
| 10-08 → 10-18 | Stage 2: barrier + clock pause, in-run loop, rehearsal ×2 | ~15 h |
| 10-19 → 11-02 | hold the best config, submit daily | ~10 h |

Each row is contingent on the gate before it. A kill at G0 or Stage 1 is a result, archived the same day.

## 7. Reused, not rebuilt

`kaggle_ttt_probe/` (Path A training on this card, offline wheels, the vLLM boot matrix) ·
`kaggle_sft_train_v3/` (LoRA trainer, 16K cap, schedule sizing) · `kaggle_sft_eval/` (`--base-rev`,
held-out filter, LoRA serving patches) · `tools/build_sft_dataset.py` (prompt replay from transcripts) ·
`tools/heldout_levels.py` · `tools/push_as_nancy.ps1 -DryRun` · `agent/avo/observation.interior_key` ·
the offline engine (`arc_agi.Arcade` OFFLINE) as the action oracle.
