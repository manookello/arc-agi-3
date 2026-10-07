# Stage 1 — self-distill Flash-Next from its own hindsight (plan, 2026-10-06)

**Status: CLOSED 2026-10-07.** The probe showed Kaggle can't train it, and the user can't provide the ≥ 141 GB
GPUs it needs. Kept for the record and for a future competition. The method is untested, not refuted.

> **Update 2026-10-07:** the compute assumption may be wrong in our favour. See `HARNESS_AND_MODEL.md`.
> - The Intel W4A16 checkpoint keeps every LoRA target in BF16, and transformers 5.19 can train `qwen4_exp`. A
>   LoRA would then merge with no re-quantization, which drops §6 step 2.
> - `kaggle_train_probe/` tests this on Kaggle's own RTX PRO 6000 (decision rule in the run archive README). If it
>   passes, §4's rented node is not needed.
> - The rendering contract for training data is settled: 192/192 logged requests re-render to SGLang's exact
>   token count.
>
> **Probe result 2026-10-07 (v3; run archive README): Kaggle is OUT.**
> - load and reference pass. **Train fails:** 8K steps run, 16K OOMs.
> - Speed is ~53 tok/s training, so the 3 x 2,000-state plan is ~310 GPU-h.
> - A node is still required for §4. But the probe shows it can train the INT4 base directly, with no BF16
>   download, no FSDP, and no §6 step 2.
> - It needs ≥ 141 GB GPUs: an 80 GB H100 cannot fit an 8K step.

## 1. Why this, now

- **The gate passed** (`data/run_archive/README.md`, "G0-F"), on 149 real Franzen-harness decisions and 673 episodes.
  - Shown how its own run later finished the level (c2), Flash-Next's next move got closer to the goal **+13.9 pp**
    more often [+6.3, +21.5], against a pre-registered bar of 12.1.
  - On the 27B the same gap was +3.8 with its CI including zero.
- **On-policy self-distillation (OPSD, Tufa Labs, arXiv 2605.30070)** trains the model to make, *without* hindsight,
  the move it would make *with* it. Its predictive law says the gain is bounded by that gap, and ours is now non-zero.
- **It is the only lever left with room for +10 or more.** The deep-research report
  (`reports/Reaching 70 on ARC3 public games.md`) found that inference-side levers top out at ~53-56 on the public 25.
  Across 32 crowded passes, every game at its own best depth would score 76. The model can clear those levels; it
  does not clear them consistently, and that is what training on hindsight targets.

**What success means:** a W4A16 checkpoint, served by the same stack, that beats the scheduler notebook (`schedidx`,
**50.7** on the public 25) by **≥ +4** over 2 passes. The public 25 are never trained on.

## 2. Method

| | |
|---|---|
| student | Flash-Next + LoRA, on the exact prompt the harness sends (no hindsight) |
| self-teacher | the same weights (an EMA of the LoRA), the same prompt **plus c2**: "from exactly this board, this level was completed N actions later, by: …" |
| data | decision points from the model's **own** runs on **community games** (non-public), on levels that run later cleared without a RESET |
| loss | token-level reverse KL(student ‖ stop-grad teacher) on the **student's own sampled tokens** (top-k = 20 logits) |
| why not SFT | our three SFT adapters imitated winning turns and learned to act sooner (v1: −40% levels). Reverse KL on the student's own samples is mode-seeking: it cannot pull the model toward actions it would not produce |

Only c2 is distilled. c1 (mechanics) missed its bar, and c3 (oracle solutions) is never trained on.

## 3. Data: the model's own play on 249 community games

- **Games.** `data/arc_interactive_community/environment_files`: 252 ARC-AGI-3 environments (MIT), 249 outside the
  public 25, also staged as `amosokello451/arc3-unseen-games`. Their metadata baselines are unreliable; the
  memory note "community games metadata unreliable" has 201 of 249 disagreeing with the engine. So the runner
  takes level counts from the engine and pads baselines, which only affects scoring and nothing we train on.
- **Rollouts.** Run the `solvedmem-truth-sched` arm's harness unchanged, Franzen's code with request logs on, on the
  rented node. 1 pass over the 249 games at the rerun's per-game share (~175k tokens per game, the mean in all
  three regimes we measured) is ~44M tokens. Flash-Next has 6B active parameters, so this is hours on an 8-GPU node, not days.
- **States.** `tools/g0f_build.py` already turns request logs plus `benchmark.json` into verified states with c2,
  and needs only the run name and game list (`G0F_*` env). Keep turn starts on levels the run later cleared without
  a RESET.
  - In G0-F, 80 of 163 turn starts (49%) had a c2. Community games are likely harder, so plan on a third.
  - At an assumed 50-100 turn starts per game-run, that is roughly **4,000-8,000 c2 states**. K1 measures it.
- **Splits.** Hold out 25 community games for gate K2. The public 25 are evaluation only.

## 4. Compute (the user provides)

**Weights.** Flash-Next in bf16 is ~250 GB, plus a 51B n-gram table (~100 GB bf16, frozen; it can stay FP8 or sit
on the host). The 4B MTP head is not trained. The LoRA is a few hundred MB.

**Node.** One of:
- **8x H100 80 GB** (640 GB), or
- **4x H200 141 GB** (564 GB),

with ≥ 1 TB of RAM and ≥ 2 TB of NVMe.

**Training.** FSDP/ZeRO-3 shards the frozen base. LoRA on attention, the shared expert and the router-adjacent
projections; the routed experts stay frozen at first, to keep MoE training stable (the failure two other teams
report). If HF training of the hybrid DeltaNet/QSA layers is too slow, miles or slime (both of which Tufa forked)
are the fallback.

**Context.** Harness prompts run up to the 128K window (an eviction re-prefills ~85K). Train at **≤ 32k**, re-rendered with the harness's own trimmer at a
32k budget, and check in K2 that the gain survives full-length prompts.

**Software.**
- SGLang or vLLM with LoRA, for rollouts and student sampling.
- transformers 5.8 (needed for Qwen3.8) with PEFT, for teacher/student log-probs and training.
- auto-round, for W4A16.
- The OPSD reference code is `Tufalabs/opsd-predictive-law`.

**Node hours and cost.**

| step | node hours |
|---|---|
| setup | ~8 |
| rollouts | 6-12 |
| 3 OPSD cycles | ~24 |
| quantization | ~6 |
| evaluations | ~6 |
| **total** | **~50-60 active, ~80-100 with debugging** |

At typical rates of roughly **$2-4 per H100-hour** (check current prices), that is about **$1,000-3,000**. Stop the
node whenever it is idle.

## 5. Training loop (3 cycles)

Each cycle:
1. Sample the student, 1 response, on ~2,000 train states with the current LoRA.
2. Teacher log-probs on those tokens: the same weights plus c2, top-k 20.
3. Reverse-KL update.
4. Update the EMA teacher.

Start points: LR 1e-5, LoRA r 16, 1 epoch per cycle. These are the 27B design's values (`TTT_DESIGN.md` §4) and are
untested at this scale. Checkpoint every cycle, and run K2 after every cycle.

## 6. Packaging for Kaggle

1. Merge the LoRA into bf16.
2. Run auto-round W4A16, reproducing Intel's Flash-Next recipe.
3. Upload as a **private Kaggle model** (the same size as the Intel W4A16 checkpoint it replaces).
4. Point the `solvedmem-truth-sched` arm's model path at it. Keep the stack's INT4 MTP draft, accepting lower
   acceptance, or drop speculative decoding if acceptance collapses.

Winners must publish weights and method (competition rules), so the release is part of the plan, not an afterthought.

## 7. Gates (pre-registered; any fail stops Stage 1)

| gate | when | test | pass | kill |
|---|---|---|---|---|
| **K0 setup** | 10-08 | bf16 Flash-Next in the harness on the node reproduces G0-F's student on the 149 public states | progress within 6 pp of G0-F's 11.4% / 13.4% (two reps) | infra not working by 10-09 |
| **K1 data** | 10-10 | c2 states from community rollouts | ≥ 2,000 verified states | < 2,000 |
| **K2 learning** | after each cycle | G0-F student condition on **held-out** community states and the 149 public states, LoRA vs base, full-length prompts | progress **≥ +5 pp** over base (about a third of the +13.9 gap) **and** progress per committed move ≥ +3 pp | < +2 pp after cycle 2, or the gain is all commit rate |
| **K2.5 quantization** | 10-16 | the same test on the W4A16 merge | within 2 pp of the bf16 LoRA; decode within 10% of base | worse |
| **K3 play** | 10-18 → 10-21 | Kaggle rerun profile (2 passes, ~4.25 GPU-h) on the public 25, against schedidx 50.7 | **≥ 54.7** and ≥ 110 levels per pass | ≤ 50.7, or levels ≤ 104 |

Between K3's pass and kill lines: one repeat run, if quota and time allow; otherwise do not ship.
Never gate on a single leaderboard draw (sd ~4).

## 8. Timeline

| dates | work |
|---|---|
| 10-07 → 10-08 | provision the node, install, load bf16, **K0** |
| 10-08 → 10-10 | community rollouts and state build (`g0f_build.py`), **K1** |
| 10-10 → 10-15 | 3 OPSD cycles, **K2** after each |
| 10-15 → 10-17 | merge, W4A16, upload the private Kaggle model, **K2.5** |
| 10-17 → 10-21 | **K3** on Kaggle (the quota refreshes 10-10 and 10-17, 6 h each) |
| **10-22** | **kill date**: decide what is selected as final |
| 10-26 | public-notebook and team-merger cutoff |
| 11-02 | final selections: one schedidx submission, plus the trained model if K3 passed (else the hedge pair) |

## 9. Risks

- **Other teams failed to train this model.** SFT on H200s and RL on miles gave no gain ("finetuning Flash Next is
  very difficult because it's an MoE").
  - Mitigations: a different objective (OPSD from our own hindsight, gated by a measured gap), frozen routed
    experts, small LR, and K2 after every cycle.
- **Part of the gap is acting more.** With c2 the model committed a move 91.1% of the time, against 77.9% for the
  student, and an episode with no move scores 0.
  - Per committed move, the gap still holds: 25.0% against 14.6% progress.
  - But "commit sooner" is exactly how our SFT adapters lost 40% of their levels. K2 therefore gates on progress
    per committed move as well.
- **The gap is narrow** (+13.9 against a 12.1 bar, on 79 c2 states). The realistic outcome is a fraction of the gap,
  perhaps +2 to +6 points on the public 25, not +20.
- **A better move is not more levels.** K3 is the only test that counts.
- **Long-context mismatch.** We train at 32k against 57-118k in play; K2 checks this on full-length prompts.
- **Quantization can erase a small gain.** K2.5 checks it.
- **Licence.** Whether the Qwen Community License is prize-eligible is unanswered by the host. A fine-tune inherits
  that question.
- **Time.** Kaggle quota is 6 h/week and K3 needs ~4.25 h. Any slip past 10-22 means shipping the hedge pair.

## 10. What is needed from the user

1. **A GPU node** (8x H100 or 4x H200) with SSH access, or someone to run scripts on it, plus a budget of
   ~$1-3k.
2. **A Hugging Face token** to pull the bf16 weights (~350 GB), and the Kaggle credentials already in use, to upload
   the private model.
3. **A go / no-go** at each gate.

## 11. Reused, not rebuilt

- `tools/g0f_build.py`: states with c2, verified against images.
- `kaggle_g0f/`: the G0-F gate, reused as K0/K2.
- `tools/g0_score.py`: the engine scorer.
- `kaggle_submission_franzen/`: the harness arm, the rerun profile and validators.
- `tools/push_as_nancy.ps1`.
- `kaggle_ttt_probe/` and `kaggle_sft_train_v3/`: LoRA and serving lessons from the 27B.
- `TTT_DESIGN.md`: the original ladder, which this updates for Flash-Next.
