# Run archive — offline Kaggle runs, paired with their leaderboard score

## How to judge a run — read this before quoting any number

**Never gate on offline mean score.** It is *anti*-correlated with the leaderboard, and this is
now confirmed twice from independent data:

* our archive: **r = −0.617**
* six other teams, self-reported in Kaggle discussion 732854: **r = −0.445**. The highest local
  score in that thread (6.8) has nearly the worst leaderboard (1.19); the lowest (2.8) has the
  best (2.40).

Gate on these three instead, in this order:

1. **`python tools/dead_action_rate.py BASELINE NEW`** — pooled dead-action rate, r = −0.797,
   permutation p = 0.019. The only offline metric that has ever ranked configs correctly.
2. **level-ups per 100 actions** (printed by the same tool). Catches the failure mode dead-rate
   misses: an arm that buys actions and spends them worse. `reasoning_low_v1` doubled actions and
   halved this.
3. **breadth on the 252 ARC-Interactive community games** —
   `run_offline_test.py --env-dir <arc-interactive>/environment_files`. The bundled 25 are
   saturated (all beatable by non-intelligent play, 18 via an `ACTION6(0,0)` bypass) and the
   scored rerun plays 110 unseen games.

Two failure families are closed; do not reopen either without new evidence:

* **buying more actions** — `batching` (−6%), `output-cap` (null), `context-window` (−42%),
  `mtp-spec` (+27% decode, 0 actions), `reasoning-effort` (+88% actions, −19% levels),
  `serving-v22` (+20% actions, dead 45.1%). Action count is not the constraint; action quality is.
* **tuning the serving config** — the four above plus `vllm-0271` (FlashInfer refused Blackwell),
  and romantamrazov's own V31 config scores 1.60 in the wild.

## Where the dead actions actually are — read this before designing a click arm

Measured 2026-09-02 over three archived runs' real frames (scratch script; the state machine it
replays is `dead-signature` in `tools/rebrand_corvid.py`). Dead = the 3-cell-border-masked board
is one the game has already been in, i.e. the gate's own definition:

| run | actions | dead | clicks | dead clicks | **share of dead that are MOVES** |
|---|---|---|---|---|---|
| `corvid_rebrand_control` | 2270 | 40.7% | 626 (27.6%) | 211 (33.7% of clicks) | **77.2%** |
| `motionchannel_v19` | 2318 | 37.9% | 839 (36.2%) | 298 (35.5%) | **66.1%** |
| `batching_v1` | 2126 | 42.0% | 829 (39.0%) | 341 (41.1%) | **61.8%** |

**Two thirds to three quarters of every wasted action is a movement action, not a click.** Any
mechanism that suppresses clicks — however well it generalises — is fishing in a quarter of the
pond. This is why `dead-signature` (ported from Reki, the milestone-1 2nd place) was measured and
parked: at K=2 it refuses 20–52 clicks per run, about 1–2% of the action budget, against a
leaderboard noise floor of ±0.6. The mechanism works; the target was wrong.

Note also the trap that made the first pass of that measurement wrong by 6x: `board_changed` and
"dead" are **not** the same signal. 93% of the control's clicks changed the board, and 33.7% of
them were still dead, because a click can change the board and return it to a state already seen.
Reki's port uses `board_changed`; our gate uses revisited-state. Sweep on the one you gate on.

---

Every historical run artifact previously lived only in per-session Claude scratchpads under
`%TEMP%`, which are cleaned without warning. `tools/dead_action_rate.py` — the only offline metric
that has ever correlated with the leaderboard — needs `intermediate_states.pkl`, so losing these
would destroy the baseline for the one instrument we trust. Archived here 2026-08-06.

| dir | LB | offline mean | levels | actions | dead-action rate | notes |
|---|---|---|---|---|---|---|
| `v5log_LB1.15` | 1.15 | 1.10 | 15 | 2520 | 47.4% | `evaluation.json` only — no actions data, no pkl |
| `v8out_LB1.03` | 1.03 | 3.05 | 19 | 3933 | 49.2% | 8 h/game shape, not comparable to the 2.2 h runs |
| `v15_LB1.15` | 1.15 | 1.09 | 15 | 2895 | 45.7% | window 24576, KV fp8, frontier ON |
| `v18_LB1.05` | 1.05 | 1.73 | 16 | 1999 | 46.3% | window 32768, KV auto, frontier OFF, anchor fix |
| `imgfix_unsubmitted` | — | 1.03 | 12 | 1604 | 42.0% | image fixes; prefix cache collapsed 63%→35% |
| `hud-run-output_LB1.05` | 1.05 | 0.96 | 10 | — | 54.6% | `evaluation.json` only |
| `hud-run-v2_LB0.83` | 0.83 | 2.46 | 16 | — | 57.2% | ACTION7 regression; `evaluation.json` only |
| `klog_LB1.05` | 1.05 | 1.98 | 18 | — | 52.0% | `evaluation.json` only |
| `corvid_rebrand_control` | — | 4.03 | 26 | 2270 | 40.7% | **first Qwen3.8 offline run.** Corvid rebrand control, no behaviour change. 16/25 non-zero, cap efficiency 81.8%. 32 analyzer read-timeouts burned ~14.5% of total game time; `tr87` spent its full 7920 s and 136 k tokens for 0 actions |
| `corvid_bundle_v1` | — | 1.84 | 13 | 1107 | — | **REGRESSION — do not ship.** L1 timeout cut + L2 thinking cap + L3/L4 prompt. `LOCAL_ANALYZER_MAX_OUTPUT=2500` halved play; see "The thinking cap backfires" below |
| `l5l6_run` | — | 2.80 | 18 | 2095 | 45.4% | **REGRESSION — confounded.** L1 timeout cut + L3/L4 prompt + L5 durable memory + L6 supervisor, L2 reverted to server default. 264 analyzer timeouts burned 40% of all game time; see "The timeout cut backfires too" below. Says nothing about L5/L6 |
| `motionchannel_v19` | — | 4.58 | 26 | 2318 | **37.8%** | **The arm worked and the hypothesis failed.** Verified live this time: 152 motion strings reached the model, and on sk48 the channel reproduced the ground-truth replay exactly (`gx4 (32,13) [+6,+0]`). Outcomes still went the wrong way — dead 33.7% → 37.8%, level-ups/100 1.22 → 1.12, novel/100 66.3 → 62.2, non-zero 18 → 16, tier-A lost `r11l`. Offline mean rose 4.34 → 4.58, which is the anti-correlated number doing its usual thing. **The model consulted the field in 623 of 2318 actions and got a motion report in 152 (6.6%)** — it is pull, not push, so most actions never saw it. Reading motion is not the same as knowing what to do with it; this closes "the harness hides motion" as the explanation for the stuck games |
| `motionchannel_inert_v18` | — | 4.54 | 26 | 1917 | 34.4% | **NOT A RESULT — the arm was inert.** `motion-channel` computed `moved` in the solver, and `_compact_action_result` dropped it: that function builds a NEW dict from a fixed WHITELIST, not a passthrough. The model never saw one motion line, so this is a null repeat of `noveltygate_v1` (dead 34.4% vs 33.7%, 26 levels vs 27) that cost 2 h 12 m. Fixed by naming `moved` in the whitelist and pairing it per action across a batch; `_local_validate.py` now asserts the whole chain |
| `reasoning_low_v1` | — | 3.42 | 22 | 4114 | **48.8%** | **REGRESSION — do not ship.** `reasoning_effort=low`. The mechanism worked perfectly: tokens/action 1314 -> 647, actions 2216 -> 4114 (+88%). Levels fell 27 -> 22 and level-ups per 100 actions halved, 1.22 -> 0.53. Thinking is load-bearing; see "Both ways of buying actions have now failed" |
| `mtpspec_v1` | — | 5.14 | 26 | 2191 | 35.2% | **REGRESSION — do not ship.** `mtp-spec` on the novelty-gate baseline. MTP worked exactly as advertised (acceptance 3.0-3.4, decode 434.7 -> 550.1 tok/s) and bought **zero actions**: tokens/action rose 1314 -> 1674, the same +27%. Mean score is the only thing that improved; median, games>0, levels and the gate metric all fell. See "Throughput was never the constraint" below |
| `noveltygate_v1` | — | 4.34 | 27 | 2216 | **33.7%** | **First arm to pass the gate.** `novelty-gate` alone (thinking back to stock `true`, context window and max_output at control values), full 7920 s/game, 2 h 12 m. Dead-action rate **40.7% → 33.7%**, `dead_action_rate.py` PASS. Gate firing confirmed directly: every non-terminal batch truncation in ar25 landed at a dead-streak of exactly 9 = patience + 1. Score +0.31 is inside the null CI and is **not** evidence |
| `noveltygate_probe_v11` | — | 0.37 | 3 | 194 | 27.3% | **NOT AN ARM DRAW — quota-capped validation only.** Kernel v11, `novelty-gate` active, run capped to 1500 s so a Save & Run could finish inside the 1 h weekly quota. Per-game budget 7920 s → 529 s, so games got 7.8 actions each. The gate **fired 0 times and could not have**; see "A capped run cannot test an arm" below. Its one real measurement is prefix cache at 65–75% |
| `nvfp4_v4` | — | 6.73 | 35 | 3723 | 38.9% | **First NVFP4 draw of our own, and it is 87% queue.** `vision-8x` fully off (see below), 25 games, 2 h 12 m, 1.90 M tokens. `vllm_throughput.py`: running 3.1 / **waiting 21.5**, prefix cache **0.0%**, prefill:decode **14.3**. The cause is in the server log: 81.8 GiB of weights on a 94.43 GiB card leave the profile's 5 GiB KV cache = `GPU KV cache size: 105,202 tokens, Maximum concurrency for 32,768 tokens per request: 3.21x`, against `concurrency=28`. `max_num_seqs: 8` never bound anything. Starved, it still cleared 35 levels on 1.90 M tokens — **54 k tokens/level against FP8's 107 k** |
| `nvfp4_v5` | — | 1.91 | 20 | 4568 | **60.1%** | **REGRESSION — do not ship. The mechanism was delivered and the hypothesis failed.** Serving fixed exactly as designed: waiting 21.5 → **0.9**, prefill:decode 14.3 → **7.0**, prefix cache 0.0% → **18.8%**, tokens 1.90 M → 3.10 M, actions 3723 → 4568. Every outcome went the other way: dead **38.9% → 60.1% (+21.1 pp, twice the 10.6 pp within-config sd)**, novel states/100 61.1 → 39.9, level-ups/100 0.94 → 0.44, levels 35 → 20, non-zero 20/25 → 16/25. **CONFOUNDED — four variables moved at once** (context 32 K→16 K, lanes 28→6, prefix caching on, per-game 7920 s→2400 s), so attribution is inference, not measurement. The dead-up/novel-down signature is a memory failure, not a service failure, which points at the analyzer budget falling 31,744 → 15,360 (~3 assistant turns of history instead of ~6) |

**No artifacts exist for the 1.28 or 1.48 submissions.** The 1.48 came from the fork kernel, whose
last session was the scored rerun itself — `kaggle kernels output` returns 404 for it. Old kernel
versions are unrecoverable via the API (`kernels pull <k>/<version>` 403s even on public kernels;
`kernels output` silently ignores the version and returns the latest run). Its only offline
validation was a 6-game probe that scored 0.00 on every game.

## Can Flash-Next be fine-tuned on Kaggle's own card? Training probe, pre-registered 2026-10-07, before the run

**Why.** `STAGE1_PLAN.md` assumed a rented 8-GPU node, and none is available. `HARNESS_AND_MODEL.md` found that
the Intel W4A16 checkpoint we serve leaves everything but the routed experts in BF16 (~74 GB on the GPU). It also
found that transformers ≥ 5.19 ships `qwen4_exp`: it keeps the 95 GiB n-gram table off the GPU and supports
gradient checkpointing. And auto-round's `tritonv2_zp` kernel (the one that reads this checkpoint's
`auto_round:auto_gptq` packing) has a backward. If all of that holds on the card:
- Stage 1 runs on Kaggle.
- A LoRA on `self_attn` / `linear_attn` / `shared_expert` merges into BF16 tensors with no re-quantization.

**Already settled offline.** `kaggle_train_probe/render.py` reproduces SGLang's `prompt_tokens` exactly on 192/192
logged requests, which fixes the training rendering contract.

**The probe** (`kaggle_train_probe/`, `nancyadhiambo/arc3-train-probe`; wheels in `nancyadhiambo/arc3-train-wheels`):
1. The `solvedmem-truth-sched` arm is cut after the SGLang launch. SGLang answers three real requests (5.5K,
   16K and 25K tokens): its prompt length, then 128 greedy tokens with log-probs.
2. SGLang is stopped, and the training wheels are unpacked on PYTHONPATH.
3. transformers 5.19 loads the same checkpoint. The probe then runs:
   - the reference match;
   - no-grad forwards at 16K / 32K / 64K;
   - LoRA (r=16) train steps at 4K / 8K / 16K / 32K;
   - one multimodal step;
   - a merge check.
- Validator: `kaggle_train_probe/_local_validate.py`, 52/52, including the stub-server run of the reference
  capture.

**Decision rule.**

| read | pass |
|---|---|
| load | the checkpoint loads on one card with the experts INT4, the n-gram table on CPU, and no decoder layer offloaded |
| reference | the HF prompt length equals SGLang's, on all three; HF argmax equals SGLang's greedy token on ≥ 90% of positions |
| train | a step completes at **≥ 16K tokens** within the card, with every LoRA tensor getting a gradient |
| merge | the merged BF16 output matches the adapter forward (max abs diff ≤ 1e-2) |

- **All pass:** Stage 1 moves to Kaggle. `STAGE1_PLAN.md` §4 is rewritten from the measured s/step, and no node
  is rented.
- **Load or train fails:** a rented node stays the only route, and the failure says which part (loader, kernel or
  memory) a node would have to solve.
- **Reference fails:** the HF forward is not the served model, so nothing trained through it can be trusted.
  Stage 1 stops until that is fixed.

**Pushed 2026-10-07 ~10:00 UTC.** `nancyadhiambo/arc3-train-probe` v1, Save & Run only. Its private dataset
`nancyadhiambo/arc3-train-wheels` holds 8 wheels. Read `probe/probe_result.json` and `probe/train_probe.log` from
the output.

**v1 result (2026-10-07, 25 min of GPU, `data/run_traces/train_probe_v1`): NO READ.** v1 was a harness failure, not
a verdict on the model.
- **What worked.** SGLang captured all 3 references in 17 s, and stopping it freed the card (0 MiB). transformers 5.19
  loaded the checkpoint in 685 s with `auto_round:tritonv2_zp` on the first try. The experts stayed INT4: 73,728
  `QuantLinear`, 58.45 GiB of buffers. The n-gram table (95.4 GiB) stayed in host RAM. **HF prompt length = SGLang =
  render on all three** (5480 / 16177 / 25419), which is the first half of the reference read.
- **What failed.** `device_map="auto"` with `max_memory={0: 88GiB}` warned "62757274280 bytes of buffer for offloaded
  layers ... does not fit" and dispatched nothing. Every parameter stayed on CPU (GPU 0.55 GB, `hf_device_map` empty),
  so every forward died at `embed_tokens` on a cuda/cpu mismatch. argmax agreement, forward timing, the train step
  and the multimodal step were never measured. The merge read (diff 0.0) is vacuous, because no step ran and LoRA B is
  still zero.
- **v2 (validated 53/53; pushed 2026-10-07 as kernel version 2, Save & Run only).** It loads with `device_map=None` to host RAM, pops the n-gram weight,
  calls `model.to("cuda")`, then puts the table back. This was checked against the wheels:
  - qwen4_exp's n-gram embedding looks up on its weight's device and returns on the ids' device (`modeling_qwen4_exp.py:1169-1172`);
  - `PreTrainedModel.to` only refuses dtype casts for this quantization type;
  - the tritonv2_zp `QuantLinear` keeps everything in buffers, `post_init` is a no-op, and `g_idx` is created lazily
    on `qweight`'s device;
  - SDPA is supported.
  - Expected on the card: ~10 GiB of BF16 params plus 58.5 GiB of INT4 buffers, so ~68.5 of 95 GiB, leaving ~26 GiB
    for activations. The decision rule above is unchanged.

**v2 result (2026-10-07, 14 min of GPU, `data/run_traces/train_probe_v2`): NO READ, died in load after 2.1 min
(rc=255).** auto-round chooses its kernels from the `device_map` it is given. `infer_target_device(None)` returns
`"cpu"` (`auto_round/inference/convert_model.py:616`), and `tritonv2_zp` is declared for `["cuda", "xpu"]` only
(`backend.py:459`). So auto-round fell back to a CPU kernel, logged "requires `auto-round-lib`", and called `exit(-1)`.
That is a `SystemExit`, which slipped past the probe's `except Exception`, so not even the failed attempt was recorded.
In v1, `"auto"` mapped to `"cuda"`, which is why v1 got the right kernel and the wrong placement.
- **v3 (validated 56/56; pushed 2026-10-07 as kernel version 3, Save & Run only).** It patches `auto_round.inference.convert_model.infer_target_device` to return `"cuda"`
  before `from_pretrained`. This takes effect because transformers' quantizer imports it at call time. Loading stays
  `device_map=None` to host RAM, with manual placement, and every backend attempt now catches `SystemExit` too. The
  validator checks all three facts against the unpacked wheels. The probe's 3 h timeout still caps the run.

**v3 result (2026-10-07, 45 min of GPU, `data/run_traces/train_probe_v3`): TRAIN FAILS on memory, and speed rules
Kaggle out regardless.**

| read | measured | verdict |
|---|---|---|
| load | `tritonv2_zp`, 491 s plus 545 s to place. On the card: 5.40B BF16 params and 58.45 GiB of INT4 buffers, **68.5 GiB**. The n-gram table (51.2B params, 95.4 GiB) is on CPU. No layer offloaded. | **pass** |
| reference | Prompt length HF = SGLang on 3/3. Greedy agreement 97.9% / 88.3% / 89.1% (5.5K / 16K / 25K), **pooled 318/349 = 91.1%**. Log-prob MAE 0.04-0.10 nats. | **pass, narrowly** (two of three requests are under 90% on their own) |
| train | 4K step 106 s (peak 76.7 GiB), 8K step 154 s (peak 83.1 GiB). **16K: OOM.** All 744 LoRA tensors got a gradient by step 2; step 1 had 372, the B matrices only, because B starts at zero. So the backward through the INT4 experts works. | **FAIL (memory)** |
| merge | Base is a plain BF16 tensor. max abs diff **0.015625** against a 1e-2 bar. | **fails as written, but is not a merge error:** 0.015625 = 2^-6 is exactly one BF16 step for values in [2, 4). The bar was too tight for a BF16 comparison. |

- **The reference read is noise-limited, not a mismatch.**
  - SGLang does not reproduce its own greedy output. The three captures of each request (v1/v2/v3, same server and
    prompt) diverge after **9-25 tokens**.
  - The misses track SGLang's own uncertainty. On wa30, SGLang's chosen token had p < 0.5 at 0% of positions, and HF
    agreed on 97.9%. On sc25 and ka59 that rate was 21% and 15%, and HF agreed on 88-89%.
  - The served stack also runs an FP8 KV cache. The HF forward is the served model within serving noise.
- **Memory.** Training costs ~1.6 GiB per 1K tokens on top of a 69.3 GiB base, so 16K extrapolates to ~96 GiB on a
  95 GiB card.
  - No-grad forward: 16K (73.5 GiB) and 32K (78.7 GiB) fit; 64K is OOM.
  - Offloading the checkpointed activations to host RAM (~76 GB free) might buy 16K, but it would not change the
    speed verdict below.
- **Speed is the binding fact.**
  - Training runs at **~53 tok/s** (8K step: 154 s); no-grad forward at ~260 tok/s. That is two orders below SGLang
    prefill on the same card.
  - Likely causes, unprofiled: auto-round's per-expert loop (73,728 `QuantLinear`), the GPTQ triton matmul at large
    M, and `causal_conv1d` falling back to its PyTorch reference (logged).
  - The plan's 3 cycles x 2,000 states at 8K is ~185 s per state (step plus teacher forward), ~**310 GPU-h**.
    Kaggle's 6 GPU-h/week buys ~115 states.
- **Decision (pre-registered branch "load or train fails").**
  - **Stage 1 cannot run on Kaggle.** A rented node stays the only route, and the part it must solve is memory (and
    throughput).
  - What the probe does settle for a node: the INT4 base trains as-is. There is no BF16 download, no FSDP and no
    re-quantization (the LoRA targets are BF16).
  - It also sizes the GPU: 80 GB H100s are out, because the base alone is 69.3 GiB and an 8K step needs 83 GiB.
    141 GB H200s leave ~60 GiB of headroom, ~35K tokens.

## Serving was never the constraint — the NVFP4 pair closes it directly

`nvfp4_v4` and `nvfp4_v5` are the cleanest test this project has run of "the GPU is holding the
score down", because v4 was starved to an extreme nobody designed and v5 removed the starvation
completely.

| | FP8 `baseline3x_v23` | `nvfp4_v4` | `nvfp4_v5` |
|---|---|---|---|
| running / waiting reqs | 24.7 / 0.0 | 3.1 / **21.5** | 3.8 / **0.9** |
| prefix cache hit | 38.9% | 0.0% | 18.8% |
| prefill:decode | 5.8 | 14.3 | 7.0 |
| generation tok/s | 419.5 | 246.6 | 260.1 |
| analyzer context | 32 K | 32 K | 16 K |
| levels | 30 (pass mean) | 35 | 20 |

v5 gave the model **63% more tokens and 23% more actions** than v4 and cleared **43% fewer
levels**. That is the same shape as `reasoning_low_v1` (+88% actions, level-ups/100 1.22 → 0.53)
and `mtpspec_v1` (+27% decode, zero actions), and it is now the third independent confirmation
that **action quantity is not the binding resource**. Treat "buy more actions / serve them
faster" as closed. It has cost this project seven arms.

What the pair *also* says, and this is the part worth carrying: v4 held 32 K of context and was
served 12% of the time and beat v5, which was served ~100% of the time on 16 K. Whatever the
agent does with a long context is worth more than four times the service rate. That is a
hypothesis about **memory**, not throughput, and it is the one the next arm should test.

**NVFP4 is closed as a serving stack for this harness**, on arithmetic rather than on a draw:
81.8 GiB of resident weights on a 94.43 GiB card leave 105,202 tokens of KV cache, so the model
can have 32 K context *or* serviceable concurrency, never both. FP8 27B beats it on every serving
axis measured above while keeping 32 K.

## `nvfp4_v6` — `context-truth` + prefix caching. Mechanism failed; hypothesis falsified.

2026-09-13, 2.34 GPU-h. Pre-registered in this file before the push, with the kill criterion
"if `context_budget.py` does not show surviving turns rising, the mechanism did not fire and the
score is not evidence". **It did not fire.**

| | v4 | v6 | predicted |
|---|---|---|---|
| surviving assistant turns | 8 | **7** | ~11 |
| true avg prompt (server) | 20,051 | **18,914** | 28,160 |
| estimate/actual bias | 1.583 | **1.489** | ~1.0 |
| prefix cache hit | 0.0% | **10.3%** | ~37% |
| prefill:decode | 14.3 | 12.8 | — |
| running / waiting reqs | 3.1 / 21.5 | 3.1 / 21.5 | — |
| levels | 35 | 30 | ~45 |
| dead-action rate | 38.9% | 45.4% | — |
| idle-turn rate | 45.5% | 48.1% | — |

**Why E1 failed, and it is a falsified causal claim rather than a bug.** The patch assumed the
1.58x estimator bias was dominated by base64 image data URLs charged at chars/3. Correcting them
moved the bias only **1.583 -> 1.489, about 6% of the overcount**. The bias is therefore
dominated by the chars/3 rate applied to *text* plus JSON escaping of the ASCII board, not by
images. Meanwhile the paired reply-reserve change (512 -> 4096) cut the budget 31,744 -> 28,160,
an 11% loss that the 6% image saving could not cover — so net context went DOWN and history fell
8 turns -> 7. The unit test was real (46% reduction on a *one-image* payload) but measured the
patch, not the population: it says nothing about how much of a real request is image.

**E2 fired and bought almost nothing.** Prefix caching engaged (0.0% -> 10.3%) but lands far
below FP8's 38.9%, because the cache competes for the same 105,202-token KV budget that already
leaves 22 requests queued. Generation throughput was flat (246.6 -> 248.2 tok/s) and running /
waiting did not move at all. On this stack prefix caching is not a lever; there is no room to
cache into.

**On the outcome numbers: do not over-read them.** 35 -> 30 levels is ~1.7 sd on the difference
given the 2.08-level within-config sd from `baseline3x_v23`. v6 is *not better*; claiming it is
*worse* is not supported at n=1 per cell.

**What survives.** The direction of the context finding is untouched — v4 (8 turns) still beats
both v5 (3 turns, 20 levels) and v6 (7 turns, 30 levels), and **no run has ever tested more than
8 turns.** The correct implementation is the one the first draft skipped for being fiddly:
calibrate the estimator against the server's `usage.prompt_tokens`, which `_chat_completion`
already captures (`tool_agent.py:1333`) and `_accumulate_usage_tokens` already parses
(`:994-1020`) for metering only. A running ratio adapts to whatever the true rate is instead of
assuming a cause. At the measured 1.489 that converts the 28,160 budget into ~28,160 real
tokens against today's 18,914 — **+49% history**, with 4,608 tokens of generation headroom.

## Triage — abandon hopeless games, feed the rest. Refuted free, before any GPU. 2026-09-23

**The proposal** (from `bench110_v2`: *59 losing games absorbed 85% of the run for 0.83 levels
each*): kill games that cannot score and give their budget to games that can. It was ranked first on
the harness track as "the +2.49 lever" -- but +2.49 is the best-of-3 minus best-single gap on the
eleven flippy games, i.e. an upper bound bought by *luck across passes*, not something a kill rule
captures. This calibration measured what a kill rule actually captures.

**Where freed time goes in the rerun -- a design fact any version of this must respect.** The pool is
a semaphore that refills immediately (`solver.py:898`) and the per-game cap is fixed at
`total / waves` (`run.py:624`). Killing a game in the 110-game rerun just starts the next queued game
sooner; the run then ends early and the time is lost. Triage only pays if it is paired with **tail
extension** -- games still running once the queue drains play on to the soft end -- so its value is
the level rate of a live game past its cap.

**Half 1 -- "hopeless" cannot be called early.** First levels arrive late: p90 at minute 67-90 in
every run. Rule "zero levels by minute T":

| run | T | killed | would have scored | levels lost | time freed |
|---|---|---|---|---|---|
| `baseline3x_v23` | 30 | 44 | **21** | 28/92 | 45.0% |
| `baseline3x_v23` | 60 | 33 | 10 | 12/92 | 23.6% |
| `baseline3x_v23` | 90 | 26 | 3 | 3/92 | 10.5% |
| `bench110_v2` | 60 | 43 | 9 | 22/314 | 32.6% |

**Half 2 -- and the premise is false on our stack: zero-level games are not the unproductive ones.**
Level completions per live game-hour after minute 60, split by whether the game had scored by then:

| run | already scored | still at zero |
|---|---|---|
| `baseline3x_v23` | 0.31 | 0.31 |
| `levelmemory_v24` | 0.21 | 0.31 |
| `nvfp4_v4` | 0.30 | 0.32 |
| `nvfp4_v6` | 0.21 | 0.19 |
| `compaction_v23` | 0.40 | 0.26 |
| `bench110_v2` (unseen 110) | **0.95** | 0.41 |

On the public 25, late time is worth the same wherever it goes, so moving it buys nothing and the
false kills are pure loss. Only `bench110_v2` separates the groups, on 22 levels (SE ~+/-0.2), and
even there the best rule (T=60, +48.8 g-h extrapolated past the cap at the full 0.95) nets about
+24 levels on 314, **~+7%** -- an optimistic ceiling, and under this project's ~15% minimum-effect
bar. **Not funded.** Depth weighting (a level at depth k+1 is worth k+1 first levels) raises the
ceiling somewhat but cannot rescue a lever that is zero on the public 25.

**Reproduce:** `python tools/triage_calibration.py RUN [RUN ...]` -- no GPU, archived events only.

## The model is told "the board changed" when only the HUD ticked — 15% of the time. 2026-09-21

**Where this came from.** A competitor's public reproduction matrix (`sonpham-org/arc-3`) reports
*"No-impact detection delivered the largest win: +55%, 21 vs 15 levels at equal action budget"*, by
suppressing actions whose only board change is the deterministic HUD/moves band. Our
`solver.py:703` is `board_changed = previous_grid != _grid_from_state(new_state)` — a **full-grid**
comparison, HUD included. This file already knows that band is poisonous: `novelty-gate` masks it
with `_NOVELTY_BORDER = 3` because *"HUD timers and progress bars live in that band and tick on
every action, so hashing through them makes every board look novel and the signal vanishes."* That
mask was applied to the novelty hash only, never to the signal the model reads.

**Measured free, from archived boards** (`events.jsonl` carries a full 64x64 board per action).
Interior = the board with a 3-cell border masked, matching `_NOVELTY_BORDER`.

| run | game-runs | actions | flagged `board_changed` | HUD-only | **false-signal rate** |
|---|---|---|---|---|---|
| `nvfp4_stock` (NVFP4, 1 pass) | 25 | 3,269 | 3,071 | 427 | **13.9%** |
| `baseline3x_v23` (FP8, 3 passes) | 75 | 7,666 | 7,170 | 1,130 | **15.8%** |

Stable at ~15% across two different models and serving stacks and 100 game-runs. It also reconciles
the two dead-action instruments: `board_changed` says only 6.1% of actions did nothing, but adding
the HUD-only cases makes it **19.1%** — the model is told 94% of its actions changed the board when
in truth 81% changed anything meaningful.

**The causal story does NOT survive the bigger sample, and that is the honest read.** On
`nvfp4_stock` the rate looked concentrated in failure — 20.0% in zero-scoring games against 12.6%
in scoring ones. On `baseline3x_v23`, at 75 game-runs, it is **15.0% zero-scoring vs 15.9%
scoring**: no concentration at all. Per-game spread is wide and stable in character though —
`lf52` 49.5%, `su15` 43.5%, `cd82` 33.1%, `sp80` 24.7% (our 450-action, 0.72-point pathology game),
while seven games including four of our five best sit at exactly **0.0%**.

**So this is a real defect worth fixing and not a theory of our failures.** Expect a modest effect,
not the +55% the competitor reports: their harness, games and baseline differ, and our own data
gives no reason to think the games we lose are the ones being misinformed. The counter-argument to
any large prediction is that the model also *sees* the board as image and ASCII, so the flag is a
hint it can contradict.

**Note two competitors disagree on the fix.** `sonpham-org` masks the HUD band statistically;
`muhibullahansir` abandoned that as unsafe and uses exact visible-board equality to stop the rest of
an exploratory batch (`stop_reason="no_impact_action"`, `intent='solve'` opt-out, boundary actions
exempt). We currently have muhibullah's detector and neither remedy.

**Reproduce:** `python tools/no_impact_rate.py RUN [RUN ...]` — no GPU, reads archived events only.

## Why the top teams score 13–19 while we sit at ~3 — researched 2026-09-24

**The board (pulled 2026-09-24):** Lord Han Solo 19.40 · Tufa Labs 18.81 · NVARC3 16.07 · Yi-Chia Chen
15.98 · Daniel Franzen 13.12 · Matija Ludvig & Zhongwei Wang 11.64 · the last dance 11.09 · Tong Hui Kang
10.78 · then 8.68. Most of it moved between 09-14 and 09-23 (Lord Han Solo was 8.44 on 09-14).

**Who they are — model-training teams with GPU clusters.**
- **Tufa Labs:** forked a full RL post-training stack on 09-09 (verl, slime, miles, vLLM, SGLang,
  transformers, Transformer Engine, flash-attention, flashinfer; `gh api orgs/Tufalabs/repos`) and went
  4.71 → 18.81 by 09-13. Their newest research post (07-18) is winning Kaggle's Orbit Wars with self-play
  PPO on ~2,400 B200-hours: "spending time scaling training (and having the requisite compute) worked
  better than … designing a domain-specific, smaller-scale solution."
- **NVARC3:** NVIDIA's Kaggle Grandmasters, ARC Prize 2025 winners (synthetic data + test-time training on
  NeMo RL). Forum 742940, 09-24: self-generated synthetic data "never was considered as external data …
  we generated a large dataset last year and won arc agi2 competition with it." Forum 740812 on their
  jump: "top quality talent (kgmon) plus access to gpus at scale."
- **Daniel Franzen:** the ARChitects, 2024 winners, test-time training.
- **Tong Hui Kang:** fine-tuning specialist (Kaggle notebooks: "End-to-end finetuning", Tinker submissions).
- **Zhongwei Wang's team:** Duck fork now private; public repos are forks of NVARC's and the ARChitects'
  solutions, RLHF-from-scratch and MoE-in-CUDA.
- **Lord Han Solo, Yi-Chia Chen:** nothing public.

**Nothing will be public before 11-02.** Forum 742801 (09-23), Tufa: "we will not be sharing our
solution on September 30 … we worry it may not be possible to beat the best of 4000 copies." NVARC in
the same thread: "We will open source our code at the end of competition if we end up in gold."

**Ruled out as the explanation:**
- *A newer base model* — forum 742788: DeepSeek-V4-Flash on the RTX Pro 6000 was slower, its vision did
  not work, and it did not beat Flash-Next. Matches `MODEL_SURVEY.md`.
- *A harness trick we missed* — the best public harness-only report is 5.19 (#38, forum 742801); public
  Duck-family forks draw 2.6–3.8 ("like lottery", forum 737617). A change that took public offline
  7.6 → 13 regressed on hidden: "if your solver is at ~3.5 or less, you're mostly not solving any level 2
  or up of the hidden games" (740812).

**The explanation that fits all of it, including our own month:** triage, AVO, SFT ×3 and G0 each hit
the same wall — the base model cannot infer goals, and G0 showed it gains only +4 pp even when handed a
level's solution. The teams above 10 almost certainly train that capability in with RL (and synthetic
games) across many environments, at 10–100× our compute. A competitor who built a miles RL pipeline for
Flash-Next reports no gain yet (742835) — the method is not cheap to get right.

**Consequence for us (Kaggle-only compute, ~60 GPU-h/week):** not reproducible in five weeks — Flash-Next
NVFP4 cannot be trained on the card, and the trainable 27B starts well below it. Decision: hold the stock
NVFP4 production config and draw daily to 11-02; no RL on Kaggle quota; read Tufa's and NVARC's releases
when the competition closes.

## TTT gate G0 — result: KILL. The model barely uses hindsight, even a literal solution. 2026-09-24

`nancyadhiambo/arc3-g0-gap`, archived `data/run_traces/g0_gap_v1`. 811 episodes, **0 errors**; 754
ended in tool calls, 55 hit the 8,192-token cap. `python tools/g0_score.py
data/run_traces/g0_gap_v1/g0_episodes.jsonl`.

| condition | committed | live | new | on_path | progress |
|---|---|---|---|---|---|
| student rep 0 / rep 1 | 81.0 / 81.0% | 69.3 / 64.4% | 54.6 / 48.5% | 38.7 / 42.9% | 29.4 / 25.8% |
| c1 consequence | 82.2% | 77.3% | 62.6% | 33.1% | 38.7% |
| c2 level hindsight | 91.2% | 81.1% | 64.2% | 45.9% | 34.0% |
| c3 oracle | 81.0% | 76.1% | 58.3% | 47.2% | 33.7% |

| gap vs student, pp [90% CI] | progress (n=163) | on_path (n=66) |
|---|---|---|
| noise (student vs student) | −3.7 [−8.0, +0.6] | +9.1 [0.0, +16.7] |
| c1 | **+9.2 [+4.3, +14.1]** | −12.1 [−24.2, 0.0] |
| c2 | +3.8 [−1.3, +8.8] | **+10.6 [+1.5, +19.7]** |
| c3 (positive control) | +4.3 [−1.2, +9.8] | **+15.2 [+6.1, +24.2]** |
| pre-registered floor | 16.0 | 33.3 |

**Verdict, as pre-registered: KILL.** Not void — the oracle clears on_path with its CI above zero, so
the instrument sees gaps — but neither test-time context clears its floor.

**The finding that stands regardless of where the floor sits:** handed a literal solution of the level,
the model's move gets closer to the goal only **+4.3 pp** more often (CI includes zero). OPSD distils the
self-teacher's advantage into the student, and that advantage is the ceiling; a teacher that cannot turn
the answer into a better move has almost nothing to teach. c1 is informative in its own way: knowing
what every move does raises progress +9 pp but *lowers* on_path −12 pp — it steers toward moves that
change the board, not toward the goal. That is this month's recurring picture (triage, AVO, the
"drive competently toward a win condition they cannot see" analysis) measured a third way: the
bottleneck is goal inference, and hindsight about mechanics does not supply it.

**Decision: post-training closes**, per the pre-registration, with the whole ladder (Stage 1, Stage 2)
unbuilt. Nothing here argues for moving the floor: the one clearly positive effect (c1 progress) comes
with a larger negative one on the other read.

## TTT gate G0 — the student-teacher gap, pre-registered 2026-09-24, before the run

`nancyadhiambo/arc3-g0-gap` (`kaggle_g0/`), design in TTT_DESIGN.md §4. Inference only, base
`Qwen3.8-27B-FP8`, the control harness (`corvid-source` as served, Corvid notebook at `bcc0474`).

**States:** 163 real harness requests from the held-out corpus (11 games the SFT adapters never saw),
each rebuilt in the offline engine and checked byte-for-byte against the board the model saw — **857/857
faithful** (`tools/g0_build.py`). 66 lie on a known solution of their level, 97 do not. Solutions: the
shortest completing attempt in our archived runs (same engine version), ground-truth replays where they
downloaded (cn04, ft09; Kaggle throttled the rest).

**Episodes:** each state answered as the student twice (seeds differ; the noise floor, measured in the
same run) and as a self-teacher with one privileged context appended: **c1** consequence (what each
candidate move does from this board), **c2** level hindsight (how this run finished this level), **c3**
oracle (a known solution — the positive control). Tool calls run in the harness's own sandbox until the
model commits a move with `action(...)`, max 4 turns; the move is recorded, not executed. 811 episodes.

**Scored offline** (`tools/g0_score.py`): the committed move is executed in the engine. Primary reads:
**progress** (playfield strictly closer to the level's goal board, or level completed) over all states,
and **on_path** (lands on the solution) over on-path states. Floors: max(5 pp, 2× the widest end of the
student-vs-student 90% CI), per read. A self-test with an omniscient c3 shows +33.7 pp progress
[+28, +40] and +62 pp on_path against near-zero noise — the scorer can see a gap.

**Verdict:** VOID if c3 clears neither primary read (the instrument cannot see a gap); **PASS** if c1 or c2
clears a primary floor with its CI excluding 0 → build the Stage 1 OPSD trainer; **KILL** otherwise →
post-training closes entirely. Reported, not gated: committed share, live, new, level, tokens.

## SFT v3 held-out evaluation — 13.7 levels/pass against 15.3. Killed; static SFT closes. 2026-09-24

`nancyadhiambo/arc3-sft-eval-v3`, archived `data/run_traces/sfteval_v3`. Built from v2's base
(`bcc0474`): control harness, the 12 held-out games only, 3 passes; differs from v2's eval only in the
adapter. **Mechanism: 36/36** prompt snapshots read `model: corvid-sft`; vLLM loaded
`arc3-sft-train-v3/sft_adapter`.

| 12 held-out games | levels per pass | mean | beyond first |
|---|---|---|---|
| `baseline3x_v23` (control) | 16 / 17 / 13 | **15.3** (sd 2.08) | 21 |
| `sfteval_v1` | 9 / 12 / 9 | 10.0 | 9 |
| **`sfteval_v3`** | 15 / 13 / 13 | **13.7** (sd 1.15) | 14 |

**The pre-registered kill fires** (per-pass mean <= 15.3). The selection fix did what it was built to
do -- v1's -35% becomes -10%, about -1.2 SE, indistinguishable from the base model -- but parity was
never the bar; a gain was. Per the pre-registration, **post-training on self-generated trajectories
stops here.** Three adapters, three corpora, held-out loss -15% every time, and none beat the base
model on play. What remains of post-training is test-time training (PLAN step 5), not static SFT.

`python tools/heldout_levels.py --split kaggle_sft_data/public25_split.json --games heldout RUN...`

## `avo_tier2_v2` — the clock is fixed; the model still does not act. AVO closed. 2026-09-24

`nancyadhiambo/arc-agi-3-avo-solver` v2, archived `data/run_traces/avo_tier2_v2`. The whole-proposal
arm (verifier, Tier 2/3, playbook distillation, HUD notes, reply cap, timeout survival).
`python tools/avo_run_report.py data/run_traces/avo_tier2_v2/avo_results.json`

**Health: fails the pre-registered gate again**, differently. Every game now plays its full ~167 min
(the timeout fix held), but 109 segment timeouts, 248 capped replies, and 8 games ended on "no action
available from model or fallback". Formal verdict: **none**.

**The finding that outlives the verdict: the model almost never acts in this harness.**

| | `avo_tier2_v2` | Corvid control |
|---|---|---|
| model-chosen actions | **211** (25 games, full clock) | ~2,300 |
| actions per model turn | **0.14** (1,551 turns) | 2.12 |
| play segments with zero actions | 160 of 232 | -- |
| tokens per model-chosen action | **~18,000** | 1,308 |
| fallback share of all actions | 77% (1,132 of 1,461) | -- |
| levels | **5** | 30.7 |

The server was saturated (24 running, ~21 tok/s each); the turns went to reading the workspace and
rewriting world models, not to play. That is not a bug left to fix -- it is what this harness costs on
this model at this throughput, and it is 15x short of Corvid on the thing that scores.

**What did work, and is worth keeping:** where trust was earned, Tier 3 executed **80 plans with 4
divergences** (95% step-for-step fidelity; ft09 alone ran 74 and cleared a level); 68 distillations
preceded 68 compactions; 75 HUD-only notes fired. The machinery is sound; the model reaches trust >= 2 on
only 5 of 25 games. **Decision: AVO is closed as a submission candidate.** The HUD-only note (G1) is the
one piece cheap enough to port to the production harness, where the same 15% false signal exists.

## `avo_tier2_v1` — no verdict: one slow reply ended each game. Harness defect, fixed. 2026-09-23

`nancyadhiambo/arc-agi-3-avo-solver` v1, 25 games, archived `data/run_traces/avo_tier2_v1`
(`avo_results.json`, `vllm-openai-server.log`; `workspaces.zip` not yet retrieved).

**Mechanism, read first, as pre-registered: not fired enough to read.** Tier 2 checked 15 live actions
on **4** games (bar: 5) -- 10 matched, 5 halted. Tier 3 executed 3 plans, 1 diverged. Max trust per
game: 1 on 19, 2 on 3, **3 on 3** -- reached within 20-70 min of play, which `avo_v1` never managed. Per
the pre-registration: **no verdict** on the world-model harness.

**Why: 24 of 25 games ended on `TimeoutError: no time left to reach the model`**, after 20-70 min of a
~125 min budget. 604 actions in the whole run (440 of them the zero-token fallback), 2 levels.

* **Not serving.** 660 tok/s at 25 running, ~26 tok/s per request, 0 aborts, max KV 45%. The server
  then idled: running fell 25 -> 7 within an hour and to 1-3 for the last two.
* **Reply length.** No `max_tokens` was ever sent. Harmless while thinking was off (v16: 262
  tokens/action); `11a0fe9` turned thinking on and replies reached **19,493 tokens** (median 1,965,
  p90 8,626). At 26 tok/s a few such turns outlast the 1,200 s segment window: **74 of 145** model
  segments timed out, median 1,200 s.
* **And a timeout ended the game.** `loop.py` broke out of the game whenever a segment errored without
  acting, so each game lived exactly until its first slow reply.

**Fixed** (tested against a real offline game and the stub server, both paths): `max_tokens` = 8,192
(`AVO_MAX_REPLY_TOKENS`; the archive's earlier pricing put 8,000 at ~17% of turns, all tail), and a
truncated reply is answered with a nudge to act rather than ending the segment; a segment timeout is
counted and the game continues. The report cell prints `segment timeouts`, `reply truncations` and
`games ended by error` -- read those before anything else on the rerun.

**Rerun is the same pre-registration below, unchanged.** Tokens/action here (3,415) is not comparable:
most segments ended mid-generation.

## AVO `trigger` + Tier 2 — pre-registered 2026-09-23, before the run

**What it tests.** The executable-world-model harness as one arm: the verifier scores every save for
free (retrodiction), Tier 2 holds each live action to the model and halts on the first miss (the
"sortie"), Tier 3 searches the model and executes plans, repair is harness-triggered, and context is
compacted by reseeding from disk. Every AVO run so far was invalid -- `avo_v1` had three planner defects,
`vista_capped_v16` ran on a quarter clock with thinking off and tripled prefills, and both ran the
`no_world_model` rung, which disables all of the above. All of that is fixed (`11a0fe9`, and Tier 2 is new).

**Tier 2, as built.** At trust >= 2 (accuracy >= 75% over >= 50% coverage, >= 12 transitions), every
`play.py` action is predicted by `world_model.py` from the board it was taken on and compared HUD-masked
-- the same comparison the verifier and Tier 3 use. The first miss returns the cell diff in that
action's own output and refuses further actions, unscored, until `world_model.py` is re-saved (grace: 2
refusals). The halt re-scores the model with the pure `verify()`, so one that falls below trust 2 stops
being held to; it never calls `check_now()`, whose lineage gate would report a rejected edit the agent
never made. `sortie=False` reproduces Tier 1 exactly. Tested end to end on `ls20` through the real
`play.py` RPC: halt, refusal, lift by edit, lift by grace, and flag-off.

**Control:** `baseline3x_v23` -- Corvid, same `Qwen3.8-27B-FP8` and serving, **30.7 levels/pass**
(33/30/29, sd 2.08). Different harness, same model: the difference is the harness.

**Mechanism checks, read before the outcome** (report cell prints them):
* `tier-2 checks` > 0 on at least 5 games. `avo_v1` reached accuracy 1.00 / coverage 1.00 on 9 of 25
  games, so trust 2 is reachable. If it is not reached, the run says nothing about Tier 2.
* `actions by tier` shows Tier 2 and Tier 3 actions, and `plan_divergences / plans_executed` < 50%.
* tokens/action and model turns/action against v16's 262 / 1.57 and Corvid's 1,308 / 0.47.

**Prediction, and it is wide.** AVO has never completed more than 4 levels in any run, so there is no
prior to centre on. Predicted 15-30 levels. Tier 2 predicts a lower dead-action rate than the control
where it fires; Tier 3 predicts lower tokens/action.

**Gate** (levels, never score): **pass** >= 26 levels (within 15% of the control) with the mechanism
fired -> replicate once before any claim. **Kill** < 20 levels with the mechanism fired -> the world-model
harness does not transfer to Qwen3.8 at this budget, and AVO is closed as a submission candidate.
Mechanism not fired -> no verdict; diagnose from `shadow_last.blocked_by` and `wm_trust` per segment.

**Next in the queue, never in the same run:** SFT v3's 12-game held-out evaluation.

**Amended 2026-09-23, before the rerun (`avo_tier2_v2`).** The arm is now the harness proposal as a
whole, so two gaps are closed in it, each a flag defaulting on: **G1** `hud_note` -- the diff the agent
reads is annotated (never masked) when every change is in the HUD band; **G2** `distill` -- before a
compaction the agent gets one uncharged turn to write the playbook (`GUIDE.md` working model,
`WORKING.md` plans and ruled-out hypotheses), and every reseed now carries `WORKING.md` as well as
`GUIDE.md`. Plus the `avo_tier2_v1` fixes (8,192-token reply cap; a timeout no longer ends a game).
Deliberately not built: extra agents (token-bound), dropping images, a 150K window. Gate unchanged.
Mechanism checks now read first, in this order: `games ended by error` = 0 and `segment timeouts` small
(else the run is still clock-broken and says nothing); `tier-2 checks` on >= 5 games; `distillations`
> 0 with `compactions` close behind it; `hud-only notes` reported. Guarded by
`tools/test_avo_regressions.py` (66 checks).

## SFT v3 gate — the instrument failed its own calibration; the gate is void. 2026-09-23

`nancyadhiambo/arc3-sft-proxy-v3`, archived `data/run_traces/sftproxy_v3`. Base, v1 and v3 from one vLLM
instance, the same 150 held-out prompts as the v1/v2 gate, greedy decoding, 0 errors.

| greedy, 150 paired prompts | act share | delta vs base | 90% CI | flips to acting / to inspecting |
|---|---|---|---|---|
| base `Qwen3.8-27B-FP8` | 47.3% | — | — | — |
| `sft-v1` (known bad, the control) | 49.3% | **+2.0 pp** | [-4.0, +8.0] | 18 / 15 |
| `sft-v3` | 45.3% | **-2.0 pp** | [-8.0, +4.0] | 14 / 17 |

The notebook printed `FAIL`, because its code also requires the interval's upper bound <= +3 pp and v3's
reaches +4. The prose rule above (delta < +3 with an interval containing zero) would pass it. **Neither
reading stands**, because the control did not reproduce: v1 read +8.0 pp [+2, +14] last time and +2.0 pp
now. Per the v2 pre-registration -- *"if v1 shows no clear positive shift there, the gate is discarded and
the 12-game evaluation decides alone"* -- the gate is discarded.

**Why it moved, and it is the base, not the adapter.** Same 150 prompts in both runs
(`python tools/gate_repeatability.py OLD NEW`):

| model | act share, v1/v2 run -> v3 run | prompts whose answer changed |
|---|---|---|
| base | 42.0% -> **47.3% (+5.3 pp)** | 22 of 150 (14.7%) |
| `sft-v1` | 50.0% -> 49.3% (-0.7 pp) | 31 of 150 (20.7%) |

**Greedy decoding is not deterministic here**: 15-21% of prompts change their answer between runs,
most likely batch-dependent numerics in vLLM over multi-thousand-token generations. A delta is the
difference of two such draws, so its run-to-run noise is ~5 pp -- larger than the 3 pp bar the gate
exists to enforce. The "+8.0 pp calibration" that made this instrument look trustworthy was partly a low
base draw. The earlier claim that greedy decoding "made the measurement sharp enough to use" is withdrawn:
it removed sampling noise and left run-to-run noise of about the same size.

**What this does and does not say about v3.** It is the only adapter of the three with a negative point
estimate, i.e. no sign of the drift toward acting that sank v1 -- but an instrument that cannot separate v1
from base on a second run cannot certify that either. Held-out loss fell 15.2%, same as v1 and v2, and
predicts nothing.

**Decision.** No further gate runs; the proxy is retired as a gate (a paired design repeated n>=3 with
the base re-measured each time would be needed, at ~2 h, to resolve 3 pp). By the pre-registered fallback
the **12-game held-out evaluation decides v3 alone** -- queued *after* the AVO Tier 2 run so the two never
share a measurement. Not published, not submitted.

## SFT v3 — the selection fix, measured on CPU before any GPU. 2026-09-20

v2's post-mortem named what a v3 must change: *"the **selection**, not the mix — e.g. keep whole level
segments including the failed probes that preceded a completion."* This is that change.

**The defect.** `segment_for()` returned a segment only when the call's level was *eventually
completed*, and `build()` dropped everything else. So v1 and v2 trained exclusively on levels the
model beat — which are short and action-dense by construction, on any game. The trailing level a run
gave up inside, where the probing and the dead ends live, was never in the corpus at all.

**The change.** `segment_for()` now returns `(level, length, completed)` for every call, and
`--failed-weight W` keeps calls from unfinished levels at loss weight `W` (default **0.0**, which
reproduces the v1/v2 corpora exactly — verified: 56.8% action share, matching the recorded 56.1%).
`sft_train_lib` multiplies the gradient by the sample's weight; a corpus with no `weight` key
defaults to 1.0, so the old corpora train byte-identically.

**Measured on `baseline3x_v23`, train half, no GPU, no rebalancing:**

| | samples | targets | action-calling share |
|---|---|---|---|
| completed segments (all v1/v2 saw) | 797 | 983 | **56.8%** |
| unfinished segments (v1/v2 discarded) | 1,165 | 1,463 | **38.6%** |
| **v3 combined** | **1,962** | **2,446** | **45.9%** |
| base model `Qwen3.8-27B-FP8` | — | — | 43.6% |

**The selection was the bias.** Fixing it lands the corpus at **+2.3 pp** from base, against v1's
+13.2 pp — an 83% reduction, with no `--action-share` demotion at all. This matters because v2
showed demotion is cosmetic: it matched the target *mix* while the reasoning inside each kept turn
stayed selected-for-winning. The unfinished turns bring their own inspection-heavy reasoning.

Two side effects worth noting: the corpus grows 2.5x (797 → 1,962 samples), and **13 of 13 training
games contribute instead of 11** — two games never completed a level, so v1 and v2 could not see
them at all.

**Pre-registration.**

* **Gate, and it runs before anything else** (the archive's own rule; ~45 min, not 6.6 h): the
  behavioural proxy at greedy decoding, base vs v3, 150 paired held-out prompts. v1 measured
  **+8.0 pp** act share [+2.0, +14.0] and lost 40% of its levels; v2 measured +4.67 pp and was
  killed without evaluation.
* **Kill:** act-share delta vs base **>= +3 pp**. Then v3 stops, unevaluated, like v2.
* **Pass:** delta below +3 pp with an interval containing zero → fund the 12-game held-out
  evaluation against `baseline3x_v23`'s 15.3 levels/pass on that split.
* **Predicted:** ~+2 pp, from the corpus arithmetic above. This is a prediction about the *gate*,
  not about play — held-out imitation loss fell 14.8% for both v1 and v2 and predicted nothing.
* **Reported, not gated:** held-out loss (kept unweighted so it stays comparable across versions).

**Since run** -- trained (6.84 h, held-out loss -15.2%), gate void. See the 2026-09-23 entry above.

## Result, 2026-09-19 — stock Duck on NVFP4 cleared 38 levels, the most of any archived run

`nancyadhiambo/corvid-nvfp4-arc3-solver` v1, 25 games × 1 pass, 2h 12m 1s. Downloaded to
`D:\arc-agi-3-scratch\downloads\nvfp4_stock` (198 files, 198 MB).

**Mechanism first, and it is clean.** The watchdog logged `watchdog_started` →
`watchdog_stopped` with **`restart_attempts: 0`** — the server never faltered. MTP engaged and held
a **mean acceptance length of 2.91–3.23 of 3**. Prefix cache **0.0%** for the whole run, as
designed. `GPU KV cache size: 105,202 tokens, Maximum concurrency for 32,768 tokens per request:
3.21x`, `Running: 3 / Waiting: 21-22` — the declared 8.7× lane over-subscription, unchanged from v4.
`corvid_setup_env.json` confirms stock: 32K context, `MAX_OUTPUT 0`, `UPSCALE 4`, temp 0.6.

| | `nvfp4_v4` (novelty-gate, cache on) | **stock (zero arms, cache off)** |
|---|---|---|
| **levels** | 35 | **38** |
| level-ups / 100 actions | 0.94 | **1.16** |
| dead-action rate (`gate_from_events.py`) | 38.9% | **34.6%** |
| novel states / 100 actions | 61.1 | 65.4 |
| games scoring > 0 | 20/25 | **21/25** |
| tier A stable | 7/7 | 7/7 |
| actions | 3,723 | 3,269 |
| generated tokens | 1.90M | **1.82M** |
| **tokens / level** | 54.4k | **48.0k** |
| cap efficiency | 82.3% | 80.0% |
| offline mean / median | 6.73 / 2.78 | 7.13 / 2.77 |

**38 levels is the highest single-run total in this archive** — above `nvfp4_v4`'s 35 and above
`baseline3x_v23`'s best pass of 33. It is also the first run to score on 21 of 25 games.

**Do not over-read it.** n=1 against n=1. Given the 2.08-level within-config sd, 35 → 38 is ~1.4 sd
on a single draw: suggestive, unreplicated, and *not* a demonstration that zero-arm beats
novelty-gate. The offline mean (7.13) is the metric this file forbids gating on. What carries more
weight than either is **level-ups per 100 actions, +23%** — the gate that catches an arm which buys
actions and spends them worse — and tokens/level falling 12%.

**`score_run.py` printed DO NOT SHIP on tokens/action (511 → 558), and that gate does not apply
here.** It was calibrated when actions were the currency. This run spent *fewer* total tokens
(1.90M → 1.82M) and cleared *more* levels, so tokens/action rose only because the denominator fell
while the numerator that matters rose. Under a scoring law where depth pays quadratically, tokens
per level is the efficiency measure, and it improved. Worth fixing the gate rather than
re-arguing it each time.

**The two dead-action instruments disagree again, and by a lot.** `score_run.py` read 8.4% (v4) and
6.1% (stock); `gate_from_events.py` read 38.9% and 34.6% on the same two runs. The *relative*
direction agrees in both. Only the events-based number is in family with the rest of the archive,
so that is the one quoted above. See "The two dead-action instruments disagree".

## Stock Duck on NVFP4 — every arm off, 2026-09-19

**The change.** `ACTIVE_ARMS` goes from `{"novelty-gate"}` to **empty**, and the `prefix-cache-on`
build patch is removed. The submission is then keithtyser's fork as described: Duck's prompts,
tool-use loop, game policy and scorer unchanged, with serving swapped to the pinned
Qwen3.8-Flash-Next-NVFP4 stack (3-token NEXTN MTP, async scheduling, chunked prefill, 32K context,
8K batched-token cap, 8 vLLM sequences, CUDA graph capture 32, prefix caching off, logs off,
FP8-PLE compatibility patch, owned-server watchdog).

**Why, and it is an LB argument rather than an offline one.** `lb_submissions.csv:23` is the best
attributed draw this project owns: *"2026-08-18, stock, keithtyser-fork, 2.18, BEST EVER … STOCK
config (no ARM, no `LOCAL_ANALYZER_*` overrides) … Same model as our q38 (1.18): **the 1.0 gap is
OUR config, not the model.**"* Same weights, same hardware, a full leaderboard point between his
configuration and ours.

**What removing `novelty-gate` costs, measured:** levels **27 → 26**, dead-action rate
**33.7% → 40.7%** (`noveltygate_v1` vs `corvid_rebrand_control`). Both sit inside this config's own
spread — levels sd 2.08, dead-action sd 10.60 pp, and on the only 3-pass measurement of that config
the dead rate ran 34.5 / 35.4 / 53.3% unaided. The arm is not disproven; it is simply not worth a
point of divergence from the configuration that draws best.

**Reversing `prefix-cache-on`, on the record.** That patch was reasoned, not accidental: a game's
prompt prefix is stable turn to turn, prefill dominates the token cost, and keithtyser's profile was
tuned on a smoke test where nothing repeats. It predicted the cache would approach FP8's ~37%.
`nvfp4_v6` tested it and it failed — cache **0.0% → 10.3%**, generation throughput flat
**246.6 → 248.2 tok/s**, running/waiting unmoved at 3.1 / 21.5. The cause is arithmetic: 81.8 GiB of
resident weights leave 105,202 tokens of KV, the cache competes for that same budget, and 22
requests already queue for it. *On this stack prefix caching is not a lever; there is no room to
cache into.*

**Deliberately unchanged, each for a measured reason.** Lane over-subscription stays (28 solver
lanes against ~3.2 servable): `nvfp4_v5` removed the queue and lost **43% of its levels**, because
it paid for concurrency with context (32K → 16K, 8 → 3 surviving turns, 35 → 20 levels). The KV
budget stays pinned at 5,368,709,120 — v4 logged `OOM … free: 42336256`, 42 MB spare on a 102 GB
card. `LOCAL_ANALYZER_MAX_OUTPUT` stays 0 and context stays 32K.

**No gate, no kill criterion — this is not an arm.** It is a return to a known configuration, and
the only honest read of it is the leaderboard. Note the noise floor before reading any single draw:
the same unchanged notebook scored **2.16 and then 1.57**, so at least ±0.6 of LB movement is not
attributable to code, and the honest expectation for this configuration is nearer **1.95** than
2.18. One submission is a coin flip.

**What the NVFP4 side has going for it:** `nvfp4_v4` cleared **35 levels on 1.90M tokens — 54k
tokens/level against FP8's 107k**, the most levels of any single archived run (n=1, against a 3-pass
control at 30.7, so suggestive and unreplicated).

**`data/lb_submissions.csv` IS STALE — do not quote it for the best draw.** It stops around
2026-09-04 at 2.99, and an earlier version of this section repeated that figure. The live API
(`kaggle competitions submissions -c arc-prize-2026-arc-agi-3`, pulled 2026-09-19) lists
**50 submissions, 47 scored, max 3.79**:

| date | notebook | public |
|---|---|---|
| 2026-09-14 | Duck Qwen3.8 Anim Base e8429c | **3.79** |
| 2026-09-12 | thui-animfast-b71-full25-r1 | 3.47 |
| 2026-09-13 | ARC-AGI-3 Duck Flash Next MTP | 3.23 |
| 2026-09-15 | Flash Next _ARC3 submission11.1 | 3.23 |
| 2026-09-16 | Duck Qwen3.8 (Tuned) | 3.14 |
| 2026-09-11 | ARC3 flashnext asis | 3.02 |
| 2026-09-17 / 09-19 | — / Duck Qwen3.8 (Tuned) | 2.72 / 2.65 |

**Mean of the last ten draws: 2.95.** All eight of the top scores are Flash-Next / NVFP4 /
anim-base lineage and all land 2026-09-10 → 09-16. The operating band for this family is therefore
about **2.6–3.8**, not the 1.95–2.18 the older stock-FP8 rows imply — so the 2.18-era arithmetic
used elsewhere in this file is superseded for expectation-setting, though the *reason* for going
stock (his config beat ours by ~1.0 on identical weights) is unaffected. Backfill the CSV from the
API before quoting it again.

## Phase 0 — a rigorous baseline on a fixed 13-game set, pre-registered 2026-09-16

**Why a new baseline.** `baseline3x_v23` is the control every arm has been judged against, but it is
25 games × 3 passes and its within-config spread is the thing that has blocked every verdict: levels
sd 2.08 per pass, dead-action sd 10.60 pp, per-game score sd 2.72. This run trades breadth for
repetition — fewer games, more passes — to shrink the per-game error bar rather than the run count.

**Shape: 13 games × 5 passes = 65 runs → 3 waves × 10,600 s per game.** The wave count is the point.
`baseline3x_v23` ran 25 × 3 = 75 runs = 3 waves at the *same* 10,600 s per game, so per-game figures
are directly comparable to the control. A 10-game set would have given each game 15,900 s (2 waves)
and broken that comparability, because per-game budget drives actions/game and actions/game drives
every downstream metric — the `noveltygate_probe_v11` lesson (7.8 actions/game against 90.8).

**The set**, and the rule that chose it. Seven tier-A stable games (`lp85 r11l re86 sb26 su15 tu93
vc33`) plus six tier-B (`ar25 cn04 ka59 lf52 tn36 wa30`). The tier-B six are the games whose scoring
*flips* between passes in the control — `cn04` and `tn36` scored in 1/3 passes, `ka59`/`lf52`/`wa30`
in 2/3 — plus `ar25` as a high-level anchor at 10 levels. Extra passes buy resolution exactly where a
game is unstable, so the flip-prone games are what earns 5 passes. Tier C is excluded: `g50t`,
`m0r0`, `sk48` and `tr87` scored zero in all three control passes.

**A stale label, corrected.** `score_run.py:25-31` says tier B "only becomes usable at n_passes>=4".
The control's own per-game data says otherwise: 7 of 12 tier-B games scored in all three passes,
while tier-A `r11l` scored in only 2/3. The tiering came from a Qwen3.6-vs-3.8 comparison and has
drifted; the selection above uses the measured flip rate, not the label.

**Mechanism, and how it is proven before any number is read.** The filter keys on `env_name`, not
`game_id` — `game_id` is `''` on every element of `benchmark_initial.pkl` because `game_api.py:228`
assigns it inside `start_game()` from the engine's `environment_info`, while `env_name` is populated
up front as 25 distinct `xxxx-<hash>` strings. The notebook asserts exactly 13 survived and aborts
otherwise, and the filter was dry-run against the real pickle before the push: 13 of 13 matched,
12 dropped, 0 missing.

**Tree:** `novelty-gate` only — the control config. `analyzer-temp-03` is OFF and **unrun**: its
pushed run was cancelled before producing anything, so it is not killed, just not yet measured.

**What this run produces** (no gate, no kill — it is the reference, not an arm): levels per pass and
per game, actions per level, tokens per action, mean and median score with their within-config sd,
and full transcripts. Those become the control for Phases 1–5.

**Expected, not gated.** The control scored 30.7 levels/pass over 25 games; these 13 games carry
~2/3 of that, so this set should land near 20/pass. That number is *not* comparable to 30.7 — a
different game set is a different denominator. Per-game means are the comparable quantity.

## `analyzer-temp-03` — pre-registered 2026-09-16, before the run

**The arm.** Analyzer sampling temperature **0.6 → 0.3**, set in `setup_commands.json`'s `setup_env`
dict — the frozen copy Kaggle actually executes. `top_p` 0.95, `top_k` 20, `max_output` 0 and the
32,768 context window do not move. Defined as `analyzer-temp-03` in `tools/rebrand_corvid.py`.

**Tree:** `novelty-gate` + `analyzer-temp-03`. The control ran with `novelty-gate` too —
`baseline3x_v23/corvid_setup_env.json` records `LOCAL_ANALYZER_TEMPERATURE: "0.6"` with every other
analyzer key identical to stock, and its artifacts carry 32 `revisited_state` halts — so this draw
moves exactly one variable against three measured passes.

**Why the rest of Phase 3 stays out.** A 2048–4096 `max_tokens` cap is not a tweak here: `max_output`
is 0 today, so nothing is sent, and `tool_agent.py:937` (`_reply_reserve_tokens = self._max_output_tokens
or 512`) means imposing a cap *also* cuts the history budget 31,744 → 28,160. Two variables, and both
halves already ran — `output-cap` was null because a turn is a retry loop (analyzer calls per action
2.10 → 2.24, no-tool-call responses 46 → 95), and `context-truth` lost on precisely that paired
reply-reserve shrink. Temperature is the one knob in this phase that moves one thing.

**Pre-registration.**

* **Control:** `baseline3x_v23`, FP8, `n_passes=3`: levels 33 / 30 / 29 (mean 30.7, sd 2.08).
* **Run:** the same notebook and serving, `n_passes=3`. About 6.6 GPU-h, the same as the control.
* **Mechanism check, read first:** the run's own `corvid_setup_env.json` must read
  `"LOCAL_ANALYZER_TEMPERATURE": "0.3"` with every other key matching the control, **and**
  `response_format_stats.py` must not show a worse markup-as-text or no-tool-call rate. Otherwise the
  arm did not fire cleanly and the score is not evidence.
* **Predicted outcome:** levels mean **+15%** (about 35.3). At sd 2.08 and n=3 per cell the SE of the
  difference is 2.08·√(2/3) ≈ 1.70, so +4.6 levels is ~2.7 SE and resolvable. Smaller real effects
  read as null — **+2 levels is 1.2 SE and is not a win.**
* **Kill:** levels mean <= 30.7 with the mechanism confirmed. The arm goes off.
* **Named risk:** a low temperature makes a thinking model loop — longer completions that never emit
  a tool call. It would show as heavier turn-token percentiles and more zero-action turns
  (`turn_economics.py`) and a rising idle-turn rate (`idle_turn_rate.py`; control 48.9%). Report that
  split alongside the total.
* **Reported, not gated:** dead-action rate (within-config sd 10.6 pp) and mean score.

## SFT v2 — the gate calibrated, v2 failed it, and the post-training line stops here

2026-09-16, `nancyadhiambo/arc3-sft-proxy-v1v2`, archived `data/run_traces/sftproxy_v1v2`. Base model, v1
and v2 served from one vLLM instance, the same 150 held-out public-game first requests each, greedy
decoding, 0 errors, 2-4 responses of 150 truncated per model.

| greedy, 150 paired prompts | act share | delta vs base | 90% CI | flips to acting / to inspecting | tool-call share |
|---|---|---|---|---|---|
| base `Qwen3.8-27B-FP8` | 42.0% | — | — | — | 98.0% |
| `sft-v1` (known bad) | 50.0% | **+8.0 pp** | **[+2.0, +14.0]** | 21 / 9 | 96.7% |
| `sft-v2` | 46.7% | **+4.67 pp** | [-1.3, +10.7] | 18 / 11 | 98.7% |

**The instrument is calibrated.** v1's greedy shift of +8.0 pp, on an interval excluding zero, reproduces
the +8.2 pp it showed in live play (43.6% -> 51.8% of tool calls containing `action(`; different
denominator, same direction and size). The temperature-0.6 version could not do this: it put v1 at
+3.3 pp on [-2.7, +9.3]. Greedy decoding is what made the measurement sharp enough to use.

**v2 fails the gate.** +4.67 pp is above the +3 pp bar, and its interval reaches +10.7. Rebalancing the
targets from 56.1% to 43.6% action calls roughly halved the drift but did not remove it: v2 still carries
~58% of v1's shift.

**Why rebalancing was not enough, and it is the interesting part.** The bias does not live only in the
action/inspection ratio of the targets; it lives in *which calls are kept*. Rejection sampling keeps only
calls inside segments that ENDED in a completed level, and those segments are short and action-dense by
construction -- on any game, easy or hard. Matching the target mix cannot undo a selection effect that
also shapes the reasoning inside each kept turn.

**Decision: the 12-game evaluation was not run, and the post-training line stops.** v1 carried +8.0 pp and
lost 40% of its levels (15.3 -> 10.0 per pass on these same 12 games). v2 carries +4.67 pp, so the expected
evaluation result is a loss; the pre-registered kill rule fires without spending 4.4 GPU-h to confirm a
predicted regression. Neither adapter is published or submitted.

**What a v3 would have to change** (not funded on current evidence): the *selection*, not the mix -- e.g.
keep whole level segments including the failed probes that preceded a completion, or weight turns by how
much they reduced uncertainty rather than by whether their segment happened to win. Any v3 runs this gate
before anything else, and the gate costs ~45 min.

**Kept from this arm regardless of the verdict.** The corpus builder and its replay proof, the CPU
corpus-build notebook, the LoRA-serving path (FP8 base + adapter in vLLM 0.19, verified end to end), the
game-level split, `tools/heldout_levels.py`, and a behavioural gate that now demonstrably detects the
failure mode for ~45 min instead of 6.6 h.

## SFT v2 trained; the behavioural gate as first specified cannot resolve its own calibration

2026-09-16. Both runs completed on the teammate account.

**Training** (`nancyadhiambo/arc3-sft-train-v2`, archived `data/run_traces/sfttrain_v2`): 982 samples,
245 updates, 3.45 h at 1,097 tokens/s, peak 90.1 GB, 1 OOM, 4 samples too long. Held-out loss (48 samples
from the 12 games it never trained on) **0.3573 -> 0.3046, -14.8%** -- the same drop v1 posted before
losing 40% of its levels, which is exactly why loss is not the gate.

**Calibration** (`arc3-sft-proxy-v1calib`, 150 prompts at the harness's temperature 0.6): the known-bad v1
adapter measured **+3.3 pp act share** (base 44.7% -> 48.0%), 90% CI **[-2.7, +9.3] pp**, tool-call share
unchanged. It "failed" the +3 pp threshold by 0.3 pp on an interval that contains zero, while its shift in
live play was +8.2 pp. **Sampling noise dominates at this size**: a v2 result of +2.9 pp would have
"passed" while being statistically indistinguishable from the adapter we killed. The gate as written is
not evidence either way, and was not trusted.

**Fix, before v2 is measured.** `kaggle_sft_proxy/` now serves the base model and every adapter from one
vLLM instance and decodes **greedily** (temperature 0), so each prompt yields one deterministic answer per
model and a difference between models is a policy difference rather than sampling luck. v1 and v2 are
measured in the same run on the same prompts: v1 calibrates the instrument, and if v1 shows no clear
positive shift there, the gate is discarded and the 12-game evaluation decides alone. Cost ~45 min: the
calibration run's median response was 95-107 s at concurrency 24.

## SFT v2 — pre-registered 2026-09-16, before its gate or evaluation ran

v1 failed on its **data**: its targets were 57% action calls, taken from winning turns on easier community
games, and it learned to act sooner. v2 keeps v1's stack and hyperparameters and changes only the data.

* **Sources:** Qwen3.8-27B-FP8's own play on the public 25 (`baseline3x_v23`,
  `calib_keithtyser_fp8_LB2.18`, `compaction_v23`; 125 game-runs, 147 levels), uploaded as
  `nancyadhiambo/arc3-public25-traces-v1`. Excluded: the Flash-Next NVFP4 runs (a different model),
  `levelmemory_v24` (the killed arm's prompt tags), and `sfteval_v1` (the adapter's own play).
* **Split by game** (`kaggle_sft_data/public25_split.json`: pairs ranked by completed levels, one game of
  each pair to each side by a seeded coin): train 13 games / 72 levels, held-out 12 games / 75 levels.
* **Rebalanced:** action-calling targets were 56.1% before rebalancing, the same bias again. Demoted to
  43.6%, the base model's share: 987 samples, 1,202 targets. Held-out corpus 857 samples, untouched.
  Built on Kaggle CPU (`nancyadhiambo/arc3-sft-data-v2`), with replay fidelity 98.7 / 98.0 / 98.7% and
  both leak checks passing.
* **Training:** `nancyadhiambo/arc3-sft-train-v2`, same LoRA r=16, lr 2e-4, accumulation 4, cap 16,384.

**Gate 1, behavioural** (`kaggle_sft_proxy/`, ~45 min). 150 held-out public-game first requests go to the
base model and the adapter, same seed. PASS if the adapter's act share is at most +3 pp above the base
model's (paired, bootstrap CI reported) and its tool-call share at most 2 pp below. **Calibration first:**
`arc3-sft-proxy-v1calib` must FAIL the known-bad v1 adapter (+8.2 pp in live play). If it passes v1, the
gate is not trusted with v2 and v2 goes straight to Gate 2 or is dropped.

**Gate 2, levels on the held-out 12 games only** (`kaggle_sft_eval/v2/`, 3 passes, ~4.4 h). The
evaluation plays exactly the 12 held-out games, so every level is on a game v2 never trained on. Measured
with `tools/heldout_levels.py` against the control on the same 12 games:

| held-out 12 | levels per pass | mean | beyond first |
|---|---|---|---|
| `baseline3x_v23` (control) | 16 / 17 / 13 | **15.3** (sd 2.08) | 21 |
| `sfteval_v1` (v1 adapter) | 9 / 12 / 9 | 10.0 | 9 |

* **Mechanism:** 36/36 prompt snapshots read `model: corvid-sft`.
* **Predicted:** at least parity. The honest prior after v1 is "no gain". A result counts only if the
  per-pass mean clears 15.3 by more than noise (sd ~2 per pass, so about +3.5 levels per pass).
* **Kill:** per-pass mean <= 15.3. Then post-training on self-generated trajectories stops here.
* **Reported, not gated:** act share of tool calls, dead-action rate, levels beyond the first.

## SFT adapter evaluation — served correctly, levels −40%. Killed.

2026-09-15, `nancyadhiambo/arc3-sft-eval-v1` (`kaggle_sft_eval/`), archived as `data/run_traces/sfteval_v1`.
The Corvid harness exactly as `baseline3x_v23` (novelty-gate tree, FP8 Qwen3.8-27B, 3 passes, full budget),
with every analyzer request routed through the full-epoch LoRA adapter as `corvid-sft`.

**Mechanism, read first: fired.** vLLM logged `Loaded new LoRA adapter: name 'corvid-sft'` and listed it at
`/v1/models`, the in-setup smoke request answered through it, and **75 of 75** prompt snapshots read
`model: corvid-sft` (control: 75 of 75 `Qwen/Qwen3.8-27B-FP8`).

| | `baseline3x_v23` | `sfteval_v1` |
|---|---|---|
| levels per pass | 33 / 30 / 29 (mean 30.7, sd 2.08) | **16 / 22 / 17 (mean 18.3, sd 3.21)** |
| levels beyond each game-run's first | 40 | **12** |
| game-runs clearing a first level | 52 | 43 |
| `paired_compare` levels | | delta -0.48/game, 90% CI [-0.76, -0.24], won 0 / lost 8 / tied 17 |
| dead-action rate (`gate_from_events`) | 42.7% | **52.1%** |
| level-ups per 100 actions | 1.20 | **0.80** |
| idle-turn rate | 48.9% | 41.6% |
| analyzer calls that captured an action | 50.3% | 59.1% |
| python tool calls containing `action(` | 43.6% | **51.8%** (training targets: 57%) |
| tool-call format / markup as text | 98.2% / 0% | 96.6% / 0% |
| median reasoning chars per response | 3,876 | 3,802 |
| decode tok/s / prefill tok/s / prefix cache | 419.5 / 2,447 / 38.9% | 414.0 / 1,805 / 44.7% |
| actions / tokens | 7,666 / 8.19M | 6,836 / 6.45M |

Levels fell 12.4 per pass, about 5.6 SE on the difference of pass means. The kill criterion (no gain at
n=3) fired decisively.

**What it was not.** Not serving: decode throughput is unchanged (the summary's lower job-level
tokens/sec reflects fewer tokens, not a slower server; LoRA did cost ~26% of prefill throughput).
Not formatting: tool calls stay intact, no markup leaks into text, and reasoning length is unchanged.

**What it was: the adapter learned to act sooner.** The share of tool calls that execute actions rose
43.6% -> 51.8%, idle turns fell, and those extra actions were worse: dead actions +9.4 pp, level-ups per
100 actions -33%, and levels beyond the first down 70%. That matches the corpus. 57% of the targets
called `action()`, and they were drawn from *winning* segments of *easier* community games (16x16,
3-7 levels), where acting quickly works. On the public 25, inspection is what finds the rule.

**The lesson worth more than the arm.** Held-out imitation loss fell 14.8% while levels fell 40%.
Imitation loss on self-generated winning turns did not predict play, and on this corpus it pointed the
wrong way. Never fund an SFT variant on loss alone.

**Unresolved, and untested here.** The adapter was trained on bf16 weights and served on the FP8 repack.
The corpus came from a `history-compaction`-on run, with tool messages rebuilt from transcripts. Either
could contribute, but neither explains the direction of the behavioural shift.

**Do not publish or submit this adapter.** Any further SFT must change the *data* (e.g. match the
target set's difficulty, keep inspection turns, weight by efficiency), not the optimiser, and should be
gated first on a cheap behavioural proxy (act/inspect share on replayed prompts) before another
6.6-hour evaluation.

## SFT full epoch — held-out loss −14.8%, most of it in the first quarter

2026-09-15, `nancyadhiambo/arc3-sft-train-v1`, archived as `data/run_traces/sfttrain_v1` (report and
adapter configs; the 445 MB adapter stays on Kaggle as that kernel's output). LoRA r=16, lr 2e-4, gradient
accumulation 4, warmup 10 updates and cosine decay to 10%, cap 16,384 tokens, held-out games drawn with the
pilot's seed.

| | measured |
|---|---|
| rehearsal on the 4-layer random model | passed: 2 updates, 2 evals, a real checkpoint written |
| trained | 1,301 samples (6 skipped as too long, 1 OOM), 325 updates, 17.2M tokens / 2.7M target, **4.34 h** |
| speed / memory | 1,111 tokens/s; **peak 93.0 GB of 95** (the pilot's 74.7 GB was on 64 samples) |
| held-out loss, 48 samples from 7 unseen games | **0.3816** -> 0.3346 -> 0.3307 -> 0.3271 -> **0.3253** at 1/4, 2/4, 3/4, end |
| the pilot's 8 samples | 0.340 -> **0.2795** (the pilot reached 0.286 on 64 samples) |

Two readings worth keeping. The gain is monotone but front-loaded: 85% of the drop arrives by the first
quarter, so a second epoch on this corpus is a weak lever. Memory headroom is gone: at 93 GB peak, a
longer token cap would need a smaller rank or activation offload. As with the pilot, this is imitation
loss on winning turns, not play. The 3-pass evaluation (`kaggle_sft_eval/`) is the gate.

## SFT pilot — LoRA on Qwen3.8-27B fits, trains at 3.7M tokens/GPU-hour, and lowers held-out loss. GO.

2026-09-14, `nancyadhiambo/arc3-sft-pilot` v3 (team account), archived as
`data/run_traces/sftpilot_v3` (report and adapter config; the 445 MB adapter is not kept). Code in
`kaggle_sft_pilot/`, corpus from `tools/build_sft_dataset.py` (see its commit for the replay proof).

**Setup.** bf16 `helltester2/qwen3.8-27b-bf16`, LoRA r=16 / alpha 32 on every `language_model` Linear
(q/k/v/o, gate/up/down, Gated DeltaNet `in_proj_qkv/z/b/a` + `out_proj`: 496 layers, 116.7M trainable
params), vision tower frozen. Gradient checkpointing; loss only at target positions (hidden states ->
`lm_head`). 64 training samples, one pass, lr 1e-4, batch 1. Corpus `sft_bench110_v1` (community games
only, public 25 held out), capped at 16,384 tokens by dropping the oldest carried history.

| | measured |
|---|---|
| stack | torch 2.10.0+cu128, transformers 5.8.0, peft 0.20.0, **fla 0.5.2 used** (`is_flash_linear_attention_available` true); `causal_conv1d` absent (torch fallback) |
| corpus under the cap | 1,495 / 1,501 samples, **19,810,612 tokens / 3,108,123 target tokens per epoch**, 0 encode errors |
| fit | weights 51.0 GB; **peak 74.7 GB allocated / 78.5 GB reserved** of 95 GB at up to 16,297 tokens; 0 OOMs |
| speed | **1,036 tokens/s = 3.73M tokens/GPU-hour -> 5.3 GPU-hours per epoch**; median step 12.1 s; 8 of 64 steps at 17-27 s (likely first-seen shapes compiling) |
| overhead per notebook | install 75 s, corpus encode 105 s, smoke 52 s, model load 333 s |
| **signal** | held-out target-token loss (8 samples from 7 games never trained on) **0.340 -> 0.286 (-16%)** after 64 steps |
| adapter | 445 MB |

**How to read the signal.** It is imitation loss on winning turns, not play. The corpus is the model's
own output, so base loss is already low (0.34 nats/token); a drop means the model moved toward the
turns that led to completed levels, on games it never saw. n=8 eval samples. The per-step training loss
(first 16 mean 0.301, last 16 mean 0.337) is not a trend: every step is a different sample. Levels are
still the only gate that matters, and nothing here measures them yet.

**What broke first, all found cheaply.**
* v1 died after 82 s: `pip install --target` left `huggingface_hub-0.36.2.dist-info` beside the new
  1.5.0, and transformers 5.8.0 refused to import. The Corvid arm clears replaced packages before its
  overlay; the pilot copied the flags and not that step. Fixed by `clear_for_overlay()`.
* Found by reading transformers 5.8.0, before it could cost a model load: Qwen3.5's M-RoPE raises
  without `mm_token_type_ids` when images are passed. That is why a smoke stage now runs a 4-layer
  random-init copy of the architecture through the real training code before the checkpoint loads.
* v2's smoke stage caught the next one 3.5 minutes in: peft 0.20 raises on the base image's torchao 0.10.0
  (outside the install target). Neutralised; proven locally against a fake torchao first.

**Next, and what is still unproven.**
1. **Full epoch.** 1,495 samples ~ 5.3 GPU-hours + ~10 minutes overhead, inside one 12-hour session.
   Use a larger held-out eval set, and save the adapter at checkpoints.
2. **Serving for evaluation.** vLLM 0.19's `Qwen3_5ForCausalLMBase` declares `SupportsLoRA`, and with LoRA
   enabled it splits the packed `in_proj_qkvz` / `in_proj_ba` back into the names this adapter targets.
   So the FP8 serving stack plus `--enable-lora` should work without merging and re-quantizing. That is
   unverified on the FP8 base and on peft's module naming: smoke it with a few requests before
   spending a 3-pass evaluation.
3. **Gate.** Levels at n=3 against `baseline3x_v23` (30.7), with a mechanism check that requests were
   actually routed to the adapter.
4. **Rules.** A submission may only use a publicly available model, so the adapter must be published
   before any draw uses it.

Known builder flaw: sample ids collide when one analyzer step and action number repeat across calls
(3 duplicates among the 64 pilot steps). This affects labels only, not training content. Fix before
the next corpus build.

## `level-memory` — mechanism fired 100%, levels fell 22%. Killed.

**What the harness throws away at a level boundary.** `_update_summarized_knowledge_from_step_summary`
clears world/goal/action model, findings, open questions and plan on every level-up *and* every
GAME_OVER. The key it spares, `cross_level_notes`, is almost never written. GAME_OVER is the worse
case: the runner auto-resets to the same level, and stock erases what was learned about that level
right before the replay.

Measured free on the control, with the new `tools/knowledge_carry.py` (events.jsonl terminal actions
paired with the `[USER PROMPT]` either side of them in `transcripts/*.txt`):

| run | level-ups | GAME_OVERs | world model in the prompt before | still there after | survival |
|---|---|---|---|---|---|
| `baseline3x_v23` | 92 | 44 | 46 | **0** | **0.0%** |
| `calib_keithtyser_fp8_LB2.18` | 25 | 14 | 14 | 0 | 0.0% |
| `nvfp4_v4` | 35 | 38 | 29 | 0 | 0.0% |
| `compaction_v23` | 30 | 17 | 17 | 0 | 0.0% |

Zero survival across all four runs is the defect, measured. Also measured: only **46 of 136** terminal
events in `baseline3x_v23` had a world model to lose, so the arm acts on about a third of them. 54% of
that run's actions (4,124 / 7,666) came after a level-up.

**The arm** (`tools/rebrand_corvid.py`, two patches, one intervention). A level-up keeps world/goal/
action model and clears findings, questions and plan, which belong to the old layout. A GAME_OVER
clears only the plan. Every kept item is tagged `[carried across level-up; re-verify on the current
board]` until the model rewrites it. `run_complete` wipes as stock. It adds nothing to the window
beyond the block the model already wrote, so it does not buy context with prefill, which is how
`context-window` lost 42% of its actions. `tools/test_level_memory.py` runs the same scenarios against
the stock and generated trees: stock must wipe and the arm must keep.

**Tree:** `novelty-gate` + `level-memory`. `context-truth` is off (causal claim falsified on
`nvfp4_v6`, never run on FP8), so the tree is `baseline3x_v23`'s config plus this one arm.

**Precedent, and why this is still untested.** `memory-supervisor`'s `durable-vs-volatile-memory`
patch touched the same function in August. It kept goal and action model but still cleared
`world_model` on every level-up and death. It shipped only inside `l5l6_run`, together with a
stagnation supervisor and batching, and is recorded as confounded. So the lever has never had its own
draw. The two arms rewrite the same stock span, so they are mutually exclusive, and `_local_validate.py`
now says so rather than failing on the inactive anchor.

**Pre-registration.**

* **Control:** `baseline3x_v23`, FP8, `n_passes=3`: levels 33 / 30 / 29 (mean 30.7, sd 2.08).
* **Run:** the same notebook and serving, `n_passes=3`. About 6.6 GPU-h, the same as the control.
* **Mechanism check, read first:** `knowledge_carry.py` pooled survival **>= 90%** and a non-zero
  `[carried across` tag count. Otherwise the arm did not fire and the score is not evidence.
* **Predicted outcome:** levels mean **+15%** (about 35). A 15% difference is ~2.7 SE at n=3 vs n=3
  given sd 2.08, so it is resolvable. Smaller real effects will read as null.
* **Kill:** levels mean <= 30.7 with the mechanism confirmed. The arm goes off.
* **Named risk:** carried mechanics that are wrong on the new level. It would show as fewer levels
  beyond each game-run's first (control: 92 levels, 52 game-runs with one, so 40 beyond the first).
  Report that split alongside the total.
* **Reported, not gated:** dead-action rate (within-config sd 10.6 pp) and mean score.

**Result, 2026-09-14** (`data/run_traces/levelmemory_v24`, 6h37m, 8.32M tokens, run on a teammate's
account). **The mechanism fired completely, the kill criterion fired, and the arm is off.**

| | `baseline3x_v23` | `levelmemory_v24` |
|---|---|---|
| world-model survival across terminal events | 0.0% (0 / 46) | **100.0% (85 / 85)** |
| `[carried across` tags in prompts | 0 | 1,363 |
| levels per pass | 33 / 30 / 29 (mean 30.7) | **25 / 25 / 22 (mean 24.0)** |
| game-runs clearing their first level | 52 | 51 |
| levels beyond each game-run's first | 40 | **21** |
| actions | 7,666 | 6,431 |
| GAME_OVERs | 44 | 49 |
| tokens / action | 1,069 | 1,293 |
| dead-action rate (`gate_from_events.py`) | 42.7% | 43.6% |
| idle-turn rate | 48.9% | 51.1% (longest streak 34 → 77, sc25) |
| surviving context turns / prefix cache | 5 / 38.9% | 5 / 39.2% |

Levels fell 22%. The difference of pass means is ~4.3 SE (sd 2.08 and 1.73 at n=3), and
`paired_compare.py` gives P(better) 0.02 (won 2, lost 6, tied 17). Serving was indistinguishable
(prefix cache, KV use and running requests all match), so the stack is not the cause.

**The loss sits where the named risk said it would.** Games reaching a first level were unchanged
(52 → 51); levels *beyond* the first nearly halved (40 → 21). Carrying the previous level's world
model into a new layout misleads the model rather than helping it, so **the stock wipe at a level
boundary is load-bearing**. Do not reopen "keep the world model across a level-up" without new
evidence. GAME_OVER-only carry is not separately shown to hurt here, but it also shows no gain:
first-level clears are flat, and in this run GAME_OVER carry and level-up carry act on the same
game-runs, so the two cannot be cleanly split.

**What to keep.** `tools/knowledge_carry.py` separated "did the arm fire" from "did it help" in one
read. Without it, a 22% drop would have looked like a possible bug rather than a clean negative.
Any future arm that changes what the model is shown gets the same kind of check.

**Operational note.** The `amosokello451/corvid-source` Kaggle dataset still carries this arm until
the bundle is re-pushed from the reverted tree. Do not submit from that notebook before re-pushing.

## Competitive survey, 2026-09-12 — and the offline-mean doctrine is wrong

**Every public notebook in the 1.2-2.7 band is the same harness.** Sources pulled via the
unauthenticated `kernels/pull` API (free, no credentials):

| notebook | harness | base model | serving | policy edits | LB (our draw) |
|---|---|---|---|---|---|
| `jeroencottaar/tufa-labs-duck-harness-...` | Duck/TAAF | Qwen3.6-27B-FP8 | stock | — | 1.21 |
| `foysalemonshanto/lb-9-arc3-duck-v12...` | Duck/TAAF | Qwen3.8-27B-FP8 repack | stock | **none** | 1.94 |
| `romantamrazov/arc-real-agi-solution` | Duck/TAAF | Qwen3.8-27B-FP8 repack | V31 + watchdog | **none** | 1.60 |
| `keithtyser/duck-qwen3-8-27b-fp8` | Duck/TAAF | Qwen3.8-27B-FP8 | prefix cache on | **none** | 2.18 |
| `keithtyser/...-flash-next-nvfp4-mtp` + all `anim-base` forks | Duck/TAAF | Qwen3.8-Flash-Next-NVFP4 | MTP3, no prefix cache | **none** | 2.18 / **2.70** |

The forks' own description is explicit: *"The Duck prompts, tool-use loop, game policy, and
scorer remain unchanged. My changes are limited to model serving, performance, and (new,
optional) prompt optimization."* So the public spread from 1.21 to 2.70 is **base model and
serving**, not harness — which is exactly what Tufa say drove their own development
(discussion 717133: *"The main driver of improvement came from better base models and
introducing multi-modality"*). Note the "anim-base" forks are NOT jakobbrggen's animation arm;
they attach keithtyser's NVFP4 datasets and the name is vestigial.

Non-LLM frameworks are far below this band: `nihilisticneuralnet`'s BFS solver announces
**0.46** in its own title, consistent with our own explorer measuring 0.151.

**The offline-mean doctrine at the top of this file is wrong, and this is how.** It cites
discussion 732854 for "r = -0.445 across six other teams". That thread has since filled in.
The current nine self-reported (public-25 mean -> LB) pairs:

    Fususu 17.34->5.19 | s3werst 11.95->3.99 | Scott Le Grand 11.04->2.71 | daoviet 6.8->1.19
    Nick Pellegrin 5.2->1.6 | OverfitOracle 5.0->1.6 | mikelou1 2.8->2.4
    Fususu(Aug) 3.8->~1.35 | Scott(Aug) 3.8->0.9

**r = +0.89**, ratio LB ~ offline x 0.30. The original anti-correlation was computed across
OUR OWN arms, every one of which sat between offline 0.96-3.05 and LB 0.83-1.15 — inside the
noise band on both axes. Correlating noise against noise returns an arbitrary sign. Across a
6x spread of real capability the relationship is strong and positive. **Offline mean is not
anti-correlated; it is uninformative within noise and informative across large differences.**

Two immediate consequences. It independently confirms `nvfp4_v5` as a real regression
(1.91 offline -> ~0.6 predicted LB) and places `nvfp4_v4` (6.73 -> ~2.0) where our anim-base
draws actually landed. And it sets the target arithmetically: **LB 8 needs offline ~25-30.**
Van-Phuc Huynh reports 24.x, Fususu 17.34, CreateAMind 12.4. We are at 6.73.

**Where the top of the board actually is.** Nobody above ~3 is running a stock Duck fork.
OverfitOracle, at 5.0+ offline / 1.6 LB: *"a very different approach in the harness + model...
We completely redesigned it."* Scott Le Grand reports 11.04 offline -> 2.71 LB from a
*game-independent* harness, and separately that game-specific solvers hit ~38% RHAE / 116 of
183 levels — which does not generalise and is not submittable as a general agent.

ARC Prize's own docs name the distinction we keep circling: a **Standard harness** "carries
forward model-selected notes", a **Provider Adapter harness** "preserves reasoning state and
compacts longer conversations so the model can reuse prior work". Duck is the former. That is
the same axis as OpenAI's 13.3%->38.3% result and as the context finding below.

## The harness evicts history it has already paid for — measured, 2026-09-12

Free, from artifacts we already own (`tools/context_budget.py` + the runs' own
`vllm-metrics-final.prom`). This is the first measurement of what the harness *gives* the model
rather than what the model did with it.

**1. History depth drives outcomes, and v4/v5 is the natural experiment.** Same policy tree,
context 32 K vs 16 K:

| | v4 | v5 |
|---|---|---|
| assistant turns surviving in the final request | **8** | **3** |
| history tokens (median) | 14,404 | 4,660 |
| history share of request | 82.0% | 59.5% |
| reasoning blocks retained | 100% | 100% |
| dead-action rate | 38.9% | 60.1% |
| levels | 35 | 20 |

Cutting memory from 8 turns to 3 doubled the dead-action rate. Note also that **retained
reasoning is confirmed ON empirically** — every surviving `[ASSISTANT]` block in `prompts/*.log`
carries its `[REASONING]`, which settles that question without reading vLLM's source.

**2. Idle turns and dead actions are different wastes and can move in opposite directions.**
v5 *improved* idle-turn rate 45.5% → 29.8% (the serving fix worked) while dead actions doubled.
Chaining them gives the real currency:

| | turns | actions | novel actions | levels | novel/level |
|---|---|---|---|---|---|
| v4 | 1,363 | 3,723 | **2,273** | 35 | 65 |
| v5 | 1,512 | 4,568 | **1,823** | 20 | 91 |

v5 ran more turns, wasted fewer of them entirely, got more actions out of each — and produced
20% fewer novel actions. Gate on novel actions, not actions.

**3. The context budget is computed with a heuristic that overcounts ~1.6x.**
`_estimate_tokens` (`tool_agent.py:462-467`) is `(len(json.dumps(payload)) + 2) // 3` — chars ÷ 3
of the JSON-serialised request, so it pays JSON escaping (every `\n` in the ASCII board costs
two chars), `ensure_ascii` expansion, and **the base64 image data URI on every user turn**, for
an image whose true cost is ~84 vision patches. The harness trims until that estimate reaches
`_context_budget_tokens`, so it stops well short of the real window:

| | analyzer budget | true avg prompt (server) | utilisation | estimate/actual |
|---|---|---|---|---|
| v4 | 31,744 | 20,051 | 63.2% | **1.58x** |
| v5 | 15,360 | 9,409 | 61.3% | **1.63x** |

Two different context sizes landing on the same ~62% is what makes this a multiplicative bias
rather than noise. **The harness is discarding roughly 60% more history than it needs to, in a
window it has already paid for.**

And it does not need a better heuristic: the server returns exact `prompt_tokens` in `usage` on
every response, `_chat_completion` already captures it (`:1333`), and `_accumulate_usage_tokens`
(`:994-1020`) already parses it — for metering only. Nothing feeds it back into the trim loop.

**The arm this implies** (pre-registered here before it is built): calibrate
`_estimate_request_input_tokens` against observed `usage.prompt_tokens` with a running ratio.
Predicted: surviving history 8 → ~13 assistant turns at identical token cost, no extra GPU.
Gate: **novel actions** and level-ups/100, not dead-rate alone. Kill criterion: if
`context_budget.py` does not show surviving turns rising, the mechanism did not fire and the
score is not evidence.

## A note on how these two runs were spent

v5 moved four variables in one 3.82 GPU-hour run. The result is interpretable only because the
mechanical instrumentation (`vllm_throughput.py`) separated "did the change happen" from "did the
score move" — without that it would have been three hours for nothing. Every future arm gets one
variable, a predicted direction, and a kill criterion written down before the push; see
`PLAN.md`. The standing cost of ignoring this is documented at `l5l6_run` above.

## The gate cannot resolve our arms — `baseline3x_v23`, the first 3-pass run

2026-09-07, `data/run_traces/baseline3x_v23`. One config — novelty-gate only, compaction off
— played the 25 games three times (`n_passes=3`, 75 game-runs). `corvid_setup_env.json` and
`solver.pkl` diff to **zero** against `noveltygate_v1`, so the three passes differ only by
sampling.

| pass | actions | dead | rate | levels |
|---|---|---|---|---|
| 1 | 2537 | 875 | **34.5%** | 33 |
| 2 | 1864 | 659 | **35.4%** | 30 |
| 3 | 3265 | 1739 | **53.3%** | 29 |

**mean 41.0%, sd 10.60 pp.** Every arm verdict this project ever issued was a 3-7 pp delta
against a *single-sample* baseline of 33.7%: novelty-gate "PASS" (−7.0), compaction "FAIL"
(+4.9), mtpspec "FAIL" (+1.5), motionchannel "FAIL" (+4.1). **All of them sit inside one
standard deviation of this config's own spread.** Only `reasoning_low_v1` (48.8%) and
`servingv22_v1` (45.1%) are far enough out to carry meaning.

Do not read that as "the metric is worthless". The r = −0.797 correlation with the LB was
computed across runs each carrying this much internal noise, so it can still hold on
average; what it cannot support is a PASS/FAIL on one run at a delta under ~10 pp.

**The variance has a specific, fixable cause.** Pass 3's spike is essentially one game:

    su15   pass1  78 actions / 26% dead
           pass2  84 actions / 33% dead
           pass3 562 actions / 88.4% dead   <- 497 of pass 3's 1739 dead actions

Drop su15 and pass 3 is 45.9%; drop the top two and it is 43.1%. Same shape in `lf52`
(250 actions, 83.2%), `dc22` (77.4%), `g50t` (74.8%), `sp80` (356, 64.6%). These are runaway
loops, and **`novelty-gate` cannot stop them** — `_NOVELTY_PATIENCE=8` truncates a *batch*
after 8 consecutive dead actions and the model simply opens another. Nothing ends the game
or takes its budget.

Second confound found on the way: dead-action rate correlates with actions/game at
**r = +0.665** across 11 archived runs (slope +0.138 pp per extra action/game), so runs at
different action counts are not directly comparable on it either.

**What the 3 passes bought elsewhere.** First direct measurement of within-config score
spread: mean per-game sd **2.72** across identical passes, 8 of 25 games flip between scoring
and not scoring, and only 13 of 25 score in all three. `ft09` ran 14.29 / 14.29 / 41.43.
That is the noise every single-pass A/B has been fighting.

Note the run was not budget-neutral: the wall-clock guard only clamps *downward*, so at 3
waves the per-game budget stayed at 7920 s and the run used 6.61 h and 9.54 M tokens against
noveltygate_v1's 2.2 h and 3.23 M. Three full-length samples, 3× the GPU.

## The offline/LB gap is not mechanical — `bench110_v2`, the first unseen-game run

2026-09-06, `data/run_traces/bench110_v2`. The **unmodified Corvid policy** over 110 games
from `amosokello451/arc3-unseen-games` (249 community environments, public-25 overlap
removed), in the submission's own shape. The first number this project has ever produced
from games it did not tune on.

    corvid: 110 games / 28 slots = 4 wave(s); per-game budget 7920s -> 7860s
    BENCH110 pool=249 sampled=110 scoreable=48 seed=20260906

**Mechanics are clean, and that closes a hypothesis.** 110/110 games played, none took zero
actions, the guard sized the budget as designed, and the run finished in 6.80 h of an 8.73 h
schedule because winners freed their slots. Per-game token spend looks alarming (CV 70.9%
against the 25-game run's 5.2%) until it is split by outcome:

| | won (51) | gave_up (59) |
|---|---|---|
| tokens/game | 27,343 | **130,049** |
| actions/game | 85.1 | 167.5 |
| levels/game | **5.20** | 0.83 |

130,049 for the losers is statistically identical to the 25-game run's 128,549. **Nothing
starved.** So offline 4.85 -> LB 2.99 is not wave starvation or lost games, which was the
leading explanation for it.

**Nor is it a generalisation failure.** The solver won **51 of 110 unseen games** outright,
median depth 5, where it wins **0 of 25** on the public set.

**But the bench is not the LB predictor it was built to be.** The community games are
structurally easier (16x16 grids, 3-7 levels) and 201 of 249 ship a baseline list that
disagrees with the engine's `win_levels`, so only 48 can carry an RHAE at all (mean 5.948,
median 0.224 over those 48). Treat it as a mechanical rig and a breadth check, not as a
score that predicts the leaderboard, until it is calibrated against a config whose LB we
already know.

**The finding worth keeping:** games that succeed do so cheaply; games that fail burn 5x the
tokens and go nowhere. 59 losing games absorbed 7.7M of the run's 9.07M tokens — 85% of
everything the GPU did — to clear 0.83 levels each. Levels-per-token separates winners from
losers by ~30x, which makes it the gate for any budget-reallocation arm. Note also
tokens/action 637 here against 1350 on the public 25: the model spends twice as much per
action on hard games and still fails them.

## Reading these

```
python tools/run_report.py     data/run_archive/v18_LB1.05  data/run_archive/v15_LB1.15
python tools/dead_action_rate.py data/run_archive/v15_LB1.15 data/run_archive/v18_LB1.05
python tools/paired_compare.py   data/run_archive/v15_LB1.15 data/run_archive/v18_LB1.05
python tools/vllm_throughput.py  data/run_archive/v18_LB1.05 data/run_archive/imgfix_unsubmitted
```

## Noise calibration — read this before believing any single result

**The leaderboard.** `arc-agi-3-duck-solver-stock` was submitted unchanged on 2026-08-19 and again on
2026-08-20. Same notebook, same dataset, same model. It scored **2.16** and then **1.57**. So at least
**±0.6 of LB movement is not attributable to code**, and a single submission is close to
uninformative. The honest expectation for any one submission of the 2.18-era config is nearer **1.95**
(the mean of 2.18, 2.16, 1.57) than 2.18.

**Offline.** The stock 2026-08-19 run and `corvid_rebrand_control` are the same configuration up to a
rename. `tools/paired_compare.py` over the 25 shared games:

| metric | delta | 90% CI | P(better) |
|---|---|---|---|
| `levels_completed` | **+0.000** | [−0.36, +0.32] | 0.47 |
| `final_score` | **−0.666** | [−3.47, +1.88] | 0.35 |

Both runs completed 26 levels; 13 of 25 games tied exactly. This is the project's first null
calibration, and it is the reference point for "what does no change look like". Note that even
`turn_economics` metrics move on a null pair (actions/game 77 → 91, p99 turn tokens 31.6k → 39.9k), so
treat single-run deltas there as directional only.

## `vista_capped_v16` — three confounds, one clean signal, and a budget bug

The first VISTA run on `agent/avo/`. **Not a valid test of the arm**, and the reason is worth
recording precisely because it took four separate checks to see.

| | Corvid v19 | AVO v16 |
|---|---|---|
| actions | 2,318 | 2,397 |
| model turns | 1,095 | **3,761** |
| actions/turn | 2.12 | **0.64** |
| generated tokens | 3,030,882 | **626,967** |
| tokens/action | 1,308 | **262** |
| **levels** | **26** | **4** |
| mean RHAE | 4.58 | 0.22 |
| seconds/game | 7,920 | **1,874** |
| MM (image) cache | 93.1% | **95.4%** |
| text prefix cache | 33.7% | **89.1%** |
| **prefill share** | 84.1% | **91.3%** |

**Three confounds, all of them ours:**

1. **A quarter clock.** Interactive `TOTAL_BUDGET_S` was `45*60`. After a 420 s finalise margin
   and ~406 s of setup, every game got **1,874 s against ~7,920 s**, and all 25 ended "out of
   time". `SETUP_MARGIN_S` was defined and *never referenced*. Fixed to 3 h, which is what the
   Corvid arm already runs interactively.
2. **Thinking was off.** `VLLMSession.thinking` defaulted to `False` and nothing ever set it —
   while the comment beside the request builder read *"Left ON by default: it matches the control
   config."* The comment was right and the code was doing the opposite, so **every AVO run ever
   made was a non-thinking harness measured against a thinking Corvid**. 262 tokens/action against
   1,308. `reasoning_low_v1` cut 51% and lost 19% of levels; this was an 80% cut.
3. **Metering tripled the prefills.** 3,761 turns for the same action count. Every turn re-prefills
   the conversation, so prefill went **84.1% → 91.3%** — the exact opposite of what the vision
   change exists to do. **The two VISTA elements fight each other on this hardware: images cut the
   cost of a prefill, metering multiplies how many prefills there are.** It also undershot its own
   target at 0.64 actions/turn, meaning a third of turns bought nothing.

**The one clean signal, and it is a good one:** the text prefix cache went **33.7% → 89.1%**.
AVO's reseed-from-disk compaction is dramatically better than Corvid's oldest-message eviction,
and that is independent of every confound above. The MM cache also held at 95.4%, so the images
genuinely reached the encoder.

**Also measured, and unexplained by the confounds:** **175 of 518 segments (34%) bought zero
actions**, 167 of them with no error at all — the model inspects to its 8-turn cap and never acts.
163 fallback segments × 8 actions accounts for **53.7% of every action in the run** coming from the
zero-token classical player rather than the model. Watch this number in v17.

## Prefill is 84.1% of the token work, and no arm had ever attacked it — the VISTA arm

Every arm through `motionchannel_v19` attacked decode (`mtp-spec`), window size (`context-window`),
thinking budget (`reasoning-effort`) or scheduling (`batching`). None touched the dominant cost.
Measured from `motionchannel_v19/vllm-openai-server.log`, 795 samples:

| | tokens/s (mean) | total |
|---|---|---|
| prompt (prefill) | 2302.9 | 1,830,843 |
| generation | 434.3 | 345,272 |
| | | **prefill = 84.1%** |

The same log carries the reason to move board information into an image:

| cache | hit rate |
|---|---|
| **MM (image)** | 90.3% mean, **93.1%** final |
| text prefix | 42.3% mean, **33.7%** final |

A board sent as an image lands in a 93%-hit cache; the same board as text lands in a 34%-hit cache,
because the text prompt shifts every turn and invalidates the prefix behind it. `ctxwindow_v1` is the
supporting datapoint from the other direction — it grew prefill 18.3M → 24.5M and **lost 42% of its
actions**. More prefill demonstrably hurts, so less prefill was the untested direction.

**Sizing, so nobody re-derives it.** A rendered 512×512 board is a 3,994–4,510 byte base64 data URL
(median 4,094, measured over 40 real v19 boards). Through Qwen3.8's 2×2 merger that is ~256 real
tokens at patch 16, ~334 at patch 14. The naive `len(json.dumps(payload))//3` estimator reads it as
**~1,361** — a 3.4× overstatement, which across an 8-turn segment is 10,888 phantom tokens of a
28,672 budget. Images are costed at a flat constant instead; `tools/test_vision.py` asserts the
estimate is *invariant to image size*.

**What this arm is, and what it is not.** It runs `agent/avo/` (not Corvid) on the `no_world_model`
rung with a 512×512 image alongside the exact text grid. It is *not* a faithful VISTA replication:
VISTA scored 100.00 RHAE with **Claude Opus 5.0** using **7,542 actions across 25 games — 302 per
game against our 93**, on a frontier model with free unlimited tool calls. The architecture ports;
the compute does not.

**Gate this arm on prefill share and MM cache hit rate, not just the usual two.** If prefill does not
fall, the arm did not do the thing it exists to do, whatever the score says. And if MM cache hit rate
collapses, the image is being re-encoded every turn and the whole rationale is gone.

**Unverified risk, stated up front:** Qwen3.8's vision tower merges roughly 4×4 cells into one token,
and the model config is not in our bundle so the exact patch size is unconfirmed. The image may carry
layout without carrying cells. The text grid is kept for exactly this reason — a blurry encoder then
degrades the observation instead of blinding the agent.

## The thinking cap backfires — `LOCAL_ANALYZER_MAX_OUTPUT` is coupled to the context budget

Setting `LOCAL_ANALYZER_MAX_OUTPUT=2500` to buy more turns per game did the exact opposite: turns/game
fell 22.1 → 9.4 and levels 26 → 13. The cap itself worked (p99 turn tokens 39,930 → 21,360, and
actions/turn actually rose 4.10 → 4.71 from the batching prompt). What killed it was a second-order
effect, measured end to end:

| link | control | bundle |
|---|---|---|
| `max_output_tokens` | server default | 2500 |
| `reply_reserve_tokens` (`tool_agent.py:937` — `self._max_output_tokens or 512`) | 512 | 2500 |
| `context_budget_tokens` (`tool_agent.py:945-948`) | 31,744 | 29,756 |
| prefix cache hit rate | 36.1% | 21.7% |
| prefill tokens | 18.3M | 24.5M (+34%) |
| generated tokens | 3.46M | 3.13M (−9%) |

A 6.3% smaller context budget forces history trimming more often; every trim changes the prompt
prefix and invalidates the cache; the GPU then burns its time re-prefilling instead of generating. The
GPU was saturated in both runs (~24.7 running requests, 0% idle, all 25 games using their full 7920 s)
— this was never idleness, it was misspent compute. Note the same failure mode is recorded above for
`imgfix_unsubmitted` ("prefix cache collapsed 63%→35%").

**Before touching any analyzer knob, check what else it feeds.** And treat `Prefix cache hit rate` in
`vllm-openai-server.log` as a first-class gate: it moves before, and more legibly than, the score.

## The timeout cut backfires too — `analyzer_timeout` 900 → 300 costs more than it saves

Same shape as the thinking cap: a lever aimed at reclaiming wasted time made the waste worse. The
rationale was sound on its face — the control logged 32 read-timeouts at 900 s each, 14.5% of all
game time producing nothing. Cutting to 300 s makes each one cheaper. It also converts every
slow-but-successful request into a failure:

| | `corvid_rebrand_control` | `l5l6_run` |
|---|---|---|
| `analyzer_timeout` (from `solver.pkl`) | 900.0 | 300.0 |
| analyzer timeouts | 32 | **264** |
| total game-seconds | 198,136 | 198,144 |
| seconds lost to timeouts | 28,800 (14.5%) | **79,200 (40.0%)** |
| acting turns/game | 22.1 | 15.8 |
| prefix cache hit | 36.1% | 25.5% |
| levels | 26 | 18 |

Both runs had an identical budget, so this is purely how it was spent. The turn deficit (553 → 396)
is fully explained by the extra dead time, and the level deficit follows the turns. The cache drop
is downstream too: `tool_agent.analyze` sets `preserve_history = False` in its `RequestException`
handler, so every timeout rolls back the turn's history and forces a re-prefill.

**A timeout is not a budget knob.** It is the point at which you give up on work already paid for.
Lowering it only helps if the requests it kills were never going to return — and at 900 s most of
them were.

## The run is token-bound, so redistributing the budget cannot help — `batching_v1`

`batching_v1` (2026-08-25) enabled `ACTIVE_ARMS = {"batching"}` alone against
`corvid_rebrand_control`. The mechanism moved exactly as designed and the outcome did not:

| | control | batching_v1 |
|---|---|---|
| mean batch% | 65.6 | **75.5** |
| actions / acting turn | 4.10 | **4.45** |
| acting turns | 553 | **478** |
| actions | 2270 | **2126** |
| generated tokens | 2,841,553 | 2,750,800 |
| levels | 26 | 22 |
| mean score | 4.03 | 4.02 |
| dead-action rate | 40.7% | **42.0%** |

`score_run.py` failed 4/4 gates, `dead_action_rate.py` FAIL, `paired_compare.py` NOT PROVEN
(levels P=0.73, final_score P=0.51).

The reason it could not have worked is in `vllm-openai-server.log`, and it is the same in both
runs: **25 concurrent requests, 0 waiting, ~450 tok/s, KV cache 44%, 0 idle samples out of
~795.** The GPU is saturated for the whole 132 minutes. The clock does not buy turns, it buys a
fixed **~2.8M generated tokens**, so `actions = 2.8M / tokens-per-action` — and batching never
touched tokens-per-action (1252 → 1294). It bought +8.5% actions per turn and paid −13.6% turns
for it, because planning a longer sequence costs more thinking per turn.

**Check whether a lever adds to the token budget or only moves it around.** Only two things
raise actions: lowering tokens-per-action, or raising throughput (prefix cache is 36%, so 64%
of every prompt is re-prefilled and prefill competes with generation for the same GPU).

Two findings worth keeping out of the wreckage. `tr87` went **0 → 93 actions**: it had been
burning its entire clock on `analysis_step: 1`, yielding at 60 s without ever emitting an
action, and the "commit a sequence" framing broke the loop. And `tu93` committed a **single
blind 51-action batch** (98% batch, 1 acting turn) and went 12.10 → 0.00 — the prompt's claim
that "a long batch is not a gamble" is false when the world model is wrong, so any future
batching language needs a confidence gate.

## Confounded arms are worse than no arm

`l5l6_run` was pushed believing it differed from `corvid_rebrand_control` only by L5/L6. It differed
by L1 + L3/L4 + `time-budget-line` as well, because those already sat in `rebrand_corvid.py`'s
`PATCHES` and in `build_notebook.py`'s, and only L2 had been neutralised. The run cost a GPU day and
cannot attribute its own result.

**Before pushing an arm, diff the levers, not the intent.** `solver.pkl` and `corvid_setup_env.json`
are in every run output and carry the effective config — compare them against the baseline you plan
to score against, rather than trusting that the tree only contains what you just added.

## The two dead-action instruments disagree

`tools/dead_action_rate.py` reads `intermediate_states.pkl` and compares real frames;
`tools/score_run.py` regexes `"board_changed"` out of the transcripts and dedupes by `action_num`.
On `corvid_rebrand_control` they report **40.7%** and **5.8%** for the same run. The pkl-based one is
the trustworthy one — it is the metric with the r = −0.797 correlation, and the regex has to
distinguish real events from the system prompt, which embeds the same key in every event. Gate on
`dead_action_rate.py`; treat `score_run.py`'s dead-action line as indicative only.

## The community independently reproduces the anti-correlation

Kaggle discussion **732854**, "What are your agents scoring on the 25 public games?" (Reki,
2026-08-04). Competitors volunteered paired local-vs-leaderboard numbers, which is the exact
comparison this file's r = -0.617 is built on -- from six other teams' data:

| who | local 25 | leaderboard |
|---|---:|---:|
| daoviet | 6.8 | 1.19 |
| Nick Pellegrin | 5.0-5.4 | 1.4-1.8 |
| OverfitOracle | 5.0+ | 1.60 |
| Fususu | 3.8 | 0.9-1.8 |
| Scott Le Grand | 3.8 | 0.90 |
| **mikelou1** | **2.8** | **2.40** |
| *us, `corvid_rebrand_control`* | *4.03* | *2.18* |

**Pearson r = -0.445** on their numbers (n=6, ranges at midpoint), against **-0.617** on ours.
Two independent datasets, same sign. The highest local score in the thread (6.8) has nearly the
worst leaderboard (1.19); the lowest local (2.8) has the best (2.40) -- better than our own 2.18.

This is the strongest external evidence we have that gating on offline mean is actively harmful,
and it is worth more than any single result in this file: it is not our measurement error.

Other things the thread settles:

* **Nobody is winning games.** "won games: 0/25 so far" went unchallenged. Our 0/25 is normal.
* **A 5.0+ local harness is not a good harness.** OverfitOracle: "completely redesigned ... the
  harness + model achieving 5.0+ stable on public 25" -> 1.6 on the 110.
* **Game-specific solvers do not transfer.** Scott Le Grand built per-game solvers with a frontier
  model, cleared 7 of 25 and 116/183 levels at ~38% RHAE, and still submits at ~0.9. Exactly why
  the ground-truth replays stay analysis-only.
* Reki's open question -- "has anyone found a small subset of the public games that predicts
  leaderboard performance well?" -- is still unanswered in the thread. Our answer is that no
  subset does, because the statistic is wrong, not the sample: gate on dead-action rate
  (r = -0.797) and use the 252 community games for breadth.

## What a solved game actually looks like, and the one thing the harness never tells the model

Read from ground-truth replays (`jihangli1121/arc-agi-3-replays-v1`, CC BY 4.0) with
`tools/replay_solution.py`. **Analysis only** -- these are the public 25, which the scored rerun
does not play, so nothing game-specific may be shipped. What transfers is the shape.

| game | full solution | cumulative actions to reach level 1, 2, 3 | reachable at our ~88/game |
|---|---|---|---|
| sk48 | 696 actions, 8 levels | 15, 47, 82 | **level 3** |
| tr87 | 317 actions, 6 levels | 37, 67, 106 | **level 2** |
| wa30 | 1564 actions, 9 levels | 125, 183, 442 | level 0 |

**sk48's level 1 takes 15 actions. We spend 45-87 on it and fail.** So for the early levels the
action budget is not the binding constraint -- competence is. sk48 should be reaching level 3
inside the budget we already give it. wa30 is the opposite: level 1 alone needs 125 actions and we
allocate 88, so it is out of reach on budget grounds no matter how well it plays.

That is the split. Early levels are a competence problem; deep levels are a budget problem that no
harness change can reach (a full sweep would need ~21,000 actions against our 2,216).

**The missing capability.** Here is sk48's level 1, rendered through `board_view.track_objects`:

    ACTION1   moved: gx4 at (32,13) moved (+6,+0), Gx8 at (22,13) moved (+12,+0)
    ACTION3   moved: Rx16 at (19,42) moved (+0,-6)
    ACTION4   -> level 1 complete

Different objects move different distances on the same key -- `gx4` by 6, `Gx8` by 12. That is the
rule the game requires you to infer, and it is only visible if you can see objects *move*.

`grep` over the Corvid agent for `moved`, `movement`, `displacement`, `offset`, `track_objects`
returns **zero hits**. The model receives `current_frame.segmentation`, `previous_frame`, a
**boolean** `board_changed`, and the instruction to "compare `previous_frame` to `current_frame`"
itself. To learn sk48's rule it must segment both frames, solve the cross-frame object matching,
and compute per-object offsets -- in Python it writes itself, every turn, inside a 60 s box, while
`xhigh` reasoning eats the budget.

We already have that matcher: `agent/board_view.track_objects`, with the
translation-invariant-hash bug fixed and 23 tests behind it. Corvid does not have even the buggy
version. Computing it costs zero LLM tokens and replaces work the model currently has to do for
itself before it can begin reasoning.

## Both ways of buying actions have now failed — `mtpspec_v1` and `reasoning_low_v1`

There are only two ways to get more actions out of a fixed clock: raise throughput, or lower
tokens per action. Both have now been run, both moved their mechanism exactly as designed, and
both lost levels.

| | `noveltygate_v1` | `mtpspec_v1` | `reasoning_low_v1` |
|---|---|---|---|
| lever | (baseline) | MTP speculative decoding | `reasoning_effort=low` |
| decode tok/s | 434.7 | **550.1** (+27%) | 334.4 |
| tokens / action | 1314 | 1674 | **647** (-51%) |
| **actions** | 2216 | 2191 | **4114** (+88%) |
| **levels** | **27** | 26 | **22** |
| level-ups / 100 actions | **1.22** | 1.19 | **0.53** |
| dead-action rate | **33.7%** | 35.2% | **48.8%** |
| mean / median RHAE | 4.34 / **2.78** | 5.14 / 2.38 | 3.42 / **0.79** |

`mtpspec_v1` raised throughput 27% and got no extra actions, because a turn is time-boxed by
`LOCAL_ANALYZER_YIELD_SECONDS=60` and the model spent the headroom thinking.
`reasoning_low_v1` then cut the thinking and got the actions -- 88% more of them -- and **each
one was worth less than half as much**. Half of them are dead.

**So action count is not the binding constraint; action quality is, and quality is bought with
reasoning tokens.** Qwen3.8-27B's `xhigh` default reads as pathological overthinking in an
interactive chat review, and on this benchmark it is load-bearing. The baseline was already at
the better setting.

Note `medium` remains untested, so this shows `low < xhigh`, not that `xhigh` is optimal.

One prediction did land: **wa30 went 0 -> 470 actions and scored 2.22**, its first non-zero ever.
The analysis paralysis was real and cutting reasoning fixed it. It just cost more elsewhere than
it bought there -- `ar25` 11.91 -> 0.79, `vc33` 18.50 -> 8.35, `cd82` 4.76 -> 0.00 on 310 actions
against 97.

**What this rules out.** Every remaining "give the model more room" idea is now suspect: more
throughput does nothing, more actions makes things worse, and the two failed arms before these
(`batching`, `output-cap`) were the same shape. The evidence points at making each action count
rather than at making more of them.

## The stuck games are not stuck on mechanics — they are stuck on the goal

Three tools were written to find out why nine games scored zero, and the answer is none of the
obvious ones. `tools/why_we_stop.py`, `tools/stuck_profile.py`, `tools/modality_check.py`,
`tools/persistent_zeros.py`.

**It is not a modality problem.** Scoring games average 51% `ACTION6` over 18 distinct click
spots; zero-scoring games average 15% over 6, and four of them (m0r0, ka59, tr87, g50t) never
clicked once. That looks damning until you notice `re86` scores 18.31 with zero clicks — some
games really are directional.

**It is not a controls problem.** Pairing every action with the frame it produced, the share that
actually moved the interior board is **77.6% in zero-scoring games and 77.8% in scoring ones**.
`tr87` was 100% effective on every action kind it used and scored 0. These agents can drive.

**It is not an exploration-efficiency problem, and this is the one that matters:**

| game | actions | distinct states | dead% | levels | score |
|---|---|---|---|---|---|
| sk48 | 45 | 40 | **13.3%** | 0 | **0.00** |
| tr87 | 84 | 63 | 26.2% | 0 | **0.00** |
| vc33 | 74 | 38 | **50.0%** | 3 | **17.23** |
| sb26 | 118 | 116 | 2.5% | 2 | 8.33 |

`sk48` explores more efficiently than almost every game that scores, and scores nothing. `vc33`
wastes half its actions and clears three levels. **Pooled dead-action rate predicts the
leaderboard across runs; it does not predict success within a run.** Do not use it to pick which
game to work on.

What is left is goal inference. The prompt already says "solve the entire game by clearing every
level" and asks for a model of "what the goal likely is" — the framing is there. The agent moves
the board competently and never satisfies a win condition it cannot see.

**The hard part: a game we have never completed a level in emits no reward signal at all.** AVO
induces a goal from the board immediately before a winning action (`agent/avo/goals.py`), which
needs one completion to bootstrap. For sk48, tr87 and wa30 there has never been one.

**Where the value actually is.** Across control, `noveltygate_v1` and `mtpspec_v1`, only three
games never score, while eleven flip in and out. Best-of-3 per game is mean 7.64 against 5.14 for
the best single run:

  * consistency on the eleven flippy games: **+2.49 mean**
  * cracking all three standing zeros to a typical scoring level: **+0.57 mean**

The flips are action-driven — `ar25` cleared 4 levels on 295 actions and 1 level on 95. So the
tractable work and the hard work point in opposite directions, and the tractable work is worth
roughly four times more.

## Throughput was never the constraint — `mtpspec_v1`

Qwen3.8-27B carries an in-checkpoint MTP draft head, so speculative decoding cost one serving
flag and no dataset. It worked, and it bought nothing.

| | `noveltygate_v1` | `mtpspec_v1` |
|---|---|---|
| decode tok/s | 434.7 | **550.1** (+27%) |
| p90 decode | 592.5 | 840.1 |
| MTP acceptance length | — | **3.0-3.4** of 4 |
| generated tokens | 2.91M | **3.67M** (+26%) |
| **actions** | 2216 | **2191** (flat) |
| **tokens / action** | 1314 | **1674** (+27%) |
| dead-action rate | **33.7%** | 35.2% (FAIL) |
| levels | 27 | 26 |
| games scoring > 0 | 18/25 | 16/25 |
| median RHAE | 2.78 | 2.38 |
| mean RHAE | 4.34 | 5.14 |

**Read that mean and then ignore it.** It is the only number that improved; median, games>0,
levels and the gate metric all moved the other way, which is the signature of one or two outlier
games carrying the mean — the `ft09` pattern this file already warns about. Offline mean is
anti-correlated with the leaderboard at r = -0.617, so "mean up, everything robust down" is the
shape of a regression, not a win.

**The mechanism, and why it matters more than the result.** Decode rose 27% and tokens/action rose
27%. Those are the same number, and actions did not move. This falsifies the model the last three
arms were reasoned from:

    actions = generated_tokens / tokens_per_action      # raise the numerator -> more actions

The numerator rose 26% and actions fell 1%. The reason is `LOCAL_ANALYZER_YIELD_SECONDS=60`: a
turn is repeated analyzer calls that yield every 60 s until one finally emits an action, so a turn
is **time-boxed, not token-boxed**. Faster generation does not reach an action sooner; it fills
the same 60 s window with more reasoning. Prefill nearly doubled too (2289 -> 4282 tok/s) and KV
usage went 44% -> 80%, both from verifying draft tokens.

So the GPU was never the binding constraint. **The model spends whatever throughput it is given on
thinking**, which is exactly what `xhigh` reasoning effort is documented to do -- Qwen's own
default, and the one thing our stack never sets. That makes `reasoning_effort` the next lever, now
on evidence rather than on the recipe page.

Same trap as `output-cap`, which capped a completion and got more calls per action instead.
Squeezing a balloon.

## The first arm that passed — `noveltygate_v1`, and how its firing was proved

Four arms had shipped before this one and none moved the gate metric: `batching` (-6% actions),
`output-cap` (null), `context-window` (-42%), `memory-supervisor` (confounded). All four
redistributed a fixed ~2.8M token budget. `novelty-gate` is the first that removes *wasted
actions* instead, and the first calibrated offline before it was written.

| | `corvid_rebrand_control` | `noveltygate_v1` |
|---|---|---|
| **dead-action rate** | 40.7% | **33.7%** (PASS, −7.0 pp) |
| mean RHAE | 4.03 | 4.34 |
| median RHAE | 2.22 | 2.78 |
| levels | 26 | 27 |
| games scoring > 0 | 16/25 | 18/25 |
| actions | 2270 | 2216 |
| generated tokens | 2.84M | 2.91M |
| tokens / action | 1252 | 1314 |
| prefix cache (final) | 36.1% | 34.1% |

**Read the dead-action rate, not the score.** +0.31 mean RHAE sits well inside the null CI
([−3.47, +1.88] on a pair that differed only by a rename), so it is not evidence of anything.
The pooled dead-action rate is the metric with r = −0.797, and it is the one that moved. Note the
paired *per-game* delta is only −0.2 pp with sd 20.0 pp (better in 15/25): the pooled improvement
is action-weighted, which is exactly why `dead_action_rate.py` gates on the pool.

**How the firing was proved, because the obvious check fails.** `stop_reason` never reaches the
kernel log — `grep` finds zero occurrences of `stop_reason`, `stopped_early`, `level_completed`
*or* `game_over`, so "0 hits for `revisited_state`" means the log does not carry the field, not
that the gate was silent. The evidence is in `artifacts/<game>_p0_events.jsonl`, which records
`batch_index` and `batch_size` per action: a firing is a batch that ends below its declared size
with no terminal flag set. In ar25 there were three, at actions 45 (17/20), 110 (12/23) and 261
(38/41) — and cross-referencing `intermediate_states.pkl`, **every one landed at a dead-streak of
exactly 9**, which is `_NOVELTY_PATIENCE + 1`, the firing condition. Three independent hits on the
exact boundary is not coincidence.

If a future arm needs this check, `stop_reason` is worth plumbing into the event record first —
it would have turned an afternoon of inference into one grep.

## A capped run cannot test an arm — `noveltygate_probe_v11`

`kaggle kernels push` always starts a Save & Run, and Kaggle wants that run to complete before
the version can be submitted. The full schedule needs ~2.5 h against a 1 h weekly GPU quota, so
the notebook's wall-clock guard now caps **interactive runs only**
(`CORVID_INTERACTIVE_BUDGET_S`, default 1500 s). `TRUE_SUBMISSION` keeps `target.max_runtime_s`
untouched, and `_local_validate.py` asserts that the cap cannot reach a scored rerun.

It worked — the run completed, 25/25 games played, no functional errors (the 48 "analyzer request
failed" lines all fall in a 51 s window at the 529 s deadline, with the read timeout dynamically
shortened to 69.7 s: in-flight requests cut at the wall, not faults). But:

| | `corvid_rebrand_control` | `noveltygate_probe_v11` |
|---|---|---|
| actions | 2270 | 194 |
| actions / game | 90.8 | **7.8** |
| longest dead run | **126** | **5** |
| halts at patience 8 | 43 | **0** |

`novelty-gate` needs 9 consecutive dead actions. The longest streak the run produced was 5, so
the gate was **arithmetically incapable of firing** — confirmed twice, by 0 occurrences of
`revisited_state` in the log and by replaying the run's own frames through
`tools/calibrate_prediction_gate.py`.

**Two numbers look much better and both are artifacts. Do not bank either.**

*Dead-action rate 40.7% → 27.3%.* The gate never fired, so it cannot be the cause. The
composition gives it away: 86.8% of this run's dead actions "changed nothing" versus the
control's 41.7%. Short games are dominated by early ineffective actions; long games accumulate
*revisits*. A different regime, not an improvement.

*Prefix cache 36.1% → 65-75%,* sustained through the busy phase at 25 concurrent requests, not
just the tail. Also an artifact — histories never grew long enough to trigger trimming.

That second one is still the run's one durable finding, because it **measures** what the tree had
only inferred: with no trimming the cache sits near 71%, so the control's 36.1% is the measured
price of `_drop_oldest_history_block` evicting from the front. GPU KV usage climbing 10% → 29%
across the run is the histories growing. Note this does *not* license raising the context window
to avoid trimming — `ctxwindow_v1` did exactly that and lost 42% of its actions.

**The general lesson:** a run shortened to fit a quota validates the pipeline and nothing else.
Before reading any arm off a capped run, check that the run was long enough for the arm's
trigger condition to occur at all.

## Interpreting them

Do **not** gate on offline mean: across these runs it is *anti*-correlated with the LB
(r = −0.617), because `ft09` alone carries 74–91% of its variance. Gate on pooled dead-action rate
(r = −0.797, permutation p = 0.019), and report the trimmed mean — dropping
`ft09 vc33 ar25 re86` cuts run-to-run sd from 0.773 to 0.216.

Also remember these are all the **public 25** games, which are not the eval set: the scored rerun
plays 110 unseen private games, and the public 25 are saturated (all 25 beatable by
non-intelligent strategies; 18 win via an `ACTION6(0,0)` engine bypass).
