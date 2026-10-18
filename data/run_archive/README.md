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

| `sheetu12b_ours_0926` | **4.55** | 9.05 | **41** | 2445 | 34.6% | **Our best draw ever -- and a byte-identical fork.** `nancyadhiambo/taaf-flashnext-sheetu12b-0922` = Scott Le Grand's public notebook (cell sources diff to nothing). 2 h validation cap, not 2.2 h. Level-ups/100 **1.68** vs `nvfp4_stock`'s 1.16. Kernel log came back 0 bytes. See "sheetu12b" below |
| `sheetu12b_scott_0922` | 5.19 | 10.02 | **43** | 2453 | **24.7%** | Scott's own run of the same notebook (public output, archived 2026-09-27). Lowest dead rate in this archive; level-ups/100 **1.75**. 4.55 vs 5.19 on identical code is the noise floor again |

**No artifacts exist for the 1.28 or 1.48 submissions.** The 1.48 came from the fork kernel, whose
last session was the scored rerun itself — `kaggle kernels output` returns 404 for it. Old kernel
versions are unrecoverable via the API (`kernels pull <k>/<version>` 403s even on public kernels;
`kernels output` silently ignores the version and returns the latest run). Its only offline
validation was a 6-game probe that scored 0.00 on every game.

## Csaky's arena, tested item by item -- 2026-10-10 (the user: "we need to test everything here")

What `richardcsaky/arc-agi-3-milestone-2-submission` (LB 20.00) contains, and how each item was tested.

**Adaptive thinking.** Tested 10-08 as `brief`: FAILED, the nudge did not shorten thinking. His per-request effort
switch breaks the prefix cache on this template.

**Checked plans / executable models.** Tested 10-08 as `checkplan`: FAILED, used in 1 of 50 game-runs. His own
notes say these "never engaged" with local models.

**Gittins scheduler with the abandon option.** Replayed free (`scheduler_replay.py --abandon`, 120 sims, 5-fold by
game), paired against our shipped index:

| | 50 in flight | 100 in flight |
|---|---|---|
| abandon-option index | **-0.30** score, -0.7 levels | **-0.21** |
| abandon + own pace | -2.45 | -2.65 |
| abandon-option index, costs x1.5 | -0.43 | -- |
| abandon-option index, costs x2 | -1.22 | -- |

It wins about a third of paired sims, so it does not beat our index, which itself did not show on the LB. Closed.

**GPTQ-ARC expert overlay** (`richardcsaky/arc-expert-gptq-arc-v1`).
- File-compatible: its 192 shards have the same names and byte sizes as keith's RadixArk NVFP4 checkpoint
  (`layer-000LL-experts-XXXX-YYYY.safetensors`), and Pennyroyal's `qwen4_exp` loads FP8 PLE.
- Not testable fairly on our stack. The NVFP4 main model is ~68 GB of experts plus ~16 GB of dense layers on the
  GPU, which leaves a KV pool of ~105K tokens. That is what the sheetu12b vLLM log showed; FP8 KV might double it,
  against our 1.01 M.
- `longhist` showed a full pool collapses prefix reuse. Csaky needed his own int4 KV, int8 dense kernels and 12.5%
  pruning to make NVFP4 serve, and that stack is the notebook that scored 20.
- Porting GPTQ-ARC to our W4A16 format would mean a calibration capture plus GPTQ over 48 x 512 experts:
  multi-day work with an unproven payoff (weight error 12.3% -> 9.3%, not levels).

**Expert pruning (12.5%).** It only pays as freed KV, and freed KV buys little here: longhist was +1.5 levels at
equal tokens, and running streams already average 8.6 of 10. rellik13 found 25% pruning hurt. Not run.

**Cross-game notes.** Built as lever `notes` (below), the one item left that fits our stack.

**Not applicable:** his vLLM kernels, n-gram speculation, the draft-head fine-tune (needs training), and the model
screen (it confirms Flash-Next).

## Lever `notes` -- pre-registered 2026-10-10, before any push

**What.** `levers/solved_levels.py`, `ARC3_CROSS_GAME_NOTES`, needs solvedmem.
- The level-up ask adds one 'General lesson:' line that would help on a DIFFERENT game.
- Lessons join a notebook shared by the process's games: 12 at most, deduplicated.
- Each game's pin, spliced in at evictions only (cache-safe), carries the OTHER games' lessons.
- Lessons from the same game code are excluded, so the 4 passes of one game cannot inform each other; the scored
  rerun plays each game once.
- The rule reader now stops at a 'General lesson:' line; the validator caught the rule swallowing it.

**Profile `rerun4`** (new): 4 passes, 100 game-runs in flight, 484 min each, ~8.3 h. That is Franzen's own live v3
setting and the closest to the rerun's ~110. Two passes of one notebook differed by 12 levels, so 2-pass runs cannot
resolve +3-5 levels.

**Reference.** `franzen_own_v3_4pass`: 104.2 levels per pass, 46.49. The 32-pass pool: 104.8. solvedmem and
truthfix are neutral.

**Read, in order:**
1. *Health.* Prefix reuse >= 92% and all 100 game-runs play.
2. *Mechanism.* Lessons recorded >= 20 (`lessons_added` in the per-game `_solved_levels.json` stats), and a lessons
   block in the system prompt of >= 25 of 100 game-runs (transcripts).
3. *Outcome.* Levels per pass over 4 passes:
   - **KEEP at >= 109** (about 2 se at sd ~5 per pass);
   - **DROP at <= 105**;
   - in between, not established.

   Equal-token levels are reported alongside.

**RESULT (`franzen_solvedmem_truth_notes_rerun4_v1`, 2026-10-10): NOT ESTABLISHED, leaning positive.**

| | notes | reference `franzen_own_v3_4pass` |
|---|---|---|
| levels per pass | **113 / 104 / 106 / 111 (108.4)** | 102 / 106 / 104 / 105 (104.2) |
| score per pass | 54.1 / 47.7 / 49.7 / 52.7 (51.08) | 45.8 / 45.6 / 47.5 / 47.1 (46.49) |
| levels per pass at equal tokens per game | 77.2 | 75.2 |
| generated tokens | 17.56 M | 17.50 M |
| prefix reuse / decode tok/s | 93.4% / 670 | 93.5% / 668 |
| full wins | 35 of 100 game-runs | -- |

(Passes are grouped by each game's game-run order.)

1. Health passed: all 100 game-runs played and cache reuse was unchanged.
2. Mechanism: `lessons_added` reached 468, and pins fired in 98 of 100 game-runs. The lessons block was checked
   in g50t's transcripts only, and its 12 lessons were general and sensible. The full transcript count is not done.
3. Outcome: 108.4 sits in the 105-109 band, about 1.9 se. At equal tokens it is only +2.0.
4. The movement against the 22-run Franzen pool is concentrated in a few games:
   - gains: m0r0 +1.9 levels, wa30 +1.3, dc22 and ka59 +1.0;
   - losses: tn36 -2.0, and g50t 0 in all 4 passes (pool P(0) = 0.41).
   Gainers got more tokens than in the reference (m0r0 259k vs 182k, wa30 208k vs 141k), and losers fewer (g50t 96k
   vs 162k). Franzen's gate feeds games that progress, which amplifies early luck either way. g50t starved; its
   lessons did not mislead it.

## Arm `solvedmem-truth-sched-notes` -- pre-registered 2026-10-10, before any push

**What.** schedidx + notes on solvedmem + truthfix: the shipping candidate. The levers hook different classes:
schedidx replaces `_PriorityGate._snapshot_priority`, and notes rides solvedmem's trimmer and prompt hooks. The built
notebook differs from `solvedmem-truth-notes-rerun4` by one line, `'ARC3_PRIORITY_INDEX': '1'`. It validated PASS in
the rerun4 and submit profiles, and the push dry run passed.

**Why one combined run.** Few 8.3 h runs remain before Nov 2, so we test the notebook we would ship, not notes alone
again. schedidx is the one confirmed win (+4.0 score over 6 passes).

**Run.** `nancyadhiambo/franzen-solvedmem-truth-sched-notes-rerun4` v1: 4 passes, 100 in flight, 484 min. It was
pushed 2026-10-10 ~20:45 UTC and started although the GPU quota read 30,107 of 21,600 s used. The quota did not gate
the start.

**Read, in order:**
1. *Health.* Prefix reuse >= 92%, and all 100 game-runs play.
2. *Mechanism.*
   - The priority index is installed, with 0 fallbacks in its log line.
   - `lessons_added` >= 20, and pins fire in >= 90 of 100 game-runs.
3. *Outcome, on score.* schedidx moves tokens to short games, so levels can stay flat while score rises. Compare
   against `franzen_own_v3_4pass` (46.49); per-pass score sd is ~3-4, so the se of a 4-pass difference is ~2.5:
   - **KEEP as a final-pick candidate at >= 52.0**;
   - **DROP at <= 49.0**;
   - in between, not established.
   - Against notes alone (51.08): the levers add only at >= 54.0.
   - Levels per pass and equal-token levels are reported alongside.

**RESULT (`franzen_solvedmem_truth_sched_notes_rerun4_v1`, 2026-10-11): KEEP. It is our best 4-pass run. The levers
are not shown to add up.** The highest single number is still schedidx v1's 53.84 over 2 passes at 50 in flight, but
its byte-identical repeat drew 50.20.

| | sched+notes | notes | Franzen `franzen_own_v3_4pass` |
|---|---|---|---|
| score per pass | **54.2 / 56.1 / 51.1 / 50.0 (52.86)** | 51.08 | 46.49 |
| levels per pass | 115 / 117 / 106 / 109 (111.8) | 108.5 | 104.2 |
| full wins | 38 of 100 | 35 | 33 |
| levels at equal tokens per game | vs Franzen 76.5 vs 75.8 (+0.8); vs notes 76.0 vs 75.8 (+0.2) | | |
| generated tokens | 17.31 M | 17.56 M | 17.50 M |
| prefix reuse / decode tok/s | 93.75% / 658 | 93.4% / 670 | 93.5% / 668 |

(Passes are grouped by each game's game-run order.)

1. Health passed: all 100 game-runs played.
2. Mechanism passed.
   - priority index: 25,500 priced, 0 fell back.
   - lessons_added: max 468, median 340. Pins fired in 97 of 100 game-runs.
3. Outcome: 52.86 >= 52.0 is KEEP, at +6.4 over Franzen. Against notes alone it is +1.8, below the 54.0 additivity line.
4. The gain is allocation, not cheaper levels. Equal-token levels are flat (+0.8). Tokens moved from long games to short
   ones, exactly schedidx's design:
   - su15 108k vs 238k, wa30 61k vs 208k, bp35 58k vs 156k, tu93 238k vs 319k;
   - m0r0 280k, re86 331k, g50t 191k vs 96k (notes run).
   Short games banked: m0r0 6/6/6/6, vc33 7/7/7/7, tr87 and r11l 6 in every pass. g50t (2.25) and tn36 (5.25)
   recovered from their starvation in the notes run. Long games paid: su15 2.0 vs 4.25, wa30 1.0 vs 3.0 (notes run).

**The LB disagrees, weakly.**
- schedidx's two draws are 25.70 and 28.19, mean 26.95.
- The 8 other Franzen-era draws are 27.94, 30.17, 26.87, 28.86, 31.83, 27.58 (unlabelled), 31.87 and 30.04. Their
  mean is 29.40, sd 1.9.
- That is -2.45, about -1.6 se on our own draws' sd, or -0.8 se on the field's 3.93.
- Offline, schedidx won every comparison (6 passes +4.0, now +6.4). Whether it transfers to the hidden 110 is the
  open question; the index table is priced from public-25 level costs.
- notes alone drew 30.04 (10-10): inside the band, as expected.
- **Submitted 2026-10-11, at the user's request:** `franzen-solvedmem-truth-sched-notes-rerun4` v1, ref 57086790,
  the third LB draw of schedidx. If it lands below ~28 again, hedge the final picks with one non-schedidx notebook
  (notes).
- **It drew 28.43** (read 10-12). schedidx's three draws: 25.70, 28.19, 28.43, mean 27.44, against 29.40 for the
  eight others. That is -1.96: about -1.5 se on our own draws' sd 1.9, or -0.7 se on the field's 3.93. The ~28
  trigger was not hit, but the gap holds. Hedge the two final picks anyway: sched+notes (best offline) plus one
  non-schedidx notebook, selected by hand (Kaggle's auto-pick would take 31.87 and 31.83).

## Arm `sched-notes-rawhist-richmem` -- pre-registered 2026-10-11, before any push

**What.** Two levers on the shipping candidate, sched+notes. The arm names drop "solvedmem-truth-" (always on from
here) so the rerun4 slug stays within Kaggle's 50-char title.
- `rawhist` (`levers/raw_history.py`, `ARC3_RAW_HISTORY`). History keeps the model's own reply text, not the
  harness's normalized copy (think tags out, blank lines dropped, ends stripped). It ports history.py from the user's
  `amosokello451/franzen-history-screen` (archived in `data/run_traces/history_screen_amos_v1`). Its one 35-min
  pair measured the mechanism (prefix reuse 93.0 -> 95.1%, uncached prefill -30%, ~1,100 tokens per turn) and drew
  52 vs 42 levels (paired t ~1.8): not established.
- `richmem` (`levers/solved_levels.py`, `ARC3_MEMORY_EMPHASIS`): the user's "more emphasis on the memory". In
  sched+notes, 163 of 398 captured rules (41%) were cut at 600 chars mid-sentence, and the cut fell in the plan that
  won. A rule now keeps its following lines and up to 1,500 chars. The level-up ask is the screen's memory.py one:
  objective and controls, the method that won, when it applies to a new layout, observed exceptions, observations
  apart from guesses. Descriptive only: after a cut rule the next level was cleared 70% of the time, after a whole
  one 82%, but long rules come from harder levels.
- Built and validated PASS in the rerun4 profile: `sched-notes-rawhist-richmem` (both) and `sched-notes-rawhist`
  (rawhist alone, for attribution if the pair wins). The push dry run passed.

**Why both in one run.** As for sched+notes: few 8.3 h runs remain before Nov 2, so we test the notebook we would
ship. rawhist claims cheaper levels (the screen used 19% fewer tokens per action), which no lever has shown yet.

**Run.** `nancyadhiambo/franzen-sched-notes-rawhist-richmem-rerun4` v1, pushed by the user 2026-10-11 and RUNNING at
once, although the GPU quota read 60,303 of 21,600 s used (refresh 10-17). Save & Run only, not submitted.

**Read, in order:**
1. *Health.* All 100 game-runs play. Prefix reuse >= 94.5% (sched+notes 93.75%; the screen moved +2.1 pp). If reuse
   is up less than 0.75 pp, rawhist did not fire as it did in the screen.
2. *Mechanism.*
   - The "raw-history:" log line shows fields restored and 0 errors.
   - `rules_at_cap` is <= 10% of `rules_captured` (it was 41% at 600), and rules are captured for >= 90% of
     recorded levels (it was 97%).
   - As before: 0 priority-index fallbacks, `lessons_added` >= 20, pins in >= 90 of 100 game-runs.
3. *Outcome, on score, against sched+notes (52.86).* Per-pass sd is ~3-4, so the se of a 4-pass difference is ~2.5:
   - **KEEP as the shipping candidate at >= 55.5**;
   - **DROP at <= 50.5**;
   - in between, not established, and sched+notes stays the candidate.
   - Levels per pass, tokens per action, and equal-token levels against sched+notes (`equal_tokens.py`) are reported
     alongside. rawhist's claim is cheaper levels, so equal-token levels should rise by >= 2. If score rises and they
     do not, the gain is allocation luck.

**RESULT (`franzen_sched_notes_rawhist_richmem_rerun4_v1`, COMPLETE 2026-10-11 21:24, 8h11m): DROP.**

| | richmem arm | sched+notes |
|---|---|---|
| score (per pass) | **50.36** (54.28 / 43.56 / 49.10 / 54.51) | 52.86 |
| levels per pass | 106.8 | 111.8 |
| levels at equal tokens | 73.5 | 77.5 (**-4.0**) |
| prefix reuse | 94.31% | 93.75% |
| decode tok/s | 691 | 658 |
| rules captured / at cap | 362 of 390 (93%) / **0** | 398 of 409 / 41% at 600 |
| median rule | 858 chars | 578 |
| pinned block, median | 9,091 chars | 8,715 |

1. *Health.* 100 of 100 played.
   - Reuse rose only +0.56 pp, against the screen's +2.1, which misses the 94.5% bar.
   - rawhist's own counter lines never printed: it logged at info, which this run's logger drops. That is fixed to
     warning, so a rawhist-alone run would show its restores.
2. *Mechanism.* richmem fired as designed: no rule cut, and longer rules.
   - lessons_added 433;
   - pins in 100 of 100 game-runs;
   - 0 lever errors;
   - 0 priority-index fallbacks (26,500 priced).
3. *Outcome.* 50.36 <= 50.5 (the DROP line), and -4.0 levels at equal tokens. So the levels are dearer, not just
   unluckier. rawhist and richmem are confounded in this run. The likelier cost is richmem's longer level-up reply
   and rules, while rawhist bought ~5% more decode throughput. `sched-notes-rawhist` (rawhist alone) is built but
   not run.

sched+notes stays the shipping candidate, so lever `seednotes` goes on it (`sched-notes-seed`).

**The user's confirmation run (2026-10-12): mechanism confirmed, outcome not.** `amosokello451/franzen-history-confirmation`
(archived in `data/run_traces/history_confirmation_amos_v1`) re-ran the screen's change on the solvedmem base (no
schedidx, no notes).
- Four sequential 110-minute trials of the public 25, 25 in flight on 10 streams: control-29, candidate-29,
  candidate-43, control-43 (ABBA, two sampling seeds).
- The candidate keeps the model's raw reply text when normalization changed only whitespace.
- All four trials were valid: 0 inference failures, 0 recovery checkpoints.

| | control (29 / 43) | candidate (29 / 43) |
|---|---|---|
| score | 43.39 / 48.09 (mean 45.74) | 49.16 / 45.90 (mean 47.53) |
| levels | 97 / 108 | 107 / 101 |
| generated tokens | 3.99M / 3.96M | 4.28M / 4.25M (**+7.2%**) |
| prefix reuse (serve.log by trial window) | 93.65 / 93.45% | 94.37 / 94.47% (+0.9 pp) |
| uncached prefill | 9.92M / 9.41M | 8.11M / 7.59M (-19%) |
| decode tok/s | 677 / 686 | 708 / 700 (+4.5%) |

- *The mechanism holds.* The cache misses less, so the GPU spends less time re-reading history and generates ~7%
  more tokens in the same time.
- *The outcome is noise.* The two seeds disagree in sign: +5.76 / +10 levels, then -2.19 / -7 levels. Pooled per game
  (50 pairs): levels +0.06 (t 0.2), score +1.79 (se 4.6, t 0.4). At equal tokens the seeds read +4 and -14 levels.
- The screen's 42 -> 52 levels was a lucky pair. +7% tokens is worth ~0.3-0.7 score by `forward_yield.py`, which no run
  we can afford resolves. rawhist is safe and slightly positive in expectation, but not a reason to change the final
  picks.

## Scheduler table refit on the runs since 10-05 -- NOT ADOPTED, 2026-10-11 (no GPU)

**Question.** schedidx's table was fitted on 9 passes (`level_costs.RUNS`). Since then, 14 more passes logged level
costs (`level_costs.NEW_RUNS`: sched v1/v2, the assay run, notes rerun4, sched+notes rerun4). Left out:
- plan (brief changed tokens per turn);
- longhist (its context changed);
- the 25-min truth run.

Does a table fitted on all 23 passes allocate better? This was the user's "add more data to the inputs", tested on
the one lever that ever won.

**Method.** `level_costs.py --with-new --out ...`, then `scheduler_replay.py ... --refit`.
- Both indexes are 5-fold by game, so they differ only in the data behind them.
- 200 paired simulations per cell, run in two worlds: every run, and the shipping config's own rerun4 passes. In the
  second world the old data is fully out of sample.

**Result: the refit is worse everywhere.** Score of the refit minus the shipped data:

| world | in flight | refit vs shipped | at costs x2 | Franzen's gate vs shipped |
|---|---|---|---|---|
| every run | 50 | -1.08 (se 0.08) | -0.50 (0.11) | -2.17 |
| every run | 100 | -1.27 (0.07) | -0.83 (0.08) | -2.04 |
| shipping config | 50 | -0.80 (0.08) | -0.94 (0.12) | -1.80 |
| shipping config | 100 | -1.37 (0.06) | -1.46 (0.09) | -2.09 |

- Levels drop by 1.8-2.9 per pass too.
- The index is a heuristic (best score per token over a few horizons), not the optimal policy, so better cost
  estimates need not allocate better. The shipped table stays, and the validator still pins it to `RUNS`.
- `NEW_RUNS` and `--refit` stay in the code for the next look.

## Lever `seednotes` -- pre-registered 2026-10-11, before any push

**What.** The user asked to add datasets to the inputs. Every public 28-34 notebook attaches exactly Franzen's four
inputs, the same as ours. A dataset can only reach this model as prompt text, a table, or a different model:
- no stronger model fits;
- the table refit lost (above).

That leaves prompt text, and the notes lever already makes the model write general lessons.
- `harvest_lessons.py` pulled the 'General lesson:' lines out of all 200 request logs of the two notes rerun4 runs:
  981 rows, 809 distinct.
- `seed_lessons.py` keeps the lessons that several different games taught.
  - A lesson's support is the number of game codes with a similar lesson (TF-IDF cosine >= 0.20, read off the pairs).
  - Candidates must be whole (under the 240-char cut) and must have reached the visible reply.
  - They are ranked by support, and a seed must differ from every seed above it (cosine < 0.10).
  - The result is 12 seeds with support 3-6, e.g. "An animated action that leaves the board unchanged is not
    necessarily a no-op -- read the animation timeline".
- They ship as the private dataset `nancyadhiambo/arc3-seed-lessons` (folder `kaggle_submission_franzen/seed_lessons/`),
  mounted at `/kaggle/input/datasets/...` and named by `ARC3_SEED_NOTES_DIR`.
- The lever (in `levers/solved_levels.py`, needs notes) shows the first 6 seeds a game may see.
  - They go into the system prompt at the game's first request, when there is no prefix to lose yet. They stay in the
    pin, ahead of the in-run lessons.
  - A seed is never shown to a game code that supports it. On the public 25, every game still sees >= 6 (re86
    exactly 6); the scored rerun's games see the top 6.
  - With the dataset missing, the lever stays inert and says why in `last_error`.
- Arms: `sched-notes-seed` (on sched+notes) and `sched-notes-rawhist-richmem-seed` (on the richmem arm). Both validated
  PASS in the rerun4 profile. The validator mounts the local folder where Kaggle would, and drives real agents through
  a first request, a next turn and an eviction.

**Why it might help when text nudges have not.** Today a game sees no lesson before its first eviction, ~50K
generated tokens in, which is about a level 1. The pin is spliced in only at evictions, and in-run notes start empty.
With the lever, the first request carries the seeds, plus whatever in-run lessons other games have written by then.
These are the model's own words, from games it cleared, and they are not instructions.

**Why it may not.**
- In-run notes gave +2.0 levels at equal tokens, which we never established.
- Lessons cannot change what a level costs once the model has found the mechanic (`why-levers-fail`).
- On the public 25, the seeds come from the other 24 public games, which share mechanic families. So an offline
  gain overstates what transfers to the hidden set.

**Run (needs the user's OK).**
1. Upload the dataset (private), then check that the uploaded `seed_lessons.json` is byte-identical to the local one.
2. Push one rerun4 arm on whichever base the richmem run keeps. The richmem run read DROP (above), so the arm is
   **`sched-notes-seed`, against B = 52.86**.

The push script probes the dataset, so a missing upload stops it before the GPU starts.

**Done 2026-10-11, at the user's OK:**
- Dataset `nancyadhiambo/arc3-seed-lessons` created (private). The downloaded `seed_lessons.json` is byte-identical
  to the local one (sha256 E08A29D4...).
- `nancyadhiambo/franzen-sched-notes-seed-rerun4` v1 pushed and RUNNING. The pulled metadata shows the dataset
  attached.
- Save & Run only, not submitted.

**Read, in order:**
1. *Health.* All 100 game-runs play, and prefix reuse is no worse than the base's -0.5 pp.
2. *Mechanism.*
   - `seeds_loaded` = 12 and `seed_starts` >= 95 (one per game-run) in the `_solved_levels.json` stats;
   - 0 lever errors;
   - pins as in the base run.
3. *Outcome, on score, against the base's own rerun4 score B* (52.86 for sched+notes). The se of a 4-pass
   difference is ~2.5:
   - **KEEP at >= B + 2.6**;
   - **DROP at <= B - 2.4**;
   - in between, not established, and the base stays the candidate.
   - Equal-token levels against the base are reported alongside.
   - Per game: the claim is earlier first-level clears, so time to level 1 (`level_curve.py`) should fall.

**RESULT (`franzen_sched_notes_seed_rerun4_v1`, COMPLETE 2026-10-12 06:58, 8h11m): NOT ESTABLISHED, and its one
specific prediction failed. Do not ship it; sched+notes stays the candidate.**

| | seed arm | sched+notes |
|---|---|---|
| score (per pass) | **51.10** (58.81 / 49.95 / 47.94 / 47.68, sd 5.2) | 52.86 (54.24 / 56.14 / 51.09 / 49.98) |
| levels per pass | 106.8 (119 / 102 / 105 / 101) | 111.8 |
| levels at equal tokens | 72.5 | 76.2 (**-3.8**) |
| level 1 cleared | 90 of 100 | 96 of 100 (notes alone: 91) |
| tokens to level 1 | median 18.6K; faster on 12 of 25 games, geo-mean x1.08 | median 17.3K |
| prefix reuse / decode tok/s | 93.5% / 649 | 93.75% / 658 |
| generated tokens | 17.14M | 17.31M |

1. *Health.* 100 of 100 played. Reuse -0.25 pp, inside the -0.5 pp bar; throughput is unchanged.
2. *Mechanism.* It fired exactly as designed: `seeds_loaded` 12, `seed_starts` 100 of 100, 0 lever errors, pins
   and lessons as in the base (applied 454, lessons_added 418). The counters are process-global, so read the max over
   the `_solved_levels.json` files, not the sum.
3. *Outcome.* 51.10 sits between DROP (50.5) and KEEP (55.5): -1.76, about -0.7 se. Levels at equal tokens fell 3.8.
   The lever's own claim was earlier first-level clears, and they did not come: level 1 cost 8% more tokens and was
   cleared in 6 fewer game-runs.

**The series.** Three 4-pass runs on the sched+notes base now read 52.86 (base), 51.10 (seed) and 50.36 (richmem),
and notes alone read 51.08. The base's 52.86 is the high draw of the family, so every comparison against it starts
~1-2 points behind. Prompt-text levers (rules, lessons, seeds) have not moved levels at equal tokens in any run,
consistent with `why-levers-fail`.

## In-run levers re-checked -- NOT BUILT, 2026-10-12 (no GPU)

**Question.** The user asked for more, open-minded strategies. Two in-run ideas came out of the sched+notes and seed
logs:
- **Stretch-aware gate.** Thinking stretches (tokens between two actions) of >= 12K are 7% of stretches and ~1/3 of
  tokens. A level clear follows within 10 actions after only 3-4% of them, against 16-17% after stretches < 4K. In 6
  request logs they are not loops: a median of 8 python calls in a row, no repeated text, rarely a reply at the 12K
  cap. The idea was to let the gate move a game in a long stretch down the queue, instead of waiting for a trim.
- **Fill the GPU.** Running streams fall from 9.5 (hours 0-2, ~700 tok/s) to 7.5-8 (hours 3-7, ~620 tok/s), with no
  SGLang queue. Franzen's gate holds a slot through python and env work. Overbooking the gate looked worth ~5% of
  tokens.

**Check.** `forward_yield.py`, on 700 game-runs from the 9 rerun-profile runs.

1. *The stretch signal is confounded with tokens on the level.* At equal tokens on the level, a game deep in a
   stretch banks about the same in its next 20-80K tokens as one that just acted:

   | tokens on level | next 40K tokens, stretch 0-4K | 12-24K | 24K+ |
   |---|---|---|---|
   | 10-30K | 12.5 points | 13.7 | 13.1 |
   | 30-60K | 11.1 | 11.7 | 12.0 |
   | 60-120K | 11.8 | 9.5 | 8.6 |

   Only past 60K on a level is there a modest drop, where schedidx's own value is already low. The replay already
   priced early handover by value (`--ideas`: -0.1 to -1.3). The 3-4% vs 16-17% was the s effect plus a window
   counted in actions.
2. *More tokens are worth little.* Unfinished game-runs banked 0-0.8 score in their last 5% of tokens (mean ~0.2) and
   0.2-1.2 in their last 10%. So +5% throughput buys ~0.2-0.5, far under the ~2.5 se of a 4-pass run. Running fill
   also competes with the KV pool once contexts pass ~85K (`longhist`).

**Also closed (10-10, above):** the GPTQ-ARC expert overlay only fits the NVFP4 checkpoint.

**What it means.** The runs are saturated on capability: the unfinished games sit on levels that more tokens, better
ordering or more text do not clear. Allocation (schedidx) took what scheduling had. The remaining decisions are
outside the run: the two final picks, and whether to merge before Oct 26.

## Lever `temp10` -- pre-registered 2026-10-12, before any push

**What.** The user asked how to make the model itself play better, with training and new models ruled out.
- What it sees, how much it thinks, its memory, its tools and its scheduling have all been measured here.
- Its sampling never has been. Corvid's `analyzer-temp-03` (0.6 -> 0.3, 09-16) was cancelled before it ran.
- The Qwen3.8-Flash-Next model card recommends temperature **1.0**, top_p 0.95, top_k 20 for thinking mode, and 0.7
  for non-thinking mode. Franzen runs **0.7** (code default 0.6) with thinking on, and his write-ups give no reason.
- Lever `temp10` sets `LOCAL_ANALYZER_TEMPERATURE=1.0` in the setup env, merged last. Nothing else moves.
- Arm `sched-notes-temp10` = sched+notes + temp10. Its rerun4 notebook differs from sched+notes rerun4 in that one env
  line, plus the banner and a comment.
- Validated PASS (submit and rerun4). The validator now expects the arm's own temperature, 0.7 elsewhere. The push dry
  run passed.

**Why it might help.** The losses are lottery levels the model sometimes clears. The model card's sampling is what
the model was tuned to think with, and more varied hypotheses may find a mechanic that 0.7 keeps circling past.

**Why it may not.**
- Higher temperature lowers MTP draft acceptance, so decode tok/s falls; extra tokens are worth little (above), so
  this costs ~0.5 at most.
- More malformed tool calls or code errors are possible.
- Sampling changes rarely move agent benchmarks by more than a few points. Prior: neutral, small either way.

**Read, in order:**
1. *Health.* 100 of 100 game-runs play.
   - MTP accept length and decode tok/s are reported against sched+notes (2.69 / 658). A drop is expected, and it
     confirms the temperature reached the server.
   - Prefix reuse is unchanged (+-0.5 pp).
2. *Mechanism.*
   - The banner names `temp10`.
   - `tool_errors.py` on 2 request logs: the python-error rate is within 2x of sched+notes.
3. *Outcome, on score, against B = 52.86 (sched+notes)*, with the se of a 4-pass difference ~2.5:
   - **KEEP at >= 55.5**;
   - **DROP at <= 50.5**;
   - in between, not established, and sched+notes stays the candidate.
   - Reported alongside: equal-token levels (`equal_tokens.py`), and the family's later 4-pass runs (seed 51.10,
     richmem 50.36) for context, since 52.86 looks like the high draw.

**Run.** Pushed 2026-10-12 at the user's request **as amosokello451** (not nancyadhiambo):
`amosokello451/franzen-sched-notes-temp10-rerun4` v1, RUNNING, Save & Run only, not submitted.
- Staged in `kaggle_submission_franzen/_push_amos/`. The notebook is byte-identical to the build; the metadata id names
  amosokello451.
- The pulled metadata shows every source attached, GPU on, internet off, RTX PRO 6000.
- Read it with amosokello451's token (`D:\kaggle_creds_amos\token.txt`). Pull to
  `data/run_traces/franzen_sched_notes_temp10_rerun4_v1`.

**RESULT (`franzen_sched_notes_temp10_rerun4_v1`, COMPLETE 2026-10-12 19:10, 8h12m): DROP. Temperature 1.0 is
worse for this agent; 0.7 stays.**

| | temp10 | sched+notes |
|---|---|---|
| score (per pass) | **47.63** (44.84 / 49.75 / 50.89 / 45.05) | 52.86 (54.24 / 56.14 / 51.09 / 49.98) |
| levels per pass | 102.5 | 111.8 |
| levels at equal tokens | 68.2 | 72.5 (**-4.2**) |
| games won (of 100) | 33 | 38 |
| MTP accept length / decode tok/s | 2.48 / 632 | 2.69 / 658 |
| generated tokens | 16.63M | 17.31M (-4%) |
| prefix reuse | 93.3% | 93.75% |
| python errors (cn04 p2 + sp80 p1) | 30 of 150 tool results (20%) | 60 of 288 (21%) |

1. *Health.* 100 of 100 played. Reuse -0.45 pp, inside the bar.
2. *Mechanism.* It fired: MTP acceptance and decode speed fell as predicted, and the banner names temp10. The python
   error rate is unchanged.
3. *Outcome.* 47.63 <= 50.5, the DROP line: -5.2, about 2 se. It is also below every other run of the family (seed
   51.10, richmem 50.36). Levels fell 4.2 at equal tokens, so the loss is policy, not the 4% throughput cost (which
   is worth ~0.2-0.5 by `forward_yield.py`).
   - The biggest per-game drops are tn36 (5.2 -> 0.8 levels), vc33 (7.0 -> 4.0), re86 (6.5 -> 5.2) and ar25 (8.0 -> 7.2).
   - cd82 (5.0 -> 6.0) and ka59 (3.5 -> 5.0) rose.

**Reading.** Sampling does matter here: the model card's thinking temperature cost ~5 points against Franzen's 0.7.
The card's value suits single-shot benchmarks. A 100-turn agent compounds every sampled slip, so a cooler setting
plays better. Whether below 0.7 helps is untested. 0.6 is too close to resolve in one run, and lower raises the
repetition risk the card warns about.

## Lever `temp05` -- pre-registered 2026-10-12, before any push

**What.** The other side of upstream's 0.7: `LOCAL_ANALYZER_TEMPERATURE=0.5`, env only. Arm `sched-notes-temp05`.
- Its rerun4 notebook differs from sched+notes rerun4 in that one env line, plus the banner and a comment.
- Validated PASS (submit and rerun4).
- Staged for amosokello451 in `_push_amos/`; the push dry run passed.

**Why.** Sampling is the only model-side setting that has moved the score here: 0.7 -> 1.0 cost 5.2 points and 9
levels per pass. It is also game-agnostic, so a gain should carry to the hidden set, unlike a table priced on the
public 25. If fewer sampled slips are what matters, cooler sampling helps further. 0.5 is the smallest step a single
run can resolve.

**Why it may not.** 0.7 may already sit near the optimum, since Franzen chose it over his code's 0.6. Lower
temperatures make a thinking model repeat itself: Qwen warns against greedy decoding for that reason. A model that
explores less may also stop finding mechanics on lottery levels.

**Read, in order:**
1. *Health.* 100 of 100 game-runs play.
   - MTP accept length should RISE above sched+notes' 2.69, the mirror of temp10's fall; that confirms it fired.
   - Prefix reuse unchanged (+-0.5 pp).
2. *Repetition check.* Long stretches (>= 12K tokens) stay within 1.5x of sched+notes' share of tokens (33.5%,
   `where_points_go`-style). The python error rate stays within 2x.
3. *Outcome, against B = 52.86*, with the se of a 4-pass difference ~2.5:
   - **KEEP at >= 55.5**;
   - **DROP at <= 50.5**;
   - in between, not established, and sched+notes stays the candidate.
   - Equal-token levels and the family's other runs (51.10, 50.36, 47.63) are reported alongside.

## Lever `lean` -- pre-registered 2026-10-12, before any push

**What.** The user asked for "less prompting the model". Measured first:
- Every opener Franzen's harness builds ends with the same ten standing lines: the tool's globals, compact output,
  how to diff frames, batch your actions, the tool-call format, MOUSE arguments.
- All ten restate rules the system prompt already gives.
- They were in all 609 openers sampled from six sched+notes game logs, ~1,400 characters (~430 tokens) each.
- Because openers stay in history, in a full late-game request (~113K tokens) they were 13-15% of the context:
  m0r0 16.2K, cn04 14.3K, re86 16.6K tokens. Old board images were another 12-17%, and the model's own reasoning
  37-47%.
- Franzen's own pruning switches (`ARC3_PRUNE_*`) cover nudges, resume prompts and dead stubs, not this block.

**The lever.** `levers/lean_prompts.py`, switch `ARC3_LEAN_OPENERS`, in levers.patch.
- It wraps `_build_user_prompt` innermost, installed before the other prompt levers.
- A game's first opener (action_num 0) keeps everything. Every later opener drops the ten lines, matched exactly.
  The facts stay: actions executed, state, valid actions, the level-up text, and the solved-level ask.
- Cache-safe: an opener is shortened before it is ever sent.
- The validator checks, in every arm, that all ten lines still occur in the patched harness's opener. Otherwise the
  lever would silently remove nothing.
- Arm `sched-notes-lean` = sched+notes + lean.

**Why it might help.** It is longhist's benefit without longhist's cost. longhist kept +38% history and read +1.5
levels at equal tokens, but it filled the KV pool and broke reuse. Lean keeps the same window and the same KV
footprint, and fills ~12% more of it with the model's own reasoning and results. Trims come later and less often, so
re-prefill falls slightly. The model also reads fewer repeated instructions.

**Why it may not.** The reminders sit at the END of every request, closest to where the model answers. Without them,
compliance may slip late in a game: full-board prints, wrong frame diffs, malformed tool calls. Every text change on
this stack so far has been neutral. And more history (longhist) has bought little at equal tokens.

**Read, in order:**
1. *Health.* 100 of 100 game-runs play; prefix reuse unchanged (+-0.5 pp).
2. *Mechanism.*
   - The "lean openers:" log lines show lean openers in the thousands, ~10 lines removed each, and 0 errors.
   - On 2 request logs, the standing lines are < 1% of a full late request (vs 13-15%), and the full request holds
     more assistant turns than sched+notes' (m0r0 / cn04: 101 / 112 messages).
3. *Compliance.*
   - The python error rate stays within 1.5x of sched+notes' (21%), via `tool_errors.py` on the same 2 game-runs.
   - Replies at the 12K output cap don't double.
4. *Outcome, against B = 52.86*, with the se of a 4-pass difference ~2.5:
   - **KEEP at >= 55.5**;
   - **DROP at <= 50.5**;
   - in between, not established.
   - Equal-token levels and the family's other runs (51.10, 50.36, 47.63) are reported alongside.

## 2-hour prompt screens -- pre-registered 2026-10-12, before any push

**Why the change.** The user asked for more prompt engineering, and for ~2 h runs to save GPU hours. A rerun4 costs
8.3 h, and nancyadhiambo's quota is 6 h/week (34,035 s used, refresh 10-17). The rerun4 rule above is superseded for
lean before it ran. temp05 is shelved: it is env-only, and its likely effect is smaller than a 2-hour pair resolves.

**Design.** A same-day pair in the eval profile (25 games x 120 min, 1 pass), pushed together on two accounts:
- control `nancyadhiambo/franzen-solvedmem-truth-sched-notes-eval`;
- treatment `amosokello451/franzen-sched-notes-lean-eval`.
- Both validated PASS and both dry runs passed. The notebooks differ only in the lean lever.
- No 2-hour number exists yet for the shipping config, so the control is needed.
- The 120-min profile reads ~5 levels / ~3 points above the rerun regime and can misjudge levers that move tokens
  between games. A prompt lever acts on what a level costs, and on totals the two regimes agree.

**Noise.** The three older 120-min runs (baseline, solvedmem x2) gave 50.76 / 50.25 / 48.52 and 109 / 111 / 108
levels: sd ~1.2 points and ~1.5 levels. Three runs pin an sd poorly, so assume up to ~2.5 per run. A pair difference
then has an se of ~1.7-3.5 points, so one pair can only flag a gain of about +4 or more.

**Read, in order:**
1. *Health.* 25 of 25 game-runs play in both. Prefix reuse is within +-0.5 pp of each other.
2. *Mechanism* (lean only). The "lean openers:" log lines show lean openers in the hundreds, ~10 lines removed each,
   and 0 errors.
3. *Compliance.* The python error rate stays within 1.5x of the control's, and replies at the 12K cap don't double.
4. *Outcome.* d = lean - control, same day:
   - **ADVANCE** (worth a confirming pair, or a ship decision) at d >= +4.0 points AND >= +3 levels;
   - **DROP** at d <= 0;
   - in between: inconclusive. Repeat the pair at most once, and only if no better prompt candidate is waiting.
5. *Control reuse.* Later prompt screens reuse this control, so each costs one 2-hour run, until a second control
   run lands more than ~3 points away from it. After that, every screen gets its own same-day control.

**Pushed 2026-10-13: lean only** (`amosokello451/franzen-sched-notes-lean-eval` v1, RUNNING). The user approved
the prompt arm alone, and the control was not pushed. Until a sched+notes-eval run exists, lean can only be read
against the older 120-min runs (49.8 mean, 109.3 levels). Those lack schedidx and notes, so that read is an
indication, not the pair rule.

**RESULT, lean-eval v1 (2026-10-13, COMPLETE in 2h01m; trace `data/run_traces/franzen_sched_notes_lean_eval_v1`, with
m0r0 and cn04 request logs): it fired cleanly, but showed NO GAIN. Not shipped; sched+notes stays the candidate.**

| | score | levels | tokens | won |
|---|---|---|---|---|
| **sched+notes + lean, 120 min** | **49.19** | **107** | 4.28M | 9 |
| baseline / solvedmem / solvedmem, 120 min | 50.76 / 50.25 / 48.52 | 109 / 111 / 108 | 4.38 / 4.30 / 4.13M | 7 / 9 / 7 |

1. *Health.* 25 of 25 games played. Prefix reuse was 94.05%, against 92.9-93.7% for the older runs. Decode ran at
   670 tok/s, and MTP accept length was 2.66.
2. *Mechanism.*
   - The lever counted 1,500 lean openers and 25 full ones, removing 14,606 lines and 2.57M characters, with 0
     errors.
   - In the largest late request, the repeated reminder text fell from 13-15% of the context to 1.1% (m0r0) and 1.9%
     (cn04). The model's reasoning took the room: 42% and 51%.
   - solvedmem and notes fired normally: 94 rules captured, 127 lessons, 0 errors.
3. *Compliance did not slip.*
   - Python error rate: m0r0 8%, cn04 15%. sched+notes' logs of the same games gave 19% and 13% (2-29% across six).
   - Replies at the 12K cap: 1.2% and 0%, against 2.0% and 0%.
4. *Outcome.*
   - At equal tokens, lean is -0.7 points and -2.3 levels against the older runs, whose configs are weaker.
   - Lean would need a sched+notes-eval control at <= 45.2 to reach ADVANCE. That is ~3 points below the lowest of
     the three weaker runs. So, in practice: no gain of the size a 2-hour run can see.
   - The per-game swings are the usual lottery games. Down: cn04 (1 vs 1-6), ka59 and sp80. Up: m0r0, g50t and cd82.
5. *Reading.* This agrees with Franzen's WRITEUP sec. 6 ("shorter prompts ... did not produce a consistently better
   result"). Removing repeated instructions is harmless, but it is not where points are. The prompt work left is
   fixing text that misleads the model, the kind of change that helped Franzen.

## Lever `retro` (Retrodict's framework) -- pre-registered 2026-10-15, before any push

**What and why.** After reading Retrodict, the user decided to adapt our harness to its framework. Retrodict scored
99.86 on the public 25 with GPT-5.6 Sol at about 41K generated tokens per level, the same order as ours.
Arm `sched-notes-retro` is sched+notes plus lever `retro` (`levers/retro.py`, `levers/retro_sandbox.snippet`,
`patches/retro.patch`, switch `ARC3_RETRO`). It adds:
- **Predictions.** An action dict may carry `expect` ([row, col, letter] cells) and `expect_level`. The solver checks
  each one after its action and stops the batch at the first that fails. The sandbox then raises
  PredictionMismatchError, a BaseException, so the model's `except Exception:` cannot swallow it.
- **Sandbox helpers** that cost no action: `board_objects()` (cells and bbox: audit item C3), `cell_diff()`,
  `level_moves()` and `retrodict(step)` (checkplan's masked assay).
- **Prompt.** The audit's C1/C3/C4 corrections, Retrodict's loop, and a short "retrodict, predict, then commit" Method
  section, all in the system prompt (static, cached). The tool schema is corrected, and two opener lines are reworded.
- **A snap-back fact line** when the play area returns to the level's start with no game_over or RESET of the model's
  own. The precondition check failed for a death *detector*: replayed on the four eval runs' boards, the masked
  rule fired in 21 of 25 games, mostly on undos and toggles (vc33 32, lf52 30, lp85 23, m0r0 25, ls20 16, sp80 5).
  Time away from the start does not separate them either: m0r0's resets come 1-3 actions in. So the line states
  the fact, and the C1 prompt line says what it usually means.
- **Retrodict's escalation directive.** Tier 1 fires at 60K generated tokens on a level, or after 2 RESETs of the
  model's own. Tier 2 fires at 100K. Each tier goes out in full once, then as a one-line reminder.
  - Of 773 cleared levels, the median cost 21.8K and 12% passed 60K. Of the levels games ended on, 58% passed 60K.
- **What differs from checkplan (10-08).** checkplan's optional helpers were used in 1 of 50 game-runs. Here the
  predictions ride on the ordinary action() call, the method is in the system prompt, and simulator play is forced
  only on stuck levels.
- **Prior against:** info and tool levers were neutral (why-levers-fail), checkplan went unused, and Franzen's
  stronger verification hint gave no gain. **For:** Retrodict's own experiments credit the escalation with clearing
  stuck levels, though on a frontier model.

**Design.** A same-day pair in the eval profile, under the 2-hour screen rule above:
- treatment `amosokello451/franzen-sched-notes-retro-eval`;
- control `nancyadhiambo/franzen-solvedmem-truth-sched-notes-eval`.
- Both validated PASS on 10-15, and both dry runs passed. The notebooks differ only in lever retro: the control
  carries the module, but it is inert there.
- Quota on 10-15: amosokello451 has used 1.4 h of 6 h; nancyadhiambo has used 9.5 h of 6 h. Both refresh 10-17.

**Read, in order:**
1. *Health.*
   - 25 of 25 games play.
   - Prefix reuse is within +-0.5 pp of the control.
   - Every `artifacts/*_retro.json` shows 0 errors and 0 system, tool or opener misses. Its stats are
     process-global, so take the max over files.
2. *Mechanism*, from `*_retro.json` (`game` holds the per-game expect counters):
   - **M1** `expect` is used (batches >= 1) in >= 8 of 25 games. Fewer means NOT FIRED: the run is a replicate, and its
     outcome is noise.
   - **M2** a mismatch stop happens in >= 3 games. The match rate is reported. Above 50% mismatches means the
     predictions are noise.
   - **M3** escalation tier 1 fires in >= 3 games.
   - **M4** the snap-back count is reported, and it should appear in m0r0, ls20 or sp80 when those games reset.
   - Helper use (board_objects, cell_diff, retrodict) is counted in the pulled m0r0 and cn04 request logs.
3. *Harm tripwires* against the control: tokens per action <= 1.15x, python error rate <= 1.5x, and replies at the
   12K cap do not double.
4. *Outcome*, d = retro - control:
   - **ADVANCE** at d >= +4.0 points AND >= +3 levels;
   - **DROP** at d <= 0;
   - in between, inconclusive: repeat at most once.
5. *If only the treatment runs* (for example, Nancy's quota blocks the control): read it against lean-eval (49.19 /
   107, the same base plus lean) and the older 120-min runs. ADVANCE then needs >= 53.2 points and >= 110 levels, and
   the read is marked as an indication only.

**Pushed 2026-10-16, treatment only** (the user's "push the notebook to kaggle"):
`amosokello451/franzen-sched-notes-retro-eval` version 1, Save & Run, QUEUED at push, built with `expect` optional.
The control was not pushed, so read rule 5 applies (indication only).

**RESULT, retro-eval v1 (2026-10-16, COMPLETE in 2h01m; trace `data/run_traces/franzen_sched_notes_retro_eval_v1`, with
m0r0 and cn04 request logs): INCONCLUSIVE, leaning positive. The `expect` check never ran (a lever bug, now fixed), so
this run tested retro without it.**

| | score | levels | tokens | tokens/action | won |
|---|---|---|---|---|---|
| **sched+notes + retro (no expect check), 120 min** | **53.80** | **109** | 4.50M | 892 | **10** |
| sched+notes + lean, 120 min | 49.19 | 107 | 4.28M | 753 | 9 |
| baseline / solvedmem / solvedmem, 120 min | 50.76 / 50.25 / 48.52 | 109 / 111 / 108 | 4.38 / 4.30 / 4.13M | 892 / 770 / 740 | 7 / 9 / 7 |

1. *Health.* 25 of 25 games played. Prefix reuse was 93.7% (lean 94.05%), decode 689 tok/s, MTP accept 2.67. The
   `*_retro.json` maxima show 0 errors and 0 misses (125 system edits, 26,928 tool edits, 3,014 opener edits).
2. *Mechanism.*
   - **BUG: no `expect` reached the solver.** `ToolAgent._normalize_python_actions` (tool_agent.py) rebuilds each action
     from `action`/`row`/`col` alone, between the sandbox and `step_env`. The validator tested each side separately,
     never the path through ToolAgent. The model wrote `expect` in 34 of 143 python calls (m0r0) and 26 of 148 (cn04),
     yet `expect_batches` is 0 in all 25 games, and no tool result shows a mismatch stop. So M1 and M2 cannot be read
     from the counters. The pre-registered risk did not happen, though: Qwen used the optional `expect` in ~20% of its
     calls in both logged games.
   - Fired: escalation tier 1 25 times and tier 2 10 times (M3 passes: 25 tier-1s need >= 3 games), 210 directive
     openers, and 17 snap-back facts (M4). Helpers: `board_objects` 82 calls (81 in cn04), `cell_diff` 20,
     `retrodict` 3, `level_moves` 0. m0r0 defined `step()` 6 times, 3 of them after its escalation.
   - Escalations in the two logs: cn04 level 1 (request 36) cleared 6 requests later, level 3 (request 122) cleared 12
     later, and level 5 (request 258) did not clear by the end (tier 2 at request 294). m0r0 level 6 (request 262)
     cleared, which won the game.
3. *Tripwires.* Tokens/action 892 is 1.18x lean's, over the 1.15 bar, but equal to baseline's 892 and 1.13x the
   four-run mean (~789). Python errors: m0r0 2%, cn04 20% (lean 8% / 15%), within 1.5x. The 12K-cap share was not
   measured.
4. *Outcome (rule 5, against lean-eval).* +4.61 points and +2 levels. ADVANCE needs >= 53.2 AND >= 110 levels: the
   score passes, the levels (109) miss by one. Not a DROP. It is the best score of any 120-min run (previous best
   50.76) and the most wins (10). The gain is depth in short games: cn04 4 (lean 1; other runs 1-6), sp80 4 (1-4), ka59
   5 (2-6), sc25 6 (4-6) and re86 8 (5-7: a new high, its first full clear). Losses: g50t 0 (0-4), ls20 2 (1-4), and
   new lows on su15 (1 vs 3-4) and sb26 (7 vs 8).
5. *Fix* (2026-10-16). `levers/retro.py` now wraps `_normalize_python_actions` and carries `expect` / `expect_level`
   through, counting them in a new `expect_forwarded` stat. A new validator check (`retro_chain_live`) runs model code
   through the real sandbox, the real ToolAgent python tool and the real `step_env`. On the old build it FAILS the
   same way Kaggle did (3 of 3 actions ran, `AFTER` printed). With the fix it passes: the batch stops after action 2
   and the model's code gets PredictionMismatchError. The control arm validates PASS too. The long run (pushed 10-16,
   v1) carries the same code as this run, bug included, so eval-vs-long compares like for like.
6. *Next.* Test the fixed lever (retro-eval v2) as a same-day pair with the sched+notes-eval control on the other
   account, after both quotas refresh on 10-17. That is the first run where `expect` actually acts.

## Profile `long` -- 2026-10-16, a ceiling probe

**What and why.** The user's call after the retro eval completed: run without the 2-hour limit and see how far the
games get. `build_notebook.py --long` builds `<arm>-long/`: one pass of all 25 games at `LONG_MINUTES` = 500 per game
(the eval's 120 x ~4.2), the most that fits before the notebook's soft stop at 8 h 50 min of its 9 h budget. Only the
per-game runtime, the banner and comments differ from the eval build. The scored-rerun branch is unchanged.
- First arm: `sched-notes-retro-long`, validated PASS. Staged as `_push_amos/sched-notes-retro-long`
  (`amosokello451/franzen-sched-notes-retro-long`), and the dry run passed. Pushed 2026-10-16 ~10:30 UTC by the
  user (version 1, RUNNING at push).
- **Not a lever test.** The rerun gives each game ~48 stream-minutes, so this run cannot predict the LB. Read it
  per game: levels and full clears against the retro eval run (same arm, 120 min), and which levels stay unsolved
  with ~4x the tokens. Those are capability limits, not allocation.

**RESULT, retro-long v1 (2026-10-16, COMPLETE, 8h20m of play; trace `data/run_traces/franzen_sched_notes_retro_long_v1`,
no request logs). Same code as retro-eval v1, including its `expect` bug: 67.37, 153 of 183 levels, 15 of 25 games
won, 15.30M tokens.** (retro-eval v1, 120 min: 53.80, 109 levels, 10 won, 4.50M tokens.)
1. *Health.* 25 of 25 games played. The 10 unfinished games all stopped within 5 s of each other at the 500-min
   limit (`gave_up` is the clock, not a token cap), each after 0.65-1.18M tokens. Prefix reuse was 93.3%. Decode
   averaged 535 tok/s with 6.4 streams running, against 689 with 9.1 in the 2 h run: as games finished, fewer streams
   were left to batch. Retro: 0 errors and 0 misses; escalation fired 61 times at tier 1 and 43 at tier 2. 3,030 of
   5,093 openers (59%) carried an escalation directive or reminder. There were 40 snap-back facts, and `expect` was
   never checked (the bug).
2. *Diminishing returns* (`level_curve.py`, event-stamped clears, which miss ~10% of them): 65 / 95 / 112 / 120 / 131
   / 135 / 137 / 138 levels at hours 1-8. That is +30 in hour 2, +17 in hour 3, then 8, 11, 4, 2, 1. At minute 120
   the long run had 95, the same as the 2 h run's 99, so the extra time added nothing early. It only adds depth on the
   games that are still open.
3. *What time bought* (2 h -> long): tn36 1 -> 7 (1 level in all six 120-min runs; cleared at 124 min with 340K
   tokens), g50t 0 -> 6, ls20 2 -> 7, s5i5 1 -> 6, wa30 2 -> 7, lf52 1 -> 5, ka59 5 -> 7, cn04 4 -> 6, sb26 7 -> 8, tu93
   8 -> 9.
4. *Capability walls.* 30 levels were left, in 10 games, at ~1M tokens each. Several made no progress for hours:
   dc22 (last clear at 67 min, then 430 min stuck on L5 at 701 actions against a 324 baseline), re86 (99 min; L8 at
   810/241), sk48 (174 min), bp35 (251), su15 (289) and lf52 (326). More time does not move these. That matches the
   standing conclusion that only a stronger model, or post-training, would.
5. *Efficiency, not depth, cost points on 8 full clears.* cd82 77.6, ft09 73.8 (L5: 305 actions vs a 65 baseline),
   ka59 66.4, ls20 57.1, r11l 91.9, tn36 79.5, tr87 98.7 and tu93 84.8. cd82 and ft09 scored 100 in the 2 h run of the
   same code (105 and 123 actions, against 148 and 397 here): the action count varies between runs, not with time.
6. *Reading.* With ~4x the tokens, this stack reaches 67 on the public 25, and its curve is flat after ~5 h. The
   scored rerun is the 2 h regime. There, the cheap full clears (tn36 340K, cn04 377K, ar25 315K tokens) compete
   with games that never finish. That is the allocation question schedidx already addresses.

**Submitted 2026-10-16 21:36 UTC, at the user's request ("submit the notebook that we ran"):**
`amosokello451/franzen-sched-notes-retro-long` v1, ref **57283981**, the day's team slot. It is the first LB draw of
`retro`, and it carries the `expect` bug (the fixed build is not on Kaggle yet). Checked before submitting (source
pulled): the 500-min line sits only in the Save & Run branch, and the scored branch keeps Franzen's rerun settings
(532 min, concurrency 120, 1 pass). So the draw measures sched+notes + retro in the rerun regime, not the 67.37.
Read it against sched+notes' 28.43 and the band of our other Franzen-era draws (mean 29.40, field sd 3.93): one
draw resolves only a change of ~8.

**LB RESULT (read 2026-10-17): 20.83. DROP retro.** Our 15 other Franzen-era draws (10-01 to 10-15) average 28.52, with
sd 1.76 and a lowest of 25.70. This draw is 7.7 below that mean (-4.4 sd) and 4.9 below the lowest: not noise. The
same code was our best 120-min run (53.80) and scored 67.37 with 500 min per game, so retro is the clearest case yet of
public-25 gains not transferring.
- *No sign of a crash.* Both public runs of this exact code logged 0 retro errors and 0 edit misses on 25 games, and
  the scored branch is the one that served our 28-31 draws. Nothing in `levers/retro.py` scales with the game count.
  Without the rerun's logs, though, a failure that only hidden games trigger can't be ruled out.
- *Likely causes, untestable offline:* the always-on Method section (Retrodict's author found that always-on advice
  nearly doubled early-level actions); escalation after 2 of the model's own RESETs, which can push a game into
  simulator-building at any token count, in a regime where each game gets ~48 stream-minutes; and the C1 / snap-back
  claims, derived from m0r0 / ls20 / sp80, which may be false on hidden games.
- *Not worth GPU to separate them.* A rerun-profile retro run on the public 25 would tell crowding from hidden-game
  overfit, but either answer leads to the same decision. The fixed eval v2 is not pushed.
- *Pattern.* The two levers that won most offline, schedidx (3 draws, mean 27.44) and retro (20.83), are the two below
  the band. Both are fitted to public-25 data (the index table's level costs; the audit's per-game prompt claims). The
  12 other Franzen-era draws average 28.79. Pick the finals from those configs.

## Lever `levelnotes` (the user's "persistent memory") -- pre-registered 2026-10-17, before any push

**What and why.** On 10-17 the user asked for persistent memory, and for tuning the model to the harness. Training
stays closed: Kaggle's GPU trains only up to 8K tokens of context, at ~53 tok/s.
- *What memory already exists.* Retained reasoning (Franzen's `ARC3_REASONING_HISTORY_KEY`), solvedmem, notes, and
  seednotes (dropped).
- *The gap, measured free* on 18 rerun-profile game-runs (scratchpad `midlevel_evictions.py --own`). The trimmer
  drains ~58K of a ~116K context at once. 32 of 85 levels lost their own first turns that way. They cleared 17 of 32,
  against 50 of 53 for the rest, and 26% of output tokens came after such a loss.
- *Caveats.* Selection inflates that gap, since hard levels run long. And compaction (old turns kept without their
  thinking) lost 6 levels. So this tests keeping the model's own conclusions, not more old turns.

**The lever** (`levers/solved_levels.py`, `ARC3_LEVEL_NOTES`, needs solvedmem):
- *When it asks.* The request has reached 80% of the budget, and the current level began inside the span the next drain
  removes. The ask goes at the opener's end: 'Notes for level N:' with at most 6 bullets (goal, controls, what failed
  and why, next). Once per fill cycle, repeated once if the reply has none.
- *Capture.* From history, and from the trimmed messages at the eviction itself.
- *Pin.* In solvedmem's slot, at evictions only (no extra prefill). Dropped after a level-up.
- *Against Franzen's rolling summaries.* Those were a separate request on a token schedule, with "no clear gain"
  (WRITEUP). These notes come inside the normal reply, only before a trim that would cut the level's own turns.
- *Arm.* `notes-levelnotes` = solvedmem + truthfix + notes + levelnotes. The base drops schedidx: retro drew 20.83,
  and schedidx's draws average 27.44 against 28.79 for the other 12.
- *Validated PASS:* 164 checks, the control 155. A real ToolAgent is filled to the ask; its reply is captured, pinned by
  the real trimmer and dropped after a level-up. A mid-turn trim also takes the notes, and a level whose start survives
  the drain is never asked. Dry runs passed for both accounts.

**Design.** A same-day 2-hour pair: treatment `amosokello451/franzen-notes-levelnotes-eval`, control
`nancyadhiambo/franzen-solvedmem-truth-notes-eval`. No 2-hour run of notes exists. Both accounts are at 0 of 21,600 s
(refresh 10-24).

**Read, in order:**
1. *Health.* 25 of 25 games in both; prefix reuse within +-0.5 pp.
2. *Mechanism* (`_solved_levels.json` stats; counters are process-global, so take the max over files). Asks in >= 8
   games, notes captured for >= 70% of asks, notes pinned, and 0 errors. Asks in fewer than 8 games make the run a
   replicate.
3. *Target* (pulled request logs, `midlevel_evictions.py --own`). The clear rate of levels after an own-turn eviction,
   treatment against control (17 of 32 in the 18 archived game-runs).
4. *Offline outcome,* d = treatment - control. It gates only harm, because offline gains have not carried to the LB
   (retro: 53.80 offline, 20.83 LB). The treatment version goes to the LB if the mechanism passes and d > -2 points.
5. *LB.* Judged against the 12 non-schedidx, non-retro draws (mean 28.79, sd 1.77):
   - >= 32.3 (+2 sd): keep it as a final-pick candidate;
   - <= 25.3: DROP;
   - between: one more draw before it can be a final pick.

**Pushed 2026-10-17 by the user, both arms, same day; Save & Run only, not submitted:**
- Treatment: `amosokello451/franzen-notes-levelnotes-eval` v1, QUEUED, then RUNNING.
- Control: `nancyadhiambo/franzen-solvedmem-truth-notes-eval` v1, run started 10:47 UTC.
  - The CLI printed "Expecting value: line 1 column 1 (char 0)" after the push, but the kernel exists and RUNNING.
  - The pulled code cells are identical to the local build: GPU on, internet off, RTX PRO 6000.

So the pair rule applies. Pull to `data/run_traces/franzen_notes_levelnotes_eval_v1` (amos token) and
`franzen_solvedmem_truth_notes_eval_v1` (Nancy token), including the request logs of the same few long games in both.

**RESULT (read 2026-10-17): the mechanism PASSES and d = +7.40 > -2, so by the rule the treatment goes to the LB.**
All 25 request logs were pulled in both runs.
1. *Health.* 25 of 25 games in both. Prefix reuse 93.68% vs 92.92%, 0.76 pp apart. That is outside the +-0.5 pp band,
   but in the treatment's favour (retro 93.70, lean 94.05), so the control is the low one. Decode 671 vs 673 tok/s,
   MTP 2.67 in both.
2. *Mechanism* (max over `_solved_levels.json`):
   - The control's level-notes counters are all 0.
   - Treatment: 61 asks, 59 captured (97%), 1 missing, 38 pins at 83 evictions, 0 errors.
   - 22 of 25 games end holding notes, and the 3 without (ar25, ft09, sb26) are fast games. The notes are concrete:
     cell coordinates, what each control does, and what failed and why.
3. *Target* (`midlevel_evictions.py --own`, all 25 games). Levels that lost their own first turns cleared 16 of 29
   (55%) in the treatment, against 11 of 29 (38%) in the control (Fisher p = 0.29). 13 of the treatment's 29 are a
   game's last level, which this count can never score as cleared.
4. *Offline outcome:*

   | Arm | Score | Levels | Tokens | Wins |
   |---|---|---|---|---|
   | Treatment | 50.87 | 107 | 4.05 M | 9 |
   | Control | 43.47 | 99 | 4.27 M | 5 |

   - Paired by game: score d = +7.40 (se 5.51, t 1.34; 12 up, 6 down, 7 tied); levels +0.32 per game (t 0.97).
   - **Caveat:** the treatment is an ordinary 2-hour run (earlier ones: 102-111 levels, 45.6-53.8). The control's 99
     levels is the lowest on record. So part of d is a low control draw, and the true effect lies somewhere between
     ~0 and +7.
5. *LB:* not submitted yet (team slot free on 10-17). Read it against the band above.

**Long run, the user's ask (10-17, after the pair):** "160 levels, 15 games won", against retro long v1 (67.37 / 153
levels / 15 won).
- `notes-levelnotes-long` was rebuilt (byte-identical), validated PASS (long profile), and dry-run OK as nancyadhiambo.
- It is a ceiling probe only, and does not gate the LB: retro long read 67.37 offline and 20.83 on the LB.
- It differs from retro long in three levers at once (no schedidx, no retro, plus levelnotes), so it is not a clean
  comparison of anything.
- What it can show: the level-notes counters and the `--own` clear rate when levels run long, where trims are most
  frequent.
- Quota: ~2.2 h of the 30 h weekly cap used on each account.
- **Pushed 2026-10-17 by the user** as `nancyadhiambo/franzen-notes-levelnotes-long` v1, run started 14:00 UTC.
  - RUNNING; the pulled code cells are identical to the local build. GPU on, internet off, RTX PRO 6000.
  - Expected done ~23:00 UTC. Save & Run only, not submitted.
  - Pull to `data/run_traces/franzen_notes_levelnotes_long_v1`, and compare with `franzen_sched_notes_retro_long_v1`.
- **CANCELLED by the user minutes after the start** (status CANCEL_ACKNOWLEDGED). The user's reason: local gains on
  the 25 games must carry to the LB, so no game gets 500 minutes. **The long profile is retired.** Local tests run
  at the scored per-game share only: `--eval` (120 min per game, ~165K tokens) or the crowded `--rerun` profiles.

## Level notes v2, the 4-hour crowded pair -- pre-registered 2026-10-17, before any push

**Ask (user, 10-17):** a ~4-hour run of the same framework, memory first, aiming at 160 levels and 16 full wins. Under
the user's rule from the same day (local gains must carry to the LB; no extra time per game), the 4-hour run is the
`--rerun` profile.
- *The profile.* 2 passes of all 25 games, 50 game-runs in flight, 242 min each, ~4.2 h. Each game gets the scored
  run's per-game share, under the scored run's crowding.
- *160 / 16 is out of reach at that share.* The best pass ever is 113 levels (schedidx, which uses a table fitted to
  these 25 games). Retro's long run reached 120 levels by hour 4 with every game in flight at ~2x the share, and 153
  after 8 h.
- So this run judges the memory, not a level count.

**Change v1 -> v2** (`LEVEL_NOTES_DRAIN_MARGIN` = 1.3), measured free on the eval v1 request logs (scratchpad
`notes_coverage.py`, `drain_span.py`):
- Coverage: notes were pinned at 25 of 29 first own-turn evictions.
- The cause of the 4 misses (re86 L6, r11l L5, sc25 L4, s5i5 L3): a real trim removes 44-63% of the pre-trim request
  (median 54%, 83 trims), against the 50% the ask rule assumed. All 4 levels began just past it.
- The ask now covers 1.3x the drain. The validator adds case d (a level past the drain but inside the margin is asked)
  and keeps case c (beyond the margin, not asked).
- PASS: treatment `notes-levelnotes-rerun` and control `solvedmem-truth-notes-rerun` (lever off). Both dry runs OK.
- Staged: `_push_amos/notes-levelnotes-rerun`.

**Design.** A same-day pair:
- treatment `amosokello451/franzen-notes-levelnotes-rerun`;
- control `nancyadhiambo/franzen-solvedmem-truth-notes-rerun`.

References in this regime: solvedmem+truth rerun v1 at 105 / 104 levels (47.15); six crowded passes at 104.3 +- 1.4
levels; sd ~4.3 score per pass.

**Read, in order:**
1. *Health.* 50 of 50 game-runs in both, and prefix reuse within +-0.5 pp.
2. *Mechanism.* Asks in >= 15 game-runs; captured >= 90%; notes pinned at >= 90% of first own-turn evictions
   (`notes_coverage.py`); 0 errors.
3. *Target.* The clear rate after an own-turn eviction, treatment against control (`midlevel_evictions.py --own`).
4. *Offline,* per-pass mean d = treatment - control. Harm gate only: d > -2 points and > -3 levels per pass.
5. *LB.* A passing treatment gets LB draws. Judge it by the mean of >= 2 draws against the 12-draw band (28.79, sd
   1.77).
   - The eval v1 (margin 1.0) is the same family; note the version on each draw.
   - Not judged here: 160 levels / 16 wins, as above.

**Pushed 2026-10-17 by the user:** treatment `amosokello451/franzen-notes-levelnotes-rerun` v1.
- Run started 14:25 UTC, RUNNING. Code cells identical to the local build; GPU on, internet off, RTX PRO 6000.
- Expected done ~18:45 UTC.

Control `nancyadhiambo/franzen-solvedmem-truth-notes-rerun` v1, pushed by the user:
- Run started 14:27 UTC, RUNNING. Code cells identical to the local build.
- So the same-day pair rule applies.
- Pull to `data/run_traces/franzen_notes_levelnotes_rerun_v1` and `franzen_solvedmem_truth_notes_rerun_v1`, request logs
  included.

**RESULT (read 2026-10-17): every gate passes, so the treatment goes to the LB.** Everything was pulled, including all
100 request logs. Scratchpad tools: `pair_stats.py`, `notes_coverage.py`, `drain_span.py`, `midlevel_evictions.py`.
1. *Health.* 50 of 50 game-runs in both. Prefix reuse 93.39% vs 93.52% (0.13 pp apart). Decode 677 vs 674 tok/s; MTP
   2.67 vs 2.66. Generated tokens 8.80 M vs 8.88 M, so the two arms ran on equal tokens.
2. *Mechanism.* The control's counters are all 0. Treatment:
   - 180 asks, 4 missing (98% answered), 121 pins at 185 evictions, 0 errors.
   - All 50 game-runs had a fill cycle, and 48 ended holding notes.
   - Notes were pinned at 62 of 63 first own-turn evictions (98%, against v1's 25/29 = 86%), so the margin fix works.
     Trims removed 37-68% of the request (median 54%).
3. *Target.* Levels that lost their own first turns cleared 32 of 63 (51%) vs 29 of 65 (45%).
   - Tokens spent on a level after that loss: 1.93 M (21%) vs 2.30 M (25%).
   - Pooled with the eval pair: 48 of 92 (52%) vs 40 of 94 (43%).
4. *Offline.* PASSES the harm gate by a wide margin.

   | Arm | Pass 0 | Pass 1 | Mean |
   |---|---|---|---|
   | Treatment | 102 levels / 47.25 / 9 won | 119 / 56.43 / 9 won | 110.5 / 51.84 |
   | Control | 102 / 46.26 / 8 won | 96 / 42.99 / 8 won | 99 / 44.62 |

   - Per-game paired d: score +7.22 (se 3.83, t 1.89; 16 up, 4 down); levels +0.46 per game (t 1.83).
   - Pooled with the eval pair (+7.40, se 5.51): +7.3 (se 3.1, z ~2.3).
5. *Caveats.*
   - The direct target explains only ~+2 of the +11.5 levels per pass, and the control's pass 1 (96) is low. The
     notes-alone control read 99 in both pairs, against notes rerun4's 108.5 per pass. So part of d is luck.
   - Against history, the treatment's 110.5 / 51.84 is the best non-schedidx crowded run, level with the schedidx
     runs (113 / 107.5 / 111.75) without a fitted table.
   - 160 levels / 16 wins per pass was not reached and not judged: 110.5 levels and 9 wins per pass.
6. *LB:* submit `amosokello451/franzen-notes-levelnotes-rerun` v1 (v2 code). It needs >= 2 draws against the band
   (28.79, sd 1.77): >= 32.3 keep, <= 25.3 drop. **SUBMITTED 2026-10-17 21:18 UTC** on the user's go, as
   amosokello451, ref **57326205** (draw 1, the team's 10-17 slot). Draw 2 of the same kernel version is planned for
   10-18.

## Level notes v3: kept data + failure check -- pre-registered 2026-10-17, before any push

**Ask (user, 10-17):** "persistent memory ... better reasoning and tools", and a harness that enables the seven
capabilities (hypotheses, act, observe, preserve state, revise, recover, long horizon). The user believed we used no
tools. In fact the model acts only through the `python` tool.

**Audit first, free** (levelnotes rerun v1, 50 game-runs; scratchpad `tool_audit.py`, `replay_runs.py`,
`repeat_audit.py`, `deliberation_audit.py`, `prose_plan_outcome.py`, `failcheck_trigger.py`).
- *Tool use.* 4,468 python calls, 49% of them act. Code is 11.3% of output and reasoning 88.7%, so helpers that
  shorten code can save little.
- *Data.* Every call is a fresh sandbox: functions are retained, data never. There were 48 NameErrors on a name an
  earlier call assigned, and ~330 functions were refused retention for reading snippet data.
- *Repeats.* `benchmark.json` histories replayed on the bundled games reproduce 100 of 100 runs exactly. Repeated
  (board, action) pairs are 1.3% of actions, and repeated no-ops 0.2%, because Franzen's guards already refuse known
  no-ops, deaths and same-board repeats. So no experiment-memory tool.
- *Reasoning.* Messages over 10K characters are 15% of messages and carry 51% of reasoning.
  - 454 plans simulated in prose (>= 15 written position updates) took 27% of reasoning.
  - 15% of them reached a level-up within three replies, and after ~48% the next reasoning opened by saying it was
    wrong.
  - Only 4.8% of code defines a model, search or plan function.
- *Closed, not rebuilt.* Optional checking tools (checkplan: used in 1 of 50 game-runs), forced simulator play (part
  of retro, LB 20.83) and text nudges on thinking length (brief).

**The arm** `notes-levelnotes-keepcheck` = notes-levelnotes + two generic levers (nothing from the public 25):
- *`keepdata`* (`levers/keep_data.py` + `patches/keepdata.patch`, `ARC3_KEEP_DATA`).
  - A top-level assignment of a literal (dict, list, tuple, set, number, string) is restored in later python calls
    on the same level, and retained functions may read it.
  - Any other binding of the name (a computed value, a loop target, a def, an import, del) drops it, so nothing
    derived from an old board is restored. In-place edits are kept. Limits: 1,500 chars per name and 6,000 in all.
  - The pool is cleared at level transitions. A tool-result note says what was kept or dropped, the opener lists
    the kept names, and one system-prompt line describes the feature.
- *`failcheck`* (`levers/solved_levels.py`, `ARC3_FAIL_CHECK`).
  - Trigger: a step ran >= 5 actions on the level without clearing it, after >= 6K chars of reasoning.
  - The next opener asks for 'Check for level N:': what was expected and did not happen, the belief it refutes, and
    the cheapest probe.
  - At most one ask per 3 steps and 6 per level. Never alongside the rule or level-notes ask, and never after a
    game over (Franzen's harness gives its own diagnosis there).
  - The newest 4 checks join the pin at evictions and drop after a level change.
  - On the audited logs the trigger matches ~7% of steps.
- *Validated PASS* (rerun profile). The real sandbox runs through the real ToolAgent on six snippets plus a level
  transition (keepdata). Real openers, replies and trims run cases a-e (failcheck). Control `notes-levelnotes-rerun`
  is PASS, with both levers off.

**Design.** A same-day pair in the `--rerun` profile, at the scored per-game share:
- treatment `amosokello451/franzen-notes-levelnotes-keepcheck-rerun`, staged in
  `_push_amos/notes-levelnotes-keepcheck-rerun`;
- control `nancyadhiambo/franzen-notes-levelnotes-rerun`, which is levelnotes v2 and so also its first replicate.
  Its notebook carries the rebuilt levers.patch, inert with the new switches off.

Both dry runs passed. Quota used this week: amos 7.2 h, Nancy 6.5 h, against the 30 h cap; refresh 10-24.

**Read, in order:**
1. *Health.* 50 of 50 game-runs in both; prefix reuse within +-0.5 pp; generated tokens within +-5%.
2. *Mechanism.*
   - keepdata: 'Kept your data' notes in >= 15 game-runs. Fewer NameErrors on earlier-assigned names, and fewer
     functions refused for data, than the control (`tool_audit.py`). 0 errors.
   - failcheck: asks in >= 15 game-runs, >= 70% answered, checks pinned at evictions, 0 errors.
3. *Target.* Prose-plan share of reasoning, and level-up within three replies after a prose plan
   (`deliberation_audit.py`, `prose_plan_outcome.py`), treatment against control.
4. *Offline,* per-pass mean d = treatment - control. Harm gate only: d > -2 points and > -3 levels per pass.
   - The control is a levelnotes replicate. If it reads near 110 levels again, levelnotes' +7 against notes-only
     stands. If it reads ~100, the 4 h pair's d was mostly luck.
5. *LB.* A passing treatment gets >= 2 LB draws, judged against the 12-draw band (28.79, sd 1.77) and against
   levelnotes' own draws. The 10-18 slot is levelnotes' draw 2.

**Pushed 2026-10-17 by the user:** treatment `amosokello451/franzen-notes-levelnotes-keepcheck-rerun` v1.
- RUNNING from ~23:54 UTC. The pulled code cells are identical to the local build; GPU on, internet off, RTX PRO 6000.
- Expected done ~04:10 UTC on 10-18.
- Control `nancyadhiambo/franzen-notes-levelnotes-rerun` v1, pushed by the user 2026-10-18: RUNNING from ~01:37 UTC
  (1 h 43 min after the treatment). The pulled code cells are identical to the local build; GPU on, internet off,
  RTX PRO 6000. Expected done ~05:55 UTC on 10-18. Pull it to `data/run_traces/franzen_notes_levelnotes_rerun_v2`
  (v1 is the 10-17 run under the same name).

## Levers `brief` + `checkplan` -- pre-registered 2026-10-08, before any push

**What and why.** These come from the user's 10-08 idea review: Csaky's adaptive thinking, plus the "checked
plans / goal as a hypothesis" ideas.
- **`brief`** (`levers/plan_tools.py`, `ARC3_BRIEF_TURNS`) adds one line at the END of the opener after a turn whose
  actions all changed the play area, with no level change, death, guard stop or checked-plan surprise. At most 3
  nudged turns run in a row. It is a nudge, not a cap. A per-request reasoning_effort would miss the prefix cache,
  because the template writes it at the top of the system message. SGLang's thinking budget skips the NEXTN path.
- **`checkplan`** (`levers/checked_plans.snippet` + `plan_tools.py`, `ARC3_CHECKED_PLANS`) adds opt-in
  `assay(step)` and `checked_plan(actions, step, goal=None)` to the sandbox, described once in the system prompt.
  - Nothing is gated: plain action() is unchanged. That is the difference from `assay` (10-05) and AVO.
  - Interface cells never count as a mismatch: the 4-cell edge band, plus interior cells that change on >= 60% of
    the level's moves in the same way under two kinds of action. A player stepping back and forth does not count, so
    an identity step() cannot pass. The validator caught exactly that.
  - checked_plan refuses below 90% assay accuracy (with >= 3 recorded moves), runs one action at a time, and stops
    at the first play-area mismatch.
  - With `goal`, a fully matched plan that satisfies goal() without a level change prints "goal falsified".

**Arms:** `solvedmem-truth-plan` (both), `solvedmem-truth-brief`, `solvedmem-truth-checkplan`. All are validated in
the rerun profile.

**Plan.** Push `solvedmem-truth-plan-rerun` (2 passes, ~4.2 GPU-h) after the 10-10 quota refresh. Read it against
`franzen_solvedmem_truth_rerun_v1`: 105 / 104 levels, 46.28 / 48.01, 7.96 M tokens, prefix reuse 93.4%.
`plan_census.py` on that control: 1,461 of 3,159 turns eligible, at 2,077 tokens per eligible turn and 2,903 per
other turn.

**Read, in order:**
1. *Health.* Prefix reuse >= 92% (`serve_stats.py`; a nudge at the end must not cost cache). All 50 game-runs play.
2. *brief fired.* `plan_census.py`: nudged turns are >= 25% of turns, and **tokens per nudged turn <= 1,560** (-25%
   against the control's eligible turns). Above that the nudge did not shorten thinking, and the arm tests nothing
   but checkplan.
3. *checkplan engaged.* The helpers are called in >= 10 of 50 game-runs. Fewer, and checkplan was inert (the
   `assay` lesson), so the run says nothing about it.
4. *Outcome.* Levels per pass against 104.5:
   - **KEEP at >= 109** (it earns the LB draws);
   - **DROP at <= 105**;
   - in between, run the single-lever arm whose mechanism fired.

   Two passes resolve only ~±5 levels: the Codex memory-v2 control swung 104 vs 84 on two seeds. Equal-token levels
   (`equal_tokens.py`) are reported alongside, so a token-count shift is not read as a policy effect.
5. If (2) fails and (3) passes, or the reverse, the outcome is attributed to the lever that fired only.

**RESULT (`franzen_solvedmem_truth_plan_rerun_v1`, 2026-10-08/09): DROP. Neither mechanism engaged.**

| | plan | control `franzen_solvedmem_truth_rerun_v1` |
|---|---|---|
| levels per pass | **92 / 104** (98) | 105 / 104 (104.5) |
| score per pass | 37.97 / 47.57 (42.77) | 46.28 / 48.01 (47.15) |
| full wins per pass | 5 / 8 | -- |
| generated tokens | 8.78 M (`plan_census`: 7.99 M) | 8.71 M (7.96 M) |
| prefix reuse | 93.0% | 93.4% |
| decode tok/s | 672 | 662 |
| tokens per nudged turn | **2,288** | -- (2,077 per eligible turn) |
| tokens per other turn | 3,063 | 2,903 |
| checkplan game-runs | **1 of 50** (5 turns: 2 stops, 1 goal falsified) | -- |

1. Health passed: the nudge at the end of the opener cost no cache.
2. **brief failed its mechanism gate.** It fired on 1,361 of 3,102 turns (44%), but nudged turns cost 2,288 tokens,
   against the gate's 1,560 and the control's 2,077. Every turn type ran ~5-13% longer than in the control, and total
   tokens were flat. Flash-Next ignores a "keep it short" line at the end of the context. Thinking length is not
   steerable by text there.
3. **checkplan failed its engagement gate.** The helpers were used in 1 of 50 game-runs. Offered as an option, the
   open model does not adopt a simulator workflow, as Csaky's escalation and our AVO also found. The helpers worked
   when used (2 plan stops, 1 goal falsification).
4. The outcome is attributed to neither lever. At equal tokens per game (`equal_tokens.py`) the arm cleared 80.0 vs
   77.0 levels, +3. The whole-run gap comes from one 92-level pass: the same notebook's two passes differ by 12
   levels. This is more evidence that per-pass sd on this stack is ~5+ levels, not the 1.4 the six early passes
   suggested.

**Closed:** steering thinking length by prompt text, and optional verification helpers. A hard thinking cap remains
impossible (cache break or the NEXTN path). Do not rebuild either.

## 2026-10-08: the 35-40 band is luck, `longhist` fails on the KV pool, and winners vs losers gives no lever

**The leaderboard.** `franzen-solvedmem-eval` v1 has now drawn 30.17, 26.87 and 31.83 (mean 29.6) on the same
code. Our best draw is 31.83, but 30 to 31 is noise, not progress.

The full LB has 3,973 teams, and 1,046 of them sit between 20 and 45 (median team-best 28.2). Simulating each
team's best of min(subs, 7) draws reproduces the 34-37 group as lucky copies. Only Majkel1337 (42.66) and the top
two (~55.8) are clearly real. For our code, P(one draw >= 35) is ~1.5% at an sd of 2.5.

The new public notebooks were pulled to `notebooks/public_1008/`:
- the Fable & Astra handbook: an unchanged copy drew 31.73, plus a text layer;
- m2-top-submission: Franzen plus a D' scheduler;
- Lord Han Solo: 36.61 was his best of 86.

None shows a repeatable gain.

**Lever `longhist` (rerun profile, 2 passes): DROP.** The harness window went 128K -> 144K and the trim kept ~79K
instead of ~57K (server context 152K). The premise came from free traces:
- 11 of 12 logged frontier levels were trimmed mid-level, and 56% of their tokens came after the first trim
  (`eviction_levels.py`).
- The KV pool averaged 63% full (`pool_usage.py`).

| | `longhist` | control `franzen_solvedmem_truth_rerun_v1` |
|---|---|---|
| levels per pass | **93 / 89** | 105 / 104 |
| mean score | **40.96** | 47.15 |
| generated tokens | 5.83 M | 8.71 M |
| prefix reuse | **72.1%** | 93.4% |
| uncached prompt tokens | ~72 M | ~21 M |
| pool > 90% full | 27.5% of samples | 2% |

Decode speed while decoding was unchanged (640 vs 662 tok/s). The time went to re-prefilling. The pool's spare
third holds the cached prefixes of games paused for a tool call or waiting at the gate. Fill it and SGLang evicts
them, and every returning game re-prefills ~100K tokens. Mean pool usage was the wrong precondition.

At equal tokens per game (`equal_tokens.py`) longhist cleared 73.0 levels against 71.5: +1.5, noise. So more
history barely helps per token either. **Do not add resident context or raise `ARC3_MAX_ACTIVE_STREAMS` on this
stack.** Judge anything that touches context, streams or the pool on prefix reuse first (~93% is healthy).

**Winners vs losers on the same level (`winners_losers.py`, no GPU).** The data is 250 game-runs: 4 eval runs, plus
3 rerun-profile runs whose `events.jsonl` was pulled to `<run>/events_dl/`. With HUD cells masked, level starts
match across runs in 156 of 156 levels. There are 46 lottery levels, with 274 wins and 103 fair losses (losses
that spent at least the median winning cost).

- **Not near misses.** 54 losses got less than halfway along any winner's path and 7 never touched one. 29 got
  50-80% and 13 got at least 80%. The closest fail in different ways:
  - sc25 L4 was one action from a win with the step budget already spent;
  - cd82 L1 deliberated its budget away in 25 actions;
  - tn36 L2 clicked the wrong bank.
- **Losers deliberate instead of acting.** Within level, at matched spend, with winners' clearing turn excluded:
  - actions per 1k tokens: 1.65 vs 0.87 (37/46 levels);
  - new states per action: 0.905 vs 0.778;
  - no-op share: 2.6% vs 7.0%;
  - tokens per turn: 2,546 vs 2,858;
  - first-turn tokens: 937 vs 668 (winners think up front, then act).

  All have p <= 0.005 on a sign test. Tool errors, frame_diff use and deaths do not separate them.
- **Not usable early.** Within-level AUC is 0.67 at 30% and 0.70 at 60% of the median winning cost, below the
  stream gate's ~0.72 break-even. That is the same verdict as `signal_study.py`.

It is a symptom of not understanding the level, and every lever it suggests is already closed:
- act more: `reasoning_low_v1`, `batching_v1`;
- restart stuck levels: F20, rellik13;
- reallocate on a stuck signal: below break-even.

The limit is the model.

## Franzen baseline + `solvedmem` — pre-registered 2026-10-02, before either push

**The baseline moved.** Our copy of Daniel Franzen's public Milestone 2 notebook drew **27.94** (10-01).
Hundreds of one-shot copies by the field average 25.77, sd 3.93 (forum 745062). That is 6x our previous
best (sheetu12b, 4.55). It is now built reproducibly by `kaggle_submission_franzen/`. We have no offline run
of it yet: our 10-01 run left a 21-second kernel log and no output files.

**The pair.** `franzen-baseline-eval` and `franzen-solvedmem-eval` are pushed together (same stack, same
day). Each plays the 25 public games for 120 min on 10 streams, the rerun's per-game share. The scored-rerun
branch is identical to the 27.94 notebook in both. `solvedmem` is rellik13's M85 solved-level memory (+2.8
on his LB) ported onto Franzen's harness: each cleared level's winning attempt and the model's own
"Rule for level N:" are pinned in the system prompt, spliced in only at evictions.

**Read, in order:**
1. *Health, both runs.* The server is ready in under 12 min, all 25 games play, and `stdout.log` exists.
   Prefix reuse comes from `serve.log`; Franzen measured 93.4%.
2. *Did the lever fire?* Read the per-game `solved_levels.json`: levels recorded, rules captured and missing,
   and `applied`. The pin can only act in a game that clears a level and later evicts. If `applied` is 0 in
   most games, the run did not test the lever (the `noveltygate_probe_v11` lesson), and it says nothing
   about it.
3. *Outcome.* Total levels cleared, and levels per million generated tokens. With one run per arm, offline
   sd is ~3.4 levels on ~45 (sheetu12b), so a difference under ~10 levels is noise.

**Decision rule:**
- KILL `solvedmem` if it clears 10+ fewer levels, or if its prefix reuse falls more than 5 pp below the
  baseline's (the design promises no extra prefill).
- Inside ±10 with the lever fired: keep it and rerun the pair.
- Ahead by 10+ with `applied` > 0 in at least 5 games: it earns a leaderboard draw, judged against the
  field's 25.77 ± 3.93.
- Never gate on offline mean score.

**Result (2026-10-02, both runs COMPLETE).** Traces: `data/run_traces/franzen_{baseline,solvedmem}_eval_v1`.
Serving numbers come from `python kaggle_submission_franzen/serve_stats.py <run>/serve.log`.

| | baseline | solvedmem |
|---|---:|---:|
| levels cleared (public 25, 120 min) | **109** | **111** |
| games won outright | 7 | 9 |
| actions / generated tokens | 4,912 / 4.38M | 5,581 / 4.30M |
| levels per M generated tokens | 24.9 | 25.8 |
| prefix reuse | 93.27% | 93.73% |
| decode tok/s, mean running requests | 688, 9.04 | 671, 8.72 |
| server ready | 562 s | 505 s |
| mean score (not a gate) | 50.76 | 50.25 |

1. *Health:* passed. Both servers came up under 12 min, all 25 games played, and the stdout tee worked.
   The 1.01M-token FP8 pool averaged 65% full and peaked at 97-100%.
2. *Did the lever fire?* Yes: 102 levels recorded, 95 rules captured and 7 missing (93%), 55 pins applied,
   0 errors, largest block 7,823 chars. It cost no prefill: reuse was 93.7% vs 93.3%. The "applied in ≥5
   games" condition can't be read, because v1 wrote one `solved_levels.json` that every game overwrote. Fixed
   since: each game now writes `<game>_solved_levels.json`.
3. *Outcome:* +2 levels, inside ±10. Per-game swings are far larger than the arm effect (cd82 1->6, cn04 6->1,
   s5i5 6->2, tu93 5->9, wa30 1->4), the usual signature of one-run noise.

**Verdict, per the rule: KEEP, rerun the pair.** Not a demonstrated gain.

**Submitted anyway, at the user's request (no GPU quota left for the rerun):** `franzen-solvedmem-eval` v1,
ref **56783063**, 2026-10-02 22:08. It is the better of the two on every gated number. The baseline's code
already has a draw (27.94), so only this submission adds information. Read it against the field's copies
of the same base, 25.77 ± 3.93. A single draw cannot separate the lever from noise unless it lands ~8+ points
above 25.77.

**The bigger finding is the baseline itself:** 109 levels in 2 h on the public 25, against sheetu12b's 41-45
in the same time, about 2.5x the depth. The field's leaderboard copies of this notebook average 25.77, so the
public-25-to-leaderboard ratio is about 2:1 at this level (mean score 50.76 offline). Use this run as the
reference for every Franzen-stack arm.

## Franzen's method applied to his own harness -- a failure census, 2026-10-04 (no GPU)

Franzen found most of his fixes by counting failure modes in transcripts and request logs. The same census
over our four Franzen-stack runs (100 game-runs) and 8 games' request logs; tools in `kaggle_submission_franzen/`:

| failure mode | measured | verdict |
|---|---|---|
| replies cut off at the 12K output cap (`failure_census.py`) | ~29/run, ~11K tokens each, ~7% of generation; all genuine hand-simulated plans, 0 repetitive | **not a leak**: the reasoning is kept in history, and the next reply is short (median 1,594 chars) and calls a tool 95% of the time; back-to-back cutoffs 4 of 110 |
| no-op actions (`action_census.py`) | 1.7-2.2% of actions | his batch guard works |
| deaths repeating an earlier fatal attempt move for move | 1 in ~85 deaths | nothing for his (disabled) death guard to catch |
| python-tool errors (`tool_errors.py`, 8 games) | 4-14% of calls (median ~6%) | ~40% are NameErrors for variables or imports from an earlier call (only functions are retained); one harness bug: `json.dumps(last_animation_timeline)` raises `_LazyAnimation is not JSON serializable` |
| decode throughput (`batch_scaling.py`, peaks) | mean ~700 tok/s, p90 ~840, max 944-978 at 10 streams | the same as Franzen's published peak 946 / p90 837: we are at his frontier |

**Reading:** his harness leaks little. Everything identifiable is a few percent of a run's tokens. That fits his
own ranking (model, then serving and context, then truth fixes), and the model is fixed.

**Lever `truthfix`** (`patches/truthfix.patch`, generated by `make_patches.py`; arm `solvedmem-truth`) fixes the
two real tool failures inside the sandbox bootstrap. No env switch reaches that child, so the patch is the switch:
- a NameError now carries "every python call starts with a fresh namespace; only your retained functions (and
  their imports) carry over";
- the lazy animation proxies encode to JSON as the data they stand for.

`_local_validate.py` runs the REAL sandbox in every arm. Without the lever it reproduces both failures exactly;
with it, both are fixed. Expected effect: ~1-2% of tokens, far below what any run can resolve. It is a bug fix
in Franzen's tradition, not a path to 35. **Pre-registered:** it takes the next leaderboard draw, stacked on
solvedmem. No eval run is spent on it.

## `solvedmem` drew 30.17; next lever `compact` -- measured free, pre-registered 2026-10-03, before any push

**Board, 10-03:** Tufa 55.89, Yi-Chia Chen 48.07, then 37.54 / 36.14 / 35.79 / 35.44, the lucky tail of the field's
Franzen copies. `solvedmem` v1 drew **30.17** (ref 56783063), our best. The user's target is ~35.

**Free analysis of the v1 pair rules out the obvious levers:**
- *More throughput is not available.* `batch_scaling.py`: decode is 685 / 693 / 701 tok/s at 8 / 9 / 10 running.
  The GPU is saturated, so more streams only slice the same tokens thinner. The KV pool is not the limit either
  (median 71%, p95 88%).
- *More time would still pay.* `level_curve.py`: levels per 15 min run 19 23 18 8 9 14 7 4, and 11 deep levels
  (L5-L7) cleared after minute 90. Depth is still being bought at the end, but the hardware has no more
  tokens to give.
- *Slimming the resume prompts is dead.* That was F25 on sheetu12b (-6 levels; replies +24% longer) and was
  neutral for Franzen.
- *Draining less is too expensive.* `context_trace.py` on dc22: 6 evictions in 2 h, each 110K -> 50K. Halving
  the drain doubles the evictions, and each re-prefills ~85K tokens, costing ~35% of a run's GPU time.

**So the lever is what an eviction keeps.** `resume_profile.py`: the model's own reasoning is 53% of the context,
user openers 31% (repeated standing instructions plus images). `compact` (`levers/compaction.py`) acts only at an
eviction, where the prefix is lost anyway, so it costs no prefill:
- the newest ~24K tokens of reasoning and the newest 4 openers stay verbatim;
- older turns keep their code, results and per-turn facts, but lose their thinking, images and boilerplate;
- the history then drains to the trimmer's usual target.

`compaction_replay.py` re-ran 18 real evictions from the v1 baseline through the real trimmer. At the same ~58K
budget, compaction keeps **1.98x / 1.60x / 1.43x** the tool results (dc22 / s5i5 / ls20); plain trim kept 86 /
101 / 120, compaction 170 / 162 / 171. This is the "more retained history" family, the strongest public
evidence (rellik13: 14.49 -> 22.53 from more history alone), plus OpenAI's and Astra's compaction results.

**Pair:** `franzen-solvedmem-compact-eval` vs `franzen-solvedmem-eval` (v2, the control rerun), pushed together, 25
public games x 120 min each.

**Read, in order:**
1. *Health* as before.
2. *Mechanism.* The per-game `<game>_compaction.json` must show compactions on most games that evicted, and a
   mean kept-message ratio of at least 1.3x the plain trim.
3. *Cost.* Prefix reuse within 2 pp of the control.
4. *Outcome.* Levels vs the control, and vs v1's 109 / 111.

**Decision rule:**
- KILL if `compact` clears 10+ fewer levels than the control, or prefix reuse falls more than 5 pp.
- If the mechanism fired and the arm is no worse than the control by more than 5 levels, it takes the next
  leaderboard draw. The daily slot is otherwise unused, and the draw is read against 30.17 and the field's
  25.77 ± 3.93.
- A single draw cannot show < ~8 points. 35 needs the lever to be real AND a good draw.

**Result (2026-10-03, both COMPLETE; traces `franzen_solvedmem_compact_eval_v1`, `franzen_solvedmem_eval_v2`):**

| run | levels | won | gen. tokens | tokens/action | prefix reuse |
|---|---:|---:|---:|---:|---:|
| solvedmem v2 (control) | **108** | 7 | 4.13M | 740 | 92.87% |
| solvedmem + compact | **102** | 7 | 4.32M | 806 | 93.04% |

- *Mechanism: fired exactly as designed.* 24 of 25 games compacted, 92 events, 0 errors. An eviction kept 72.2
  messages vs 36.3 for the plain trim (1.99x; the replay predicted 1.43-1.98x).
- *Cost: none.* Prefix reuse was unchanged.
- *Outcome: -6 vs the control, -7.3 vs the mean of the three non-compact runs (109 / 111 / 108).* Per-game
  variance across those three puts the run-total sd at ~5.2 levels, so this is ~1.4 sd low. It is not noise
  alone:
  - The arm led until minute 60 (74 vs 68 levels), before most evictions, then fell behind once
    compaction was acting: +21 vs +33 levels over minutes 60-120, and late clears in 3 games vs 6.
  - Tokens per action rose 9%. That is F25's signature: with its old reasoning gone, the model re-derives in
    its thinking.
  - Losses concentrate in tr87 (5-6 -> 1) and ls20 (3-4 -> 1).
- **Verdict: no leaderboard draw (worse than the control by more than 5). Shelved.** Keeping twice the turns
  as bare facts does not substitute for the model's own reasoning about them. Together with F25, this closes
  "give the model more facts in place of its own words" on this stack.
- *Also learned:* solvedmem offline is 111 / 108 against the baseline's 109. The lever is neutral offline, and
  its 30.17 draw vs the baseline copy's 27.94 is within the draw noise.
- **Second solvedmem draw: 26.87** (`franzen-solvedmem-eval` v3, ref 56808171, 10-03 23:17; its code cells are
  byte-identical to our `solvedmem-eval` build, pulled and compared 10-04). Two draws, 30.17 and 26.87, average
  28.5, against the baseline copy's single 27.94 and the field's 25.77 ± 3.93. That is neutral on the
  leaderboard as well as offline.

**`solvedmem-truth` Save & Run pushed 2026-10-04** (`nancyadhiambo/franzen-solvedmem-truth` v1, the submit
profile: 10 games x 25 min). **Not submitted, at the user's instruction.** It checks health and the mechanism
on the real stack (the patched sandbox runs, and the NameError note and JSON fix show up in the request logs). It
cannot show a level gain: we have no earlier run of this profile, and the expected effect is ~1-2% of tokens.

**Result (COMPLETE, 25m13s; trace `data/run_traces/franzen_solvedmem_truth_v1`, without the request logs):**
- *Health: passed.* All 10 games played. Prefix reuse 94.2%, decode 634 tok/s at 8.1 running, queue ~0,
  pool peak 86%, MTP accept 2.7.
- *Outcome:* **42 levels**, 2 games won (ft09 6/6, sb26 8/8), 1,263 actions, 0.81M tokens. Per game: ar25 5, ft09 6,
  lp85 5, r11l 2, re86 5, sb26 8, sc25 2, tr87 1, tu93 5, vc33 3. There is no same-profile reference. As a sanity
  check only: Franzen's 4-pass run averaged 63.5 levels on these 10 games with ~2x the stream time per game.
- *truthfix fired:* 6 NameErrors in 3 games (ft09, r11l, re86), each carrying the fresh-namespace note. Two were
  `globals` (the model probing for earlier variables) and four were variables from earlier calls. No
  `not JSON serializable` error in any game.
- *solvedmem fired:* 40 levels recorded, 36 rules captured (90%), 11 pins applied in 9 of 10 games.

Verdict: the stack is healthy, and `truthfix` works on Kaggle. Whether it changes the score is unmeasurable at this
size.

**Submitted 2026-10-04 23:30 UTC** at the user's request, for the day's slot: `franzen-solvedmem-truth` v1, ref
**56835630**. **LB 28.86**, inside the band with 30.17 / 26.87 / 27.94, as predicted for a neutral arm. This is the pre-registered draw for truthfix stacked on solvedmem. Offline it is neutral: 47.15
against 46.71 in the rerun regime. Read the draw against 30.17 / 26.87 (solvedmem), 27.94 (baseline copy) and the
field's 25.77 ± 3.93.

## Where the public-25 score is lost, and why our eval does not play like the rerun -- 2026-10-04 (no GPU)

Over the four 2-hour runs (baseline, solvedmem v1/v2, compact) the 25-game mean is **48.78**. Every summary
score is the official scorecard formula: ar25 5/8 = 41.67 = 100·5·6/(8·9).

- **Efficiency costs nothing.** `score_run.py` on the baseline gives 99.4% cap efficiency: 7.5 of the 1,231
  points lost went to over-baseline action counts. Everything else is depth.
- **Inconsistency is the biggest pool.** Six games have all been solved deep in some run and missed in another:
  cn04 6/1/4/4, s5i5 6/2/2/1, tr87 6/5/6/1, cd82 1/6/6/6, tu93 5/9/8/8, sc25 5/4/4/6. If every game had reached
  its best-seen depth (our four runs plus Franzen's four passes), the 25-game mean would rise **+17.7**.
- **The floor:** tn36 (in our runs), wa30, sk48, g50t, lf52, bp35, su15 sit at about 1 level, ~95 points each.

**Our 120-min eval is not the rerun's regime.** The scored rerun plays ~110 games at once (concurrency 120, 532 min
per game) on ~10 streams, and the priority scheduler spends the streams across that many games for ~9 h. Our eval
plays 25 games at once for 120 min. That is the same average stream share per game (532·60·25/110 s ≈ 121 min),
but a games-to-streams ratio of 2.5 against ~11. Franzen's live v3 changes only the demo branch (pulled 10-04 and
diffed: cell 7, `n_passes=4`, nothing excluded, runtime 532·60·concurrency/110 = 483 min), which reproduces the
rerun's ratio (100 games on 10 streams):

- **Totals agree:** 104.2 levels and 46.49 per pass, against our 109 / 48.78.
- **Individual games do not.** tn36 went 7, 2, 1, 7 in his passes and 1, 1, 1, 1 in ours. Getting four 1s from his
  distribution has p ≈ 0.4%. The other direction: cn04 2.5 vs our 3.75, sc25 2.8 vs 4.75, m0r0 3.2 vs 5.0, ka59
  2.8 vs 5.5.
- **Consequence:** our eval predicts the run total, but it can misjudge any lever that changes *which* games get
  the tokens.

The faithful measurement is 8 h at 4 passes, more than the 6 h/week quota. At 2 passes (50 game-runs,
532·60·50/110 s ≈ 242 min each) it is ~4.2 h with setup, and it fits as the week's single run.

**Built and validated 2026-10-04:** `build_notebook.py --rerun` -> `<arm>-rerun/`. `_local_validate.py --all` PASSes on
12 notebooks, and executes the Save & Run branch to 50 game-runs x 242 min, 2 passes. The existing submit/eval
notebooks rebuild byte-identical. `franzen-solvedmem-truth-rerun` passed its dry run. **Pushed anyway, at the
user's choice, 2026-10-04 ~10:25 UTC** (`franzen-solvedmem-truth-rerun` v1). Only ~62 min of quota were left
(17,894 of 21,600 s used), so the run is expected to be stopped about an hour in, likely with no usable output.
The full run waits for the 10-10 00:00 UTC reset.

**Read it against** Franzen's 4 passes (`franzen_own_v3_4pass`: 104.2 levels and 46.49 per pass) and against our
own 120-min evals (109 / 111 / 108). Also read per game: does tn36 leave level 1 in this regime?

**Result (COMPLETE, 4h06m; trace `data/run_traces/franzen_solvedmem_truth_rerun_v1`, without the request logs).**
Kaggle did NOT stop the run at the quota: usage went to 33,204 of 21,600 s. A running session finishes past the
quota.

| | levels per pass | 25-game score per pass |
|---|---|---|
| **solvedmem + truthfix, 2 passes (50 in flight)** | **105, 104** | **46.28, 48.01 (mean 47.15)** |
| Franzen baseline, 4 passes (100 in flight) | 102, 106, 104, 105 | 45.80, 45.59, 47.46, 47.12 (mean 46.49) |
| our 120-min evals (25 in flight), baseline / sm / sm | 109, 111, 108 | 50.76, 50.25, 48.52 |

- *Health:* all 50 game-runs played. Prefix reuse 93.4%, decode 662 tok/s at 8.6 running, pool peak 99%, and 8
  analyzer timeouts (all near game ends).
- *Mechanism:* solvedmem recorded 194 levels and captured 191 rules (98%). Pins were applied in all 47
  game-runs that cleared a level. truthfix was not re-counted here (request logs not pulled); the demo run
  confirmed it.
- **The arm equals the baseline.** 104.5 levels against Franzen's 104.2 in the same regime. The levers are neutral,
  as predicted.
- **The regime effect is real, and our 120-min eval reads high.**
  - The six crowded passes give 104.3 ± 1.4 levels.
  - The three non-compact 120-min runs give 109.3 ± 1.5: +5 levels and about +3 score points, ~5 sd apart.
  - The faithful public-25 number for this stack is **~104 levels and ~47**.
- **Run totals are far less noisy than we assumed: sd ~1.4-1.5 levels, not ~5.** The 5.2 estimate summed per-game
  variances as if the games were independent. They compete for one GPU, so a game's gain is another's loss, and
  the totals hold steady. Consequences:
  - 2 passes per arm resolves ~3-4 levels.
  - `compact`'s 102 was a real loss (~4-5 sd), not "1.4 sd low".
  - solvedmem's 111 / 108 against the baseline's 109 is truly neutral.
- **Per game, outcomes follow the tokens the scheduler gives, and the regime moves them.** The mean is ~175k tokens
  per game in all three regimes.
  - tn36 got 96k tokens in the baseline eval (1 level) and 237k here (3.5; 6 in one pass).
  - sp80 went 231k -> 117k and 4 -> 1 levels.
  - ka59, s5i5 and cn04 also lose in the crowded regime; tu93, r11l and m0r0 gain.
  - cd82 (0 / 3 levels here, on 111k tokens, against Franzen's 6/6/6/6 on 161k) is the biggest single loss to him.
- **Implication for the score.** With the total fixed, the per-game token split is what the score turns on, and
  depth pays quadratically. Ranking games by marginal score per token is therefore a lever on the priority scheduler.
  It is not tested; Franzen tuned that scheduler.

## Lever `schedidx` -- the stream gate ranks by expected score per token. Pre-registered 2026-10-04, before any push

**Why the scheduler.** The 2-pass rerun showed per-game levels follow the tokens the gate hands out, while the
total stays fixed. `level_costs.py` rebuilds every level's token cost from `benchmark.json` (the history covers
94-97% of each run's tokens; 450 game-runs across six runs). `scheduler_replay.py` replays the gate over those
costs: 10 streams, handover only at evictions, unstarted games first.

**Replay (no GPU), 150 paired draws.** Score is the 25-game mean.

| policy | 50 in flight | 100 in flight |
|---|---|---|
| Franzen's (A + B) x C, notebook settings | 50.88 | 51.08 |
| equal split (least tokens first) | -4.20 | -4.55 |
| Franzen without the continuation term B | +1.21 | +1.41 |
| **index, 5-fold by game, horizon capped at the deadline** | **+1.63 (se 0.13, 130/150 wins)** | **+1.88 (se 0.12)** |
| oracle (true remaining cost; unattainable) | +6.36 | +7.76 |

Levels are unchanged (+0.0 / +0.2). The index moves tokens toward deeper, higher-weight levels.

**The replay's limit, stated before the run.** It does not reproduce the measured regime gap. It gives ~107
levels at 25, 50 and 100 in flight, against the measured 109 / 104.5 / 104.2. The crowded runs lose levels to
something the token model leaves out, so the +1.6 is a model estimate, not a promise.

**What.** `levers/priority_index.py` replaces `_PriorityGate._snapshot_priority`, and nothing else. The value is the
best expected score per token over horizons of 20k-320k tokens, given (level count, level, tokens spent on the
level). It comes from `levers/priority_index_table.json`: KM level costs pooled by level number, with no game
identity. Horizons longer than (deadline - now) x 75 tok/s are dropped. Unstarted games still go first. Any
exception falls back to Franzen's value, and the log carries the counters every 500 prices.

**Arm.** `franzen-solvedmem-truth-sched-rerun` = solvedmem + truthfix + schedidx, rerun profile (2 passes x 25,
242 min). Its control is `solvedmem-truth-rerun` (47.15; 105 / 104 levels), the same code without the lever.

**Decision rule.** The crowded-regime reference is six passes (ours 2 + Franzen's 4). Score: mean 46.71, sd 0.97 per
pass. Levels: 104.3, sd 1.4. The se of a 2-pass mean against it is ~0.8.
- *Mechanism first.* Both must hold: `priority index: installed` in stdout.log, and the counter lines show
  priced > 0 with 0 fallbacks. If the lever did not fire, the run says nothing about it.
- **KEEP**, and it takes the next leaderboard draw, if the 2-pass mean score is >= 48.3 (+1.6, ~2 se) and the levels
  per pass are >= 100.
- **KILL** if the score is <= 46.7 (no gain over the reference), or the levels per pass are <= 100.
- Between the two: inconclusive, one repeat when quota allows.
- Never gate on levels alone: the lever is predicted to move score, not level count.

**Pushed 2026-10-04** (`franzen-solvedmem-truth-sched-rerun` v1, Save & Run only, not submitted).
`_local_validate.py` PASSed for all 15 notebooks. Status was QUEUED at push, with the week's GPU quota already
overdrawn (33,204 of 21,600 s), so it may not start before the 10-10 reset.

**Result (COMPLETE 2026-10-05, 4h06m; trace `data/run_traces/franzen_solvedmem_truth_sched_rerun_v1`): KEEP.**

| | levels per pass | 25-game score per pass |
|---|---|---|
| **schedidx** (solvedmem + truthfix + schedidx) | **115, 111 (113.0)** | **57.12, 50.56 (53.84)** |
| control, same code without the lever | 105, 104 (104.5) | 46.28, 48.01 (47.15) |
| Franzen's baseline, 4 passes | 102, 106, 104, 105 (104.2) | 45.80, 45.59, 47.46, 47.12 (46.49) |

- *Mechanism.*
  - The counter lines show 5,500 prices with 0 fallbacks. The horizon cap engaged in the last ~20%
    (1,466 capped).
  - The `installed` line logged at import never reached the tee, so the counters are the evidence.
  - Serving is unchanged: prefix reuse 93.7%, decode 673 tok/s, 8.74M tokens.
- *Outcome.*
  - +7.1 score over the 6-pass reference (~9 se) and +8.7 levels per pass.
  - The weaker pass (50.56) beats every one of the six reference passes (max 48.01).
  - Both gates pass: score ≥ 48.3 and levels ≥ 100.
- **Far above the replay's +1.6, and above its +6.4 oracle.** The replay had already missed the crowded regime's
  ~5-level loss. The lever apparently also removes that loss: 113 levels beats even the uncrowded 120-min eval's 109.
- **Where it comes from: short games.** The index prices levels in absolute score points. A level in a 6-level game
  is worth up to 28.6 points, one in a 9-10-level game far less.
  - Franzen's fixed 8/7/5 continuation term had under-priced the short games.
  - Gains: sp80 +42.9, cd82 +33.6, sc25 +30.6, cn04 +28.6, s5i5 +28.3, r11l +20.8, ka59 +14.2, dc22 +13.4. Mostly
    L = 6 games, given ~1.5-2x the tokens.
  - Losses: su15 -26.2, tn36 -23.5, re86 -9.3, wa30 -5.4. Long games at 9 / 7 / 8 / 9 levels, down to about half their
    tokens.
  - The top three games carry +4.3 of the +6.7. The rest is a broad +2.4.
- **Caveats.**
  - One run. Its two passes differ by 6.6 points, a wider spread than Franzen's policy shows (sd ~1).
  - On the hidden 110 games, the gain depends on their mix of short and long games, which we cannot see.
- **Per the rule:** KEEP, and it takes the next leaderboard draw.

## Why our levers don't move the score -- post-mortem, 2026-10-05 (no GPU)

Rerun-regime data: 10 passes per game (Franzen's 4, control 2, schedidx 2, assay 2), 1,185 level attempts.
Scripts are in the session scratchpad. Each is one `benchmark.json` pass.

1. **A level's token cost is a property of the model, not of the harness.**
   - Crowding does not change it. 124 (game, level) pairs were cleared in both regimes: crowded / 25-in-flight
     median cost ratio 1.03, the same ~3.5k tokens per turn, the same 6 turns per cleared level.
   - It varies a lot from one attempt to the next (coefficient of variation 0.42, median 20k tokens).
2. **Most failures are tokens running out on a solvable level, not walls.**
   - 76% of the 166 level-runs where a game stopped were on a level the same game clears in another pass.
   - Walls (never cleared by any pass) are 24%, holding 3.1M of the 13.5M stuck tokens.
3. **No early lock-in.** The chance of clearing within the next 1x of the level's median cost is 54% fresh, 63% at
   1x, 46% at 2x, 39% at 3x, and only then collapses (5% at 4x, n = 21). Restarting a level only pays past ~3x, a
   65-attempt tail the scheduler already deprioritizes. So a "re-roll the level" lever is not worth building.
4. **Luck is 27% of the per-game-run level variance.** It concentrates in nine lottery games: cd82, m0r0 and sc25
   range 0-6 across the ten passes; su15 and tn36 1-7.

**So the score is (which solvable levels get enough tokens before the deadline) x (level value).** Every lever
fits that:
- **Telling or showing the model more** does not change what a level costs it. The model already clears these
  levels at ~50% per median-cost unit; information was never the bottleneck. Neutral: solvedmem, truthfix, motion
  channel, two-hypotheses, F20 / F26, and assay (which also barely fired).
- **Adding work per level** spends the fixed budget. Negative: compact (+9% tokens per action, -6 levels), F25, F27,
  reasoning-low (cutting thinking also hurts, so per-level cost sits near the model's own optimum).
- **Choosing which levels get the tokens** works: schedidx, +4.5. It is the only lever that changes no model
  behavior.

**Why our predictions missed.**
- (a) We modeled harness levers as if information were the bottleneck.
- (b) The replay is an allocation model, and it missed the regime gap and schedidx's size (+1.6 predicted, +4.5
  real).
- (c) Our noise estimate was wrong twice: sd 5 → 1.5 (Franzen's policy) → 4.3 (schedidx). That made single-run
  verdicts unreliable.
- (d) The assay's precondition was never checked on real frames. HUD/counter cells would have shown 90% to be
  unreachable before any GPU time.

**Where the headroom is inside this frame.**
- Allocation: the replay's oracle is still +5.5 to +6.6 points over the index. Capturing it needs in-run signals
  that predict a level's remaining cost, and pace failed.
- Measure candidate signals' predictive power offline first (hazard models on these 1,185 attempts), then replay,
  then build.
- Beyond the frame: tokens per level (the model's) or tokens per run (saturated) — training or a stronger model.

## G0-F -- the student-teacher gap on Flash-Next. Pre-registered 2026-10-06, before the run

**Why.** The deep-research report (`reports/Reaching 70 on ARC3 public games.md`) finds that inference-side
levers top out at ~53-56 on the public 25. It names post-training as the only route with room for +10 or more, and
gates it on this measurement. G0 v1 ran on the 27B and was a KILL (even the oracle gave only +4.3 pp progress).
This repeats it on the model we would actually train, in the harness we actually run.

**States.** `tools/g0f_build.py` uses turn-start requests from `franzen_solvedmem_truth_sched_rerun_v2`, 12 lottery
games, p0.
- Each state is rebuilt by replaying the game-run's first N-1 actions in the offline engine. ("Step N" is the
  1-based action about to be taken; the N-1 replay matches the request image cell for cell, the N replay does
  not.)
- It is kept only if the level matches and the 640x640 board image decodes to exactly the engine's board.
  **535/535 candidates were faithful.** 147 lay on a known solution path.
- Contexts: c1 consequence (engine probes), c2 this run's own completion from this board (no RESET), c3 oracle
  (the shortest completing attempt across our 32 crowded passes).

**Episodes.** `kaggle_g0f/` takes the `solvedmem-truth-sched` arm cut after the SGLang launcher, plus the G0-F
cell.
- The student is sampled twice (the noise floor); each teacher once.
- Settings: up to 4 turns, the harness's 12K cap, temperature 0.7, and the logged chat kwargs.
- Tool calls run in the arm's patched sandbox. The first `action(...)` is recorded, not executed.
- Scored offline by `tools/g0_score.py` (UNDO added to its action map).

**Decision rule** (unchanged from G0 v1, TTT_DESIGN.md §4).
- Primary reads: `progress` over all states, and `on_path` over on-path states. Floors are max(5 pp, 2x the widest
  end of the student-vs-student 90% CI).
- **VOID** if c3 clears neither read: the instrument cannot see a gap.
- **PASS** if c1 or c2 clears a floor with its CI excluding 0. Then write the Stage-1 plan: self-distillation from
  the model's own winning trajectories on NON-public games, on rented H200-class compute, kill date ~10-22.
- **KILL** otherwise. Post-training closes for this competition, and the remaining weeks go to hedged final
  selections.

**Built and pushed 2026-10-06.**
- States came from the CPU kernel `nancyadhiambo/arc3-g0f-states` (`kaggle_g0f/build_states_notebook.py`, no GPU,
  9.6 min). That moved the build off this PC, whose 8 GB of RAM had killed the first local build. The kernel
  attaches our run outputs plus dfranzen's, hknight3-0's and df-wm's for the oracle.
- Result: **163 states** (58 on-path, 105 off), **535/535 faithful** against the competition's own game files, c2 on
  80 and c3 on 161. That makes 730 episodes.
- `kaggle_g0f/_local_validate.py`: 16/16 against the stub server, the arm's real patched sandbox and the
  Kaggle-built states.
- GPU gate `nancyadhiambo/arc3-g0f-gap` v1 pushed; it runs only.

**v1 result (COMPLETE 2026-10-06; `data/run_traces/g0f_gap_v1`): KILL by the letter, but the run is broken.**
- **415 of 730 episodes failed with `URLError: Connection refused`.** All of them are the first ~400 jobs, dispatched
  in the 3 seconds before the SGLang server accepted connections; everything after 18:06 succeeded. They are
  infrastructure failures, so they are excluded, not scored as "no move".
- Scored on the 315 clean episodes (`g0_episodes_ok.jsonl`); 66 states have both student reps.

| gap vs student rep 0 | progress, 90% CI | on_path (on-path states) |
|---|---|---|
| noise (rep 1 vs rep 0) | +4.5 [-1.5, +10.6] | -5.0 [-25, +15] (n=20) |
| c1 consequence | **+10.6 [+3.0, +18.2]** | +0.0 (n=20) |
| c2 level hindsight | **+19.2 [+7.7, +30.8]** (n=26) | +15.4 [-7.7, +38.5] (n=13) |
| c3 oracle | **+19.7 [+12.1, +27.3]** | **+50.0 [+30, +70]** (n=20) |

- **The floors are inflated by the lost data.** Progress 21.2 pp and on_path 50 pp, from the noise CI at n=66 / n=20.
  c2 misses the progress floor by 2 pp on 26 states.
- **Against the 27B (G0 v1) the picture differs in kind.** There even the oracle moved progress only +4.3 with its CI
  including 0, and c2 +3.8. Flash-Next lifts progress with every context, and all three CIs exclude 0.
- **Not a verdict yet.** The pre-registered design is 163 states x 5 episodes. Completing it means re-running only
  the 415 lost episodes, with a server readiness wait and retries, then applying the unchanged rule to the full
  set. That completes the design; it does not move the floor.
- **v2 pushed 2026-10-06** (`nancyadhiambo/arc3-g0f-gap` v2), a resume run. Changes:
  - It waits for `/v1/models` to answer before dispatching.
  - It retries refused or reset calls (20 x 15 s); HTTP 4xx still raises.
  - It skips the 315 clean v1 episodes (embedded `DONE_KEYS`), leaving 407 to run.
  - The 163 states hold 149 distinct ids: some turn starts share a step, and the scorer keys by id.
- **Reading.** Merge v1-clean and v2, then run `tools/g0_score.py` on the merged file with the unchanged rule.

**RESULT (2026-10-06): PASS. c2 level hindsight clears the progress floor.**
- v2 ran 407/407 episodes with 0 errors. Merged with v1's clean 315, that is 673 unique episodes over all 149 state
  ids (`data/run_traces/g0f_gap_v2/g0_episodes_merged.jsonl`).

| gap vs student rep 0 | progress, 90% CI | on_path (54 on-path states) |
|---|---|---|
| noise (rep 1 vs rep 0) | +2.0 [-2.0, +6.0] | -11.1 [-22.2, 0.0] |
| c1 consequence | +6.7 [+2.7, +10.7] (n=149) | -3.7 [-14.8, +7.4] |
| **c2 level hindsight** | **+13.9 [+6.3, +21.5]** (n=79) | +11.6 [0.0, +23.3] (n=43) |
| c3 oracle (positive control) | +14.3 [+8.2, +19.7] (n=147) | +31.5 [+18.5, +44.4] |

- **The bar.** Floors are progress 12.1 pp and on_path 44.4 pp. c2 clears progress, with its CI excluding 0. c3 does
  too, so the instrument sees gaps and the run is not void.
- **Against the 27B (G0 v1)**, c2 went +3.8 [-1.3, +8.8] and c3 +4.3 [-1.2, +9.8]. Flash-Next turns its own later
  success into a better move about 3.5x as strongly. Under OPSD's predictive law the gap is the ceiling on what
  self-distillation can teach, and this one is not zero.
- **Caveats.**
  - The pass is narrow (13.9 against 12.1) and rests on 79 c2 states.
  - c1 (mechanics) does not clear its floor. What helps is knowing the way this level was actually won.
  - The law was shown on code generation at 8B or less; nobody has shown it on interactive play.
  - A better single move is not more levels. Stage 1's held-out play test is where that gets measured.
- **Per the pre-registration: write the Stage-1 plan.** That means self-distillation from the model's own winning
  trajectories on NON-public games, on rented H200-class compute (Flash-Next cannot be trained on the RTX PRO 6000),
  with a kill date around 10-22.
- **Written 2026-10-06: `STAGE1_PLAN.md`.** OPSD with c2 only, on community-game rollouts.
  - Gates K0 (setup), K1 (≥ 2,000 c2 states), K2 (held-out student progress ≥ +5 pp after a cycle) and K2.5 (W4A16
    keeps it).
  - K3 is the rerun profile on the public 25: ≥ 54.7 to pass, ≤ 50.7 kills.
  - Absolute rates (rescored): progress 11.4 / 13.4% (student reps), 22.8% (c2). Commit rate 77.9% (student) vs
    91.1% (c2).
  - Per committed move, c2 still leads: 25.0% vs 14.6%. K2 also gates on progress per committed move, because
    acting sooner is the SFT failure.
  - Needs a rented 8x H100 or 4x H200 node, ~$1-3k. Kill date 10-22.

## Target set 2026-10-07: >= 15 of 25 games fully won and >= 130 levels per pass. Where we stand (no GPU)

`kaggle_submission_franzen/full_wins.py` measures this over all 32 crowded passes of this stack (Franzen's code,
schedidx, df-wm).

| | mean per pass | range | passes reaching the target |
|---|---|---|---|
| full wins | 8.2 | 6-10 | **0 of 32** reach 15 |
| levels | 104.8 | 91-115 | **0 of 32** reach 130 |

- **Only 13 of the 25 games have ever been fully won, in any pass.**
  - Near-sure wins: lp85 100%, sb26 97%, ar25 97%, ft09 88%, r11l 84%.
  - Usual wins: cd82 75%, vc33 69%, tr87 66%.
  - Coin flips: tu93 44%, m0r0 44%, sc25 34%.
  - Rare: tn36 16%, cn04 3%.
  - The other 12 games never were. Five came within one level: re86 7/8, s5i5 7/8, ka59 6/7, ls20 6/7, su15 7/9.
- **Perfect consistency is not enough for 15 wins.** If every game reached its best-ever depth in every pass, a pass
  would make 150 levels and 13 full wins.
  - **130 levels is a consistency target.** It closes 56% of the gap between the mean (104.8) and best-ever (150)
    depth. Levels this model has cleared before would have to be cleared most of the time.
  - **15 wins is a capability target.** At least two games must be won that this model has never won in 32 tries.
- **No inference lever has moved either number.** schedidx's levels-per-pass gain was +4, and the never-cleared levels
  did not move under any lever (post-mortem above). Both targets need the model to change.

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
- **2026-10-07: the user can't provide rented GPUs, so Stage 1 is CLOSED.** No route to training remains before
  11-02. The 70 target (it needs the model to change) is out of reach. The work is now the strongest final pair
  from inference-side levers, whose ceiling is ~53-56 public.
- **Same day: no allocation candidate is left to build** (`scheduler_replay.py`, 150 paired draws, 50 in flight).
  - schedidx's table built on all 25 games, as shipped: **+2.27** over Franzen's gate.
  - Cross-validated by game: **+1.63**.
  - So ~0.6 of the replay gain, about a quarter, is in-sample. The live +4.0 was measured with the in-sample table,
    so expect less on unseen games. That is one partial reason the LB draws (25.70, 28.19) don't show the gain.
  - The oracle is **+6.36**. Closing that gap needs a remaining-cost predictor, which the signal study showed we
    don't have (AUC 0.61 against a 0.72 break-even).
  - The user declined using the daily LB slots for a schedidx-vs-control A/B. Without LB draws no offline gain can
    be checked on the hidden games, so further 4.2 h runs can't change the final picks.

## Public notebooks in the 28-34 band, and what 32 crowded passes say about 70-80 -- 2026-10-06 (no GPU)

**Sources.** 17 candidate public notebooks were pulled to `notebooks/public_2810/` and diffed against Franzen's
pinned notebook (`kaggle_submission_franzen/public_notebooks.py`). Their published Save & Run outputs went to
`data/run_traces/public_*` and were scored with our tools (`public_runs.py`, `walls.py`).

**The 28-34 band is Franzen's notebook plus luck.**

| kind | notebooks | finding |
|---|---|---|
| unchanged copies | juliancamilovilla, matterhorn3838 | -- |
| copies for the LB (only Save & Run or crash handling changed) | anthonyxlyu, hknight888, lizw1233, svegio, sigeward, manwithacat | -- |
| scheduler variant | shiiin9 affectify (D': A·M·C + B·φ, unstarted games priced too); amatlas ports it | 31.54 from one draw; its own simulation claims ~+1.5 |
| add-ons on Franzen | vladimiryakunin df-wm (world-model simulator, BFS, act_checked), desihnurseha kinetic-v6 (mechanics catalog), bang1850 sovereign (fallbacks) | df-wm -0.47 over 4 passes; sovereign 1 pass, 87 levels / 34.26 on 141k tokens/game, likely lost MTP to its fallbacks |
| other bases | leoprovorov fable-astra-play (a handbook plus a small layer), shiiin9 duck-plus-ours (keith's Duck, best 5.75), habanwer lexicon-view (sheetu12b, 4.17; v1's view used in 0 of 1,130 calls) | -- |

**The LB spread of identical code.**
- Franzen's notebook page shows a best of 31.47; our copy drew 27.94.
- skarin's copy drew 27.80, then **21.01** on a rerun of the same version.
- So any draw from 21 to 34 fits the unchanged notebook.

**Franzen's code, 22 crowded passes** (his 4, four public 4-pass reproductions, our control 2):
- **47.01 per pass, sd 4.00; 104.5 levels, sd 5.8.** His own 4 passes (sd 0.9) were unusually tight. Every verdict
  that used "sd ~1" was over-confident.
- schedidx (6 passes) is **+3.70 (2.3 se per pass, 2.0 se per run) and +3.5 levels**. The gain holds, at a weaker
  confidence.

**The ceiling is consistency, not capability.** Across all 32 crowded passes of this stack, every game's best-ever
depth totals **150 of 183 levels, a 76.0 score**. Only 33 levels were never cleared. The model reaches a game's best
depth rarely:
- 3%: s5i5, cn04, ls20, sk48, bp35;
- 12-16%: tn36, su15, g50t, wa30, sp80, ka59, re86.

70-80 means making the right-tail trajectories typical, on lottery levels the model demonstrably can solve.

**Model-free explorer on the levels the model fails. Benched; not worth building (+0.6).**
- **Setup.** `kaggle_submission_franzen/explorer_bench.py` runs Richard Csaky's graph explorer (his runtime's
  `explorer.py`, unchanged) on the real local engine. It reaches each level's start by replaying a recorded prefix
  and checks `levels_completed` before exploring.
- **Coverage.** All 70 frontier levels (the model clears them < 85% once it reaches them), at 20k actions or 80 s
  each, plus 21 levels at 5k.
- **Clears.** **Two: level 1 of m0r0 and of tn36.** Everything deeper held after 1k-14k distinct boards, including
  cn04 2/5/6, sp80 2-5, su15 2-8, s5i5 2-8, ka59, wa30, ls20, re86, sk48 and g50t.
- **Value.** `explorer_projection.py` chains the model's measured per-level clear rates with the explorer's clears
  (an explorer-cleared level scores ~0 itself): **+0.60** on the public 25.
- **Caveats.** Rerun budgets could be larger than 20k, but the state counts show the search space exploding. Csaky
  ran it on level 1 only, for the same reason.

## schedidx repeat run -- pushed 2026-10-05 23:2x UTC, pre-registered

`franzen-solvedmem-truth-sched-rerun` **v2**: the v1 notebook pulled back from Kaggle and pushed unchanged, so its code
cells are byte-identical to the 53.84 run. The local build differs only by a 3-line comment. It was staged from
`kaggle_submission_franzen/_repeat_sched_v2/`. GPU quota at push: 64,092 of 21,600 s; this run adds ~15,300 s.

**Read.** Pool the six schedidx-code passes (v1: 57.12 / 50.56; the assay run, inert in 47/50 game-runs: 47.35 /
48.80; plus v2's two) against the 6-pass reference of 46.71 (sd 0.97). With a per-pass sd of ~4.3, the se of the
difference is ~1.8.
- **Gain confirmed** if the pooled difference is >= +3.6 (2 se).
- **Not established** if it is < +1.8.
- Between the two: probable, still unconfirmed.

**Result (COMPLETE 2026-10-06, 4h05m; trace `franzen_solvedmem_truth_sched_rerun_v2`).**
- The repeat scored 50.54 and 49.86 (mean 50.20) with 109 and 106 levels. The lever fired (6,000 priced, 0
  fallbacks), and serving was healthy (prefix reuse 93.5%, 642 tok/s).
- **Pooled six schedidx passes: 50.71 (sd 3.37) and 108.0 levels, against 46.71 (sd 0.97) and 104.3. That is
  +4.00 points (se 1.43, 2.8 se) and +3.7 levels. CONFIRMED on the public 25** by the pre-registered bar (+3.6).
- Per game over six passes each: 6-level games +16.1, 8-10-level games -4.2. Gains: sc25 +42, ka59 +23, sp80 +23,
  m0r0 +21, r11l +17. Losses: tn36 -38, su15 -20, tu93 -15, re86 -9.

**But the leaderboard draw of schedidx (ref 56862736) is 25.70.** It is the lowest of our five draws on this stack;
the four without schedidx scored 27.94, 30.17, 26.87 and 28.86 (mean 28.46, sd 1.4). That is -2.8, about 2 sd on
our own draws or 0.7 sd on the field's copies (3.93). Inconclusive, but it does not support the public gain.
- **Ruled out: "the hidden games are harder, so the public-fitted table starves them".** `scheduler_replay.py
  --harder` scales every level's cost 1.5x / 2x / 3x with the table fitted on unscaled costs. The index still beats
  Franzen's by +1.7 to +2.2 at 50 and at 100 in flight. At 2x, Franzen's simulated score is 27.7-28.4, the LB's
  level, which fits a hidden set about twice as hard.
- **Not ruled out:**
  - (a) Noise: schedidx's per-pass sd is 3.4 against 1.0, so its LB draws should scatter more too.
  - (b) The level-count mix: the whole public gain comes from 6-level games, and longer games lose ~4 points each.
    A hidden set with fewer 6-level games would shrink or reverse it, and we cannot see that mix.
- **Next:** a second LB draw of the same code costs no GPU. For the final selection, hedge: one schedidx submission
  and one without it.

## Allocation signals -- can anything observable predict a level's remaining cost? No. 2026-10-05 (no GPU)

**Setup.**
- `kaggle_submission_franzen/signal_study.py` takes every level attempt in 7 Franzen-stack runs and makes checkpoints
  at 10k / 20k / 40k / 60k / 90k tokens into the level.
- Target: does the level clear within the next 20k tokens? Censored attempts are dropped.
- Models: game-grouped 5-fold logistic regression.
- `frame_features.py` adds board facts from `intermediate_states.pkl` (changed / new-state / game-over per action,
  peak 246 MB) for three runs. The pickles were deleted after extraction; `frame_features.json` is kept.

| features | CV AUC |
|---|---|
| base: level, level count, tokens on level (what the index knows) | 0.51 |
| + action-history signals (turns, actions per turn, tokens per turn, prior pace, clicks, repeats, resets) | 0.61 |
| + board signals (change rate, new-state rate, distinct states, actions since a new state) | 0.62 |

The strongest are a slow game so far, long thinking turns with few actions, and recent board change (positive).

**What an AUC is worth** (`scheduler_replay.py --signal-value`). A noisy oracle tilts the index, calibrated to a given
AUC, 50 in flight, paired against schedidx:

| AUC | 0.97 | 0.91 | 0.87 | 0.83 | 0.76 | 0.72 | 0.69 |
|---|---|---|---|---|---|---|---|
| score vs index | +5.6 | +5.4 | +5.1 | +3.9 | +2.0 | +0.5 | -1.6 |

**Verdict.**
- Break-even needs AUC ~0.72, and a +2 needs ~0.76. Our best observable predictor is 0.62. A weak predictor
  misdirects more than it helps, so a signal-tilted scheduler would LOSE points.
- schedidx already sits at the allocation frontier that observable information allows. The remaining oracle headroom
  (+5 to +6) is not reachable from the harness.
- Untested: deaths (the game-over state came through the pickle as a stub). It is unlikely to lift 0.62 to 0.72.

## A second idea list (persistent workspace, verification, bounded planning, evidence memory, contradiction recovery, temporal perception) -- priced 2026-10-05, no GPU

Five of the six have already been run in some form here:
- Verification and bounded planning: assay. The model wrote a step() in 5/50 game-runs, and HUD cells break the
  check.
- Evidence memory: solvedmem (neutral).
- Contradiction feedback: F20 / F27 (neutral / -8).
- Temporal perception: Franzen's animation frames and our motion channel (delivered, outcomes worse).

The untested one is the **persistent workspace**. Measured on 150 final-context transcripts (881 python calls, three
rerun-regime runs):
- Code is **10.9%** of the model's output; reasoning is 89%.
- Lines repeated verbatim from an earlier call are 36% of the code, which is **3.9% of all output**: the most a
  persistent workspace could save.
- NameErrors are 2.2% of calls; 10 of the 19 name a variable assigned earlier.

A ~4% token saving is worth roughly +1 point. One rerun-profile run of a schedidx-family arm has sd ~4.3 per pass, so
no single run can see it.

**Verdict:** no GPU for these, singly or stacked. None changes which levels get tokens, and none can cut a level's
cost by more than ~4% (see "Why our levers don't move the score").

## Lever `assay` -- simulator-checked plans on stuck levels (the user's ideas 1 + 2). Pre-registered 2026-10-05

**Why, measured first.** On the schedidx run cap efficiency is 100.1%: actions over the baseline pace cost 0
points, and all 1,156 lost points are levels never reached. 23% of tokens go to a level the game never clears
(30% before schedidx). In 236 python calls of the 10-game run, the model defined a simulator twice and never
replayed history through one. Ideas 3 (UI masking / diffs) and 4 (CNN click prior) target action efficiency or
observation. Both were measured worthless here, and `frame_diff` already exists.

My own follow-ups were priced in replay first and rejected: the game's own pace (-1.7 / -2.1 score) and
preemption of collapsed games (-0.1 to -1.3). `scheduler_replay.py --ideas` reproduces both.

**What** (`levers/assay_sandbox.snippet`, `patches/assay.patch`; the patch is the switch):
- `assay(step)` replays every recorded move of the current level through the model's `step(board, action)` and
  returns the accuracy and the first wrong cells. It costs no model tokens.
- After 60 moves on one level, a multi-action plan needs a `step()` that explains >= 90% of the level's moves
  (at least 3). The plan then runs one move per host call and stops at the first board `step()` did not predict.
- Single actions always run.
- The gate's refusal message teaches the protocol. No prompt text changes, so unstuck games see nothing new.
- `_local_validate.py` drives a fake corridor through the REAL sandbox: the assay, the refusal, single actions
  still running, the move-by-move plan, the stop at the unpredicted wall, and no change below 60 moves.

**The cost, stated before the run.** The 60-move trigger reaches 54% of never-cleared levels. It also reaches 18%
of the levels that were cleared, before they cleared: 155 such levels against 72 stuck ones in the rerun-regime
data. Every gated level pays in tokens or in single-move turns. Text and tool levers in this family have gone
neutral or negative (F20, F26, F27, compact). **Prediction: neutral to negative.** A gain needs the model to write
working simulators on stuck levels.

**Arm.** `franzen-solvedmem-truth-sched-assay-rerun` = schedidx's arm + assay, rerun profile. Control: schedidx
(53.84; passes 57.12 / 50.56; 113 levels).

**Decision rule.**
- *Mechanism.* From the per-game prompt logs: the gate refused a plan (AssayGateError) in >= 10 game-runs, and a
  `step()` was assayed in >= 5. Otherwise the run did not test the idea.
- **KEEP** if the score is >= 55.8 (+2) with levels >= 110 per pass and the mechanism fired.
- **KILL** if the score is <= 51.8 (-2) or the levels are <= 108 per pass.
- Between the two: not adopted. schedidx stays the leaderboard candidate.

**Pushed 2026-10-05** (`franzen-solvedmem-truth-sched-assay-rerun` v1, run only, not submitted). The single-notebook
`_local_validate.py` PASSed with all 8 real-sandbox assay checks. The full 18-notebook revalidation was cut off
by low memory on the PC after 3 notebooks, but this arm's patches and build are exactly the generator's output.
QUEUED at push; GPU quota was already ~48.6k of 21.6k s.

**Result (COMPLETE 2026-10-05, 4h05m; trace `data/run_traces/franzen_solvedmem_truth_sched_assay_rerun_v1`,
with the per-game prompt logs): the mechanism gate FAILED, so the run did not test the idea. Not adopted.**

| | levels per pass | score per pass |
|---|---|---|
| assay (schedidx + assay) | 100, 107 (103.5) | 47.35, 48.80 (48.08) |
| schedidx | 115, 111 (113.0) | 57.12, 50.56 (53.84) |
| control (no schedidx) | 105, 104 (104.5) | 46.28, 48.01 (47.15) |

- **Mechanism.** The gate refused a plan in 3 game-runs (rule: >= 10). A `step()` was written in 5 and assayed in 4
  (rule: >= 5). 5 of 22 assay reports reached 90%, the median was 0.61, and no plan was stopped mid-way.
  - When it fired it worked as built: "explains 3 of 62 recorded moves".
  - The first mismatch was cell (63,63), a counter or HUD cell that changes on every move. The model's mechanics
    simulator never predicts it, so 90% is nearly unreachable on games with an on-screen counter. The user's idea 3
    (mask UI elements) is the fix: assay should ignore cells that change on every move.
- **The score drop is not the lever's.** The biggest losses vs schedidx are in games where the gate never fired:
  cn04 -45, m0r0 -43, s5i5 -41, vc33 -39, dc22 -20. Below the trigger the patched `action()` is the plain one, so
  in 47 of 50 game-runs this run is in effect **a second draw of schedidx**.
- **The bigger finding: schedidx's draws vary far more than Franzen's.**
  - Its four passes: 57.12, 50.56, 47.35, 48.80 (sd ~4.3; Franzen's policy sd ~1.0). Levels: 115, 111, 100, 107.
  - Pooled: **~51.0 and ~108 levels against the reference 46.7 and 104.3: +4.3 points, +4 levels**, not the +7.1 of
    the first draw, which was lucky.
- **schedidx submitted 2026-10-05 22:19 UTC** at the user's request: `franzen-solvedmem-truth-sched-rerun` v1, ref
  **56862736**. Read it against 28.86 / 30.17 / 26.87 / 27.94 (the same stack without schedidx) and the field's
  25.77 ± 3.93. At the ~1.7:1 public-to-LB ratio, +4.5 on the public 25 is about +2.5 on the LB, inside one
  draw's noise, and schedidx draws scatter more than Franzen's.
  - Concentrating tokens on the best-paying games makes outcomes swingier. The expected gain still looks real, but
    single draws, on the leaderboard too, will scatter.

## sheetu12b — adopted as the baseline; what it does, what its runs expose, two arms pre-registered. 2026-09-27

**What it is.** `scottlegrand/taaf-flashnext-sheetu12b-0922` (public, LB 5.19; forum 743723, where its
author says "most enhancements to the harness were net negative", that 10–15 public ≈ 3–5 hidden, and
that he is moving to fine-tuning). Tufa's Duck on keithtyser's NVFP4 Flash-Next stack, unchanged
source bundle, plus runtime patches in cell 10 ("agentfix"). Switched **on**: F1 (history keeps the 2
newest board images; images estimated at a flat 120 tokens; 6144-token reply reserve), F3 (tolerant
`World model (revised):` parser; game-over no longer wipes the world model), F9 timing lines, F13
(intermediate animation frames exposed in the sandbox), F19 (one contact-sheet image of the last
action's frames), ARM P (board image upscale 4 → **12**). Switched **off** by its author: DEDUP,
LEDGER, LOOP, ACTION7, STALL, RESULT, NOIMPACT, ANIM_SUMMARY. None of the "on" set had ever been in
one of our arms. Built reproducibly in `kaggle_submission_sheet/` (upstream pinned by sha256); keith's
shipped Duck files and `serving_setup.py` hash-compare identical to `notebooks/taaf-source-stock` and
`notebooks/nvfp4-serving-stock`.

**Findings from its two runs** (`run_report.py`, `gate_from_events.py`):

1. **Its "ctx16k" never took effect.** Cell 3 sets `LOCAL_ANALYZER_CONTEXT_WINDOW=16384`, but
   `serving_setup.py:2935` persists 32768 into `taaf_setup_env.json` and cell 9 copies that over
   `os.environ` before `tool_agent.py:138` reads it at import. Both runs' setup env say 32768 and KV
   holds ~26.7 k tokens per running request. Good thing: `nvfp4_v5` really ran 16 K and lost 43% of its
   levels. Our arms delete the dead line and assert 32768 in-cell.
2. **Same starvation as `nvfp4_v4`:** 105,202 KV tokens, running **3.2** / waiting **21.6**, 250–256 gen
   tok/s, prefill 11× decode. A turn costs ~4.5 min of wall clock; a game gets a median 23–26 analysis
   steps in 2 h. Within these logs, aggregate decode is nearly flat from 3 to 5 running (and v4 → v5
   bought +6% tokens for +23% running), so more slots is a modest lever on this MoE stack.
3. **Stuck levels** (4 NVFP4-family runs, 197 level attempts): 115/122 cleared levels cleared within
   **16 analysis steps** of reaching the level; a step spent past 16 on one level clears **2.9 levels per
   100 steps against 7.5** in a level's first 16; 25/75 unfinished levels ran past 16. That matches
   743723's controlled study: stuck and successful runs diverge within a level's first moves, the goal
   judgement formed early and then defended.
4. Its F10 stall throttle (off anyway) triggers at 40 steps on one level; no game plays more than 44
   steps in total, so it could never fire.
5. 43–45% of `analyze()` calls end in `Yielded control to solver: turn_time_budget` (the 60 s yield;
   Tufa's own default in `kaggle.py`). Left alone -- `mtpspec_v1` already showed turns are time-boxed.

**Pre-registration, written before either push.** Both are Save & Run on `nancyadhiambo`, 2 h cap.

* **Arm A `sheetu12b-kvfp8`** -- `TAAF_VLLM_KV_CACHE_DTYPE=fp8`, KV bytes pinned at 5,368,709,120.
  Serving-only: the model sees byte-identical prompts. Mechanism gate, all required: KV ≥ 1.6 × 105,202
  tokens; mean running ≥ 4.5; generated tokens ≥ +15% over the baselines' 1.82 M; MTP acceptance ≥ 2.5;
  0 watchdog restarts; 25/25 finalized. PASS → submit. Predicted: KV ≈ 2×, running ≈ 5–7, tokens
  +10–30%, levels inside the 41–43 band (the lever is too small to read on levels at n=1).
  **Pushed 2026-09-27** as `nancyadhiambo/sheetu12b-kvfp8` version 1 (all four sources probed readable).
  **RESULT: dead at model init, ~5 min in, before weights loaded** (archived `data/run_traces/sheet_kvfp8_v1`):
  `NotImplementedError: Qwen3.8-Flash-Next QSA requires a BF16 main KV cache` (`models/qwen3_8_flash_next/
  nvidia/qsa.py:187`). FP8 KV is structurally impossible on this model -- which is also why upstream's
  profile is named `kv5-bf16`. The lever is deleted; `build_notebook.py` now asserts `auto` for every arm.
  Per the pre-registered contingency, arm B runs without it.
* **Arm B `sheetu12b-refresh`** (renamed from `kvfp8-refresh` once fp8 died; serving is upstream's,
  byte for byte) -- upstream + F20 (`kaggle_submission_sheet/agentfix_refresh.py`): after
  16 analysis steps on one level (and every 16 after), empty the chat history and the six per-level
  world-model keys (cross-level notes kept; sandbox `history` untouched) and tell the model so in one
  factual line. Mechanism: refresh fires on ≥ 5 games, 0 `refresh_error` events. Outcome: levels ≥ 41 →
  submit; < 38 → kill F20; in between → one repeat before deciding (per-run level sd ~2). Health gates
  (`run_report.py --arm refresh`): bf16 KV at 105,202 tokens, generated tokens within 15% of the
  baselines' 1.82 M, 0 watchdog restarts, 25/25 finalized. **Pushed 2026-09-27** as version 1.

**Arm B result, 2026-09-27** (`data/run_traces/sheet_refresh_v1`, 2 h validation): **41 levels** (controls
41 / 43), beyond each game's first 20 (controls 19 / 21), non-zero 21/25, dead-action 32.9%, level-ups/100
1.45 (more actions: 2,823 vs 2,445). Health gates all PASS. F20 fired on **9 games, once each, 0 errors**;
**2 of the 9 refreshed levels were later cleared** -- the same ~20–25% late-clear rate as the controls. Three
refreshed games ended below both controls (ka59 1 vs 2/2, re86 2 vs 3/3, sc25 0 vs 3/3 -- sc25 was stuck
before its refresh). Pre-registered rule: ≥ 41 → submit; the submission was blocked by the auto-mode
classifier and is left to the user. **Reading: F20 is neutral at n=1; it goes off in every later arm.**
Measurement bug found and fixed: every game's state file sits in `artifacts/`, so F20's and upstream's
AGENTFIX tags read `artifacts` for all 25 games (the note in the events proves 9 games).

**First real prompt measurements** (the tee'd `stdout.log`; upstream's own runs lost theirs): 1,069 model
requests in 1,025 `analyze()` calls -- the 60 s yield makes almost every call one request. Prompt tokens
p50 **21,151**, p90 23,781, **max 29,054 against a 26,112 budget**; reply tokens p50 1,296, p90 3,628, max
15,672; **6 replies cut at `finish=length`**. Request wall time p50 **177 s**, p90 232 s, 98% of each call
spent waiting on the model. The over-budget prompts fit the estimator: it charges a flat 120 tokens per
image, while a 768 px board (upscale 12) costs several hundred.

## sheetu12b round 2 — the user's experiment order, pre-registered 2026-09-27, before any push

The user's order: (1) repair memory loss, (2) chronological animation sheets, (3) control visual context
cost and measure it, (4) serving changes separately (8 vs 16 sequences), (5) GEPA only after demonstrated
gains. Each is one lever against the instrumented control, built in `kaggle_submission_sheet/` and validated
by `_local_validate.py --all` (cells 3 + 10 executed against the real Duck classes; every lever exercised).
Every arm now carries F22 (trim events), per-game timing tags and the stdout tee; F20 is off.

| arm | lever | mechanism gate (all required) | outcome |
|---|---|---|---|
| `sheetu12b-baseline` | none -- the control, now with timing logs | health | recorded; also a draw |
| `sheetu12b-memory` | F21: on a level-up the **action model only** survives, tagged `[carried from level N; re-test on this level]`; one system line separates mechanics from coordinates. GAME_OVER keeps everything (F3, unchanged) | carried on ≥ 5 games, 0 errors | **kill if levels beyond each game's first fall below every control** (`levelmemory_v24` lost exactly there, 40 → 21) |
| `sheetu12b-chrono` | F23: the sheet covers the whole last step -- `0` (before), `a.i` (original frame i of action a), `a.E` (after action a), final board black-bordered; actions listed verbatim with original coordinates; no narration. F13 keeps frames for 8 entries (was 3) | ≥ 10 multi-action sheets, 0 errors | levels |
| `sheetu12b-img1` | history keeps 1 board image instead of 2 | prompt tokens p50 ≥ 400 below the timed control | levels; `finish=length` count; request time |
| `sheetu12b-seqs8` | vLLM `max_num_seqs` 16 → 8 | running unchanged ±0.3 | **predicted identical**: running never exceeded 6 in any NVFP4 log, so neither setting binds |

Shared verdict rule (`run_report.py`): SUBMIT if levels ≥ every control; KILL if more than 3 below every
control; otherwise one repeat before deciding (per-run sd ~2 levels, so n=1 resolves only large effects).
Budget: ~2.6 GPU-h each, ~13 h for all five against ~15 h left; order = control, memory, chrono, img1,
seqs8 (the last is expected to confirm a no-op and is the first to drop if time runs short).

**Control result, 2026-09-27** (`sheetu12b-baseline` v1, `data/run_traces/sheet_baseline_v1`; compare with
`kaggle_submission_sheet/compare_runs.py`):

| run | public-25 | levels | complete games | zero-score games | actions | dead | level-ups/100 |
|---|---|---|---|---|---|---|---|
| **`sheet_baseline_v1` (control)** | **10.35** | **43** | 0 | 4 | 2,367 | 31.9% | **1.82** |
| `sheet_refresh_v1` (F20) | 9.56 | 41 | 0 | 4 | 2,823 | 32.9% | 1.45 |
| `sheetu12b_ours_0926` | 9.05 | 41 | 0 | 3 | 2,445 | 34.6% | 1.68 |
| `sheetu12b_scott_0922` | 10.02 | 43 | 0 | 3 | 2,453 | 24.7% | 1.75 |

Zero-score games are the same core every run: `g50t` and `sk48` always, plus one or two of `cd82 / cn04 /
sc25 / bp35` (sc25 cleared 3 levels in both earlier runs and 0 in the last two). No game has ever been
completed. Health gates all PASS. First timing for the control: prompt tokens p50 21,277, max 27,681;
**817 of 1,105 requests trimmed history** (median 3 messages dropped) -- the 26 K budget binds on 74% of
requests; 4 replies cut at `finish=length`; request wall p50 174 s. Three upstream-equivalent runs now
read 41 / 43 / 43 levels: the control band for the round-2 arms.

**Diagnosis toward "public 20 / 70 levels", 2026-09-27** (4 upstream-equivalent runs, 100 game-runs, 268
level attempts; `kaggle_submission_sheet/diagnose.py`, `diagnose_levels.py`, `steps_curve.py`,
`token_budget.py`):

* **The target = one more level on every game.** Adding one level to each game of the control gives 68
  levels and public ~19.4. It is beyond this harness's luck ceiling: each game's best-of-4 depth sums to
  **53 levels / public 13.75**. So the target needs levels this harness has never cleared, not consistency.
* **Efficiency is not the gap.** Cleared levels earn 91–96% of the depth ceiling; the median cleared level
  scores the capped 1.15 (at or under baseline actions); only 5% took > 2x baseline. The score is depth.
* **Two levers, quantified.** A Kaplan-Meier fit (final levels censored) reproduces reality (41.4 levels at
  the current ~23 steps/game). 70 levels needs **~46 steps/game** at today's clearing rate, or the
  per-step clearing hazard **x1.6** at 23 steps, or about 30 steps x 1.3. P(clear | reached) is 34% by 5
  steps, 51% by 8, 69% by 15, and plateaus at 79%: ~21% of levels are never cleared by this model.
* **Deep games are clock-bound.** The level a game dies on, after it has progressed, got a median of only
  **8 steps** (clears need 5–6). 26/100 game-runs levelled in the final 30 min. Level-ups by half hour:
  68 / 34 / 39 / 27. Later levels clear faster (L1 median 5 steps, L3–L5 median 4).
* **Hopeless steps.** 13% of all steps are past step 16 on one level, where the clear rate is 2.2% per
  step against ~7% early. 14/100 game-runs never clear level 1 (g50t and sk48 in every run) and burn a
  median 24 steps and 85 actions on it. F20 showed these are hard levels (a mixture), not stale context:
  refreshed levels kept clearing at the late rate.
* **Tokens are the currency.** The GPU is decode-bound (~250 tok/s whatever the concurrency; fp8 KV is
  impossible; `max_num_seqs` never binds; prefix cache has no room). **48% of generated tokens go to
  analyze() calls that do not act.** Replies > 4 K carry only 6% of tokens. Prompts are 21 K and 74% of
  requests trim history.

## sheetu12b round 3 — the stacked Milestone-2 submission, pre-registered 2026-09-27, before the push

**Target (user): public-25 score 17 by 2026-09-30.** ≈ 59–60 levels (+40% over the control's 43). The
Kaplan-Meier model puts that at ~38 steps/game, or a x1.45 per-step clearing rate, or about x1.2 of each.
**Honest projection for the stack: ~12.5–14.5 public (≈50–56 levels); 17 is well under even odds.**
Excluded on purpose: public-game-specific hints or ACTION6 bypasses (they inflate public-25 and do not
transfer to the hidden set).

`stack` = four levers, each aimed at a measured gap, each with its own mechanism event:

| lever | gap | what | mechanism gate |
|---|---|---|---|
| throttle (upstream F10, re-armed) | 13% of steps on levels past step 16 (2.2%/step) | at 16 steps on one level the game naps 2x its last step (≤ 600 s), handing its queue share to young levels; upstream's 40 never fires | naps on ≥ 5 games |
| images (F24) | the "previous" board image is usually a copy of the current one (yield re-entries) | persist 4, send the 2 newest DISTINCT previous boards, never a copy of the current board | dedupes > 0, 0 errors |
| reentry (F25) | 44% of calls are re-entries that restate the whole prompt | a re-entry's text is one continuation line + valid actions (2,717 → 278 chars); image and sheet still attached | 20–60% of calls slimmed |
| chrono (F23) | multi-action steps show only the last action's animation | the sheet covers the whole step, chronologically, final board bordered | ≥ 10 multi-action sheets, 0 errors |

`stack-mem` adds F21 if `sheetu12b-memory` clears its own gate (levels beyond each game's first ≥ 19 and
levels ≥ 40). `stack-lite` = throttle + images + chrono is the fallback. Health gates as before.

**Decision rule** (`run_report.py --arm stack`): **≥ 50 levels → submit** (control max 43, ~+3.5 sd);
44–49 → repeat once and submit if the two-run mean ≥ 46; ≤ 43 → run `stack-lite` and submit the better by
2026-09-30. The submission itself needs the user (the auto-mode classifier blocks it).
**Pushed 2026-09-27** as `nancyadhiambo/sheetu12b-stack` v1, concurrently with `sheetu12b-memory` v1.
**Submitted 2026-09-27 21:07 UTC** (user request): `sheetu12b-baseline` v1, the control (public-25 10.35 /
43 levels), submission ref 56619360. **LB 3.06.** The same policy has now drawn 3.06, 4.55 and (Scott) 5.19:
a ~2-point spread on identical code. A single leaderboard draw cannot rank these arms; public-25 offline
(9.05–10.35 across four control-equivalent runs) is the steadier instrument.

**Round-3 results, 2026-09-28** (`sheet_memory_v1`, `sheet_stack_v1`; `diagnose_stack.py`,
`diagnose_reentry.py`):

| run | public-25 | levels | beyond first | zero-score | dead | level-ups/100 | requests |
|---|---|---|---|---|---|---|---|
| **`sheet_memory_v1` (F21)** | **11.20** | **45** | **24** | 4 | **30.9%** | 1.67 | 1,115 |
| `sheet_stack_v1` | 8.83 | 39 | 19 | 5 | 33.8% | 1.48 | 1,007 |
| control band (3 runs) | 10.02–10.35 | 41–43 | 19–22 | 3–4 | 24.7–34.6% | 1.68–1.82 | 1,080–1,105 |

* **memory passes its pre-registered gate → SUBMIT** (≥ every control). 17 carries on 8 games, 0 errors.
  The gain concentrates in sb26: 7 of 8 levels (1–2 in every other run), with a carry at 6 of its 7
  level-ups -- the mechanism the lever was built for, on a game whose mechanics persist across levels.
  n=1 and one game: suggestive, not proven.
* **stack fell to 39 (verdict: fall back).** Every mechanism fired (naps on 8 games, duplicate boards
  dropped on 741 requests, 41% of calls slimmed, 472 chronological sheets / 315 multi-action, 0 errors),
  so the loss is the levers, not plumbing. Diagnosis:
  * **F25 is the culprit.** Re-entry replies grew **mean 1,905 → 2,367 tokens (+24%)**; first-call
    replies did not move (1,512 → 1,492). Without the restated prompt the model re-derives context in
    its thinking, so the same tokens bought 9% fewer requests (1,007 vs 1,105). F25 is off from here.
  * **The throttle bought nothing and cost ~2 levels.** 0 of the 8 throttled levels cleared afterwards
    (the controls' late-clear rate predicts ~2), and the requests it freed never reached other games
    (requests per game fell, 41 vs 44, under F25's longer replies). Off from here.
  * chrono (F23) and images (F24) fired as designed and did not lengthen first-call replies; their level
    effect is not separable at n=1.
* **Pre-registered fallback is superseded by the diagnosis.** `stack-lite` carries the throttle this run
  just indicted; the evidence-led next run is memory + chrono + images (no throttle, no F25).

## Phase 1 — the level atlas: why each game stops where it stops, 2026-09-28

Plan: reliability first (the model has cleared 63 levels at least once across six runs = public ≈ 17.5; the
target of 20 ≈ 68 levels). Offline, zero GPU, over `sheet_memory_v1`, `sheet_baseline_v1`, `sheet_stack_v1`,
`sheet_refresh_v1`, `sheetu12b_ours_0926`, `sheetu12b_scott_0922`. Tools in `kaggle_submission_sheet/`:
`level_atlas.py` (→ `data/run_traces/level_atlas.json`), `stall_split.py`, `pair_diff.py`, `noop_audit.py`,
`noop_counterfactual.py`, `target_list.py`, `idle_turns.py`. Memory v1 was submitted for Milestone 2 (ref 56635852).

**The atlas.** 33 (game, level) pairs are ALWAYS cleared when reached, 30 are LOTTERY (won in some runs,
lost in others), 25 are the NEVER frontier (one per game). A clear needs a median 5 analysis steps (p75 8,
p90 13).

**Three measured causes, with the public-25 value of always winning their targets** (55 targets, +16.6
total):

| cause | definition | value | where |
|---|---|---|---|
| **CLOCK** | the level got ≤ 8 steps before time ran out | **10.96** | 66 stalls; the top of the list: ft09 L5, sc25 L4, sp80 L4, lp85 L6, ar25 L5, m0r0/dc22/r11l/tr87 L3 |
| **NOOP** | a losing run repeated an action that changed nothing outside the 2-cell border | 2.85 | sb26 L2, sc25 L1, g50t L1, sk48 L1, vc33 L4, lf52 L2, s5i5 L2, dc22 L2 |
| **GOAL** | lost after ≥ 9 steps with no repeated no-op | 2.83 | r11l L2, su15 L2, ls20 L2, bp35 L2, wa30 L2 |

**NOOP, measured.** On lottery levels, losing runs repeat no-op actions far more than winners: exact no-ops
7.7% vs 1.0% of actions, border-masked 14.6% vs 5.2%. A no-op warning would have fired in 45/73 losing runs
(35/88 winning), and **69% of those losing levels' steps and 58% of their actions came after its first
repeat**. Worked example, from the game source: sc25's click pad is rows 49–59 (`sc25.py:1892`,
`(y-49)//5`). Three of four losers repeated a 4-click pattern whose last click was row 60 -- outside the pad,
a silent no-op -- for 20–30 steps; both winners clicked row 59. Every sb26 L2 loser clicked
`MOUSE(row=22, col=34)` 7–12 times with no effect; both winners clicked it once and moved on (and the
memory run then took L3–L7 at 2 steps each).

**CLOCK, measured.** Games that end on a CLOCK stall spend a mean **33–37% of their time in streaks of ≥ 3
consecutive analyze() calls that do not act** (games ending on competence stalls: 4–18%). Across all runs
those streaks are 26–28% of game time, up to 20–22 calls (~1 h) in one step. **95% of those idle calls are
a single investigation request ended by the 60 s yield** -- not errors (7–10%), not repeated snippets
(≤ 1%). Steps with 5+ calls precede a level-up no more often than 1-call steps (22–23% vs 19% within 3
steps), so per unit of clock they yield ~5x less.

**GOAL** losses have no no-op signature. The actions change the board, just not toward the goal. This is
the forum's "goal judgement formed early and defended", and the hardest class for a harness.

## Phase 3 — two levers from the atlas, pre-registered 2026-09-28, before either push

Control: `sheet_memory_v1` (45 levels, public 11.20, reliability 71% of the 63 best-observed levels; target
rows won: CLOCK 4/27, NOOP 7/17, GOAL 4/11). One lever per arm on top of memory; both validated by
`_local_validate.py --all` (11 arms PASS) and dry-run as nancyadhiambo.

| arm | lever | cause it answers | mechanism gate | watch |
|---|---|---|---|---|
| `sheetu12b-mem-noop` | F26 `agentfix_noop.py`: every executed action judged alone (border-masked, RESETs and level completions excepted); the first prompt after a step with no-ops gets one factual line naming them and how often each has done nothing on this level | NOOP (2.85) + the steps losing levels waste | lines sent on ≥ 5 games, 0 errors | NOOP target rows won; dead-action rate |
| `sheetu12b-mem-idle` | F27 `agentfix_idle.py`: after 3 consecutive non-acting calls in one step, one line asks for the best current candidate, once per step | CLOCK (10.96) | notes sent on ≥ 5 games | CLOCK target rows won; level-ups/100 and dead-action rate (the `reasoning_low_v1` risk: acting sooner can spend actions worse) |

**Decision rule** (`run_report.py --arm mem-noop|mem-idle`): versus memory's 45 levels, **≥ +4 → keep**;
+1 to +3 → one repeat before deciding; ≤ 0 → kill. The lever must also win more of its own target rows than
memory did; a level gain elsewhere with its rows unchanged is noise until repeated. Offline prediction:
F26's line fires in ~60% of losing runs on lottery levels; F27's note on roughly 1 step in 10 (~60 per run).
**Pushed 2026-09-28**: `nancyadhiambo/sheetu12b-mem-noop` v1 and `sheetu12b-mem-idle` v1, concurrently.

**Results, 2026-09-28** (`sheet_mem-noop_v1`, `sheet_mem-idle_v1`; downloaded by the user while the auto-mode
safety service was failing; figures read from `benchmark.json` / `score.json` / `stdout.log`):

| run | public-25 | levels | vs memory (45) | mechanism | verdict |
|---|---|---|---|---|---|
| `sheet_mem-noop_v1` (F26) | 10.08 | 42 | −3 | no-op lines on 22 games | **KILL** by the rule (≤ 0), inside the noise |
| `sheet_mem-idle_v1` (F27) | 8.29 | 37 | **−8** | idle notes sent | **KILL**, clearly harmful |

* **F27 hurt, as its named risk said it might.** lp85 3 → 5 and su15 1 → 3, but ar25 4 → 2, re86 3 → 2,
  sb26 7 → 1, dc22 and tr87 → 0. Same shape as `reasoning_low_v1`: acting sooner spends actions worse. The
  idle time in clock-bound games is thinking the model needs. Do not retry an act-now nudge.
* **F26 is inside the noise.** 42 levels is within the control band (41–45).
  - Won some NOOP rows: sc25 0 → 2 levels, wa30 0 → 1, s5i5 1 → 2; sb26 held at 6.
  - Lost others: sk48 1 → 0, ka59 2 → 1.
  - One run cannot separate that from luck, and the strategy (2026-09-28) gives it a second run.
* Nine runs of this harness family now span 37–45 levels.

**What is NOT being tested, and why.** Carrying the world/goal model across level-ups (`levelmemory_v24`:
−22%). A narrated animation summary (F13b: 2.57 vs 3.71 on the LB). Stripping all history images
(Scott's v3: +51% reasoning per request, −29% actions). FP8 KV (the model refuses it). GEPA: no
demonstrated gain to optimise around yet, and no GEPA code exists in this repo.

**Expectation, stated so it can be checked:** nothing here is evidence for LB 10. The realistic band
for these arms is ~5–6.5 plus noise-floor draws; the 13–19 teams are training (see "Why the top teams
score 13–19").

## Phase 4 — sandbox helpers (F28), pre-registered 2026-09-28, before any push

**Why.** Every `python` tool call runs in a fresh process, so the model re-writes anything it needs each
call. What the model writes in `sheet_memory_v1` (analysis transcripts; F22 keeps ~43 steps per game):

- **Share of output.** Tool code is **15.2%** of everything it writes (857k of 5.65M chars; thinking is 80%).
- **What the calls do.**
  - 65% re-parse `.ascii`.
  - 34% diff two frames.
  - 13% derive a tile lattice: wa30 28 calls, lp85 17, ft09 15, cn04 13, m0r0 12, tr87 12.
  - 4% write a search. These are state-space BFS with hand-rolled path reconstruction (wa30's push/carry
    search, m0r0's two-body search), and wa30's reconstruction was wrong.

Deep levels are lost to the clock (CLOCK 10.96 of the 16.6 target points), so rewritten scaffolding is
thinking the game does not get.

**What.** `kaggle_submission_sheet/agentfix_tools.py`, lever `tools`, arm `sheetu12b-mem-tools` =
memory + F28. It pastes four helpers into the sandbox bootstrap (exactly-once anchors, after F13's edits;
bootstrap 34.8k chars against Linux's 128 KiB per-argv limit) and adds one system-prompt line naming them:

| helper | what it does |
|---|---|
| `changes(before, after, border=2)` | cell count, bbox, 8-connected regions with colour transitions |
| `tiles(pitch=p, origin=None)` | one character per tile plus the pixel↔tile mapping |
| `search(start, step, goal)` | BFS over any hashable state |
| `path(grid, start, goal, passable)` | the same BFS on a grid of strings |

No game is described; the helpers compute from the board the model already has.

**Offline evidence, before any GPU.**

- **Single-frame lattice detection is unreliable.**
  - g50t, m0r0 and wa30 show no visual lattice at all: their pitch (6/5/4 px) is how far things *move*.
  - On a loose rule, ft09's 6 px sub-pitch beat its true 8 px tiles.
  - So `tiles()` claims a lattice unaided only when colour edges recur ≥ 0.75 on both axes (1 of 25 first
    boards: tu93, 3 px). Otherwise it lists candidates and asks for `pitch=`.
- **Given the pitch, it reproduces what the model derived by hand.**
  - m0r0 5 px: origin (4,4), the model's `5*i+4`, with the two bodies at tiles (9,3) and (9,7), exactly its
    A and B.
  - wa30 4 px: its 16×16 grid at (0,0).
  - g50t 6 px: phase (1,1) ≡ its (7,13).
  - The phase is a vote of object corners, excluding objects that touch the frame edge (backgrounds, HUD bars).
- **`changes`** summarises sp80's move as two 16-cell regions `b>O` / `O>b`.
- **`_local_validate.py`** (12 arms PASS) runs all four in the **real spawned Duck sandbox** on real frames
  and checks the line is in the real system prompt. On Windows it runs the same bootstrap from a file,
  because the Windows command line caps at 32,767 chars.

**Targets.** 9 games (wa30, m0r0, lp85, g50t, ft09, tu93, ls20, cn04, tr87), 19 target rows, **5.54 of the
16.63** target points, almost all CLOCK. Memory v1 cleared 15 levels on them.

**Decision rule** (`run_report.py --arm mem-tools`, control `sheet_memory_v1`):

- **Mechanism gate.** Helpers in ≥ 10% of tool calls on ≥ 5 games. The false-positive floor on memory v1
  (the model naming its own `tiles`) is 2% on 2 games.
- **Levels vs memory's 45.** ≥ +4 → keep; +1 to +3 → one repeat; ≤ 0 → kill.
- **Its own rows.** It must beat memory's 15 levels on the 9 target games, and the tool-code share must fall
  below 15.2%. A level gain elsewhere with those unchanged is noise until repeated.

**Prediction, stated so it can be checked.**

- The helpers can remove at most the ~9% of output that is lattice/diff/search code: a few percent more
  steps, not a new capability.
- The most likely outcome is **inside the noise band** (+1 to +3, or 0). A +4 would have to come from
  correctness (searches that are right the first time) on the lattice games, and the target-game line of the
  report is where that would show.

**Not pushed.** The week's GPU quota (~15.8 of 18 h used) is held for the memory confirmation run, which
comes first in the strategy's order.

**Memory confirmation — result, 2026-09-28: 34 levels, public 6.79, on code identical to v1's 45 / 11.20.**
Memory's win was one lucky draw.

- **sb26 is most of the gap.** It went 7/8 in v1 and 1/8 in v2: 6 of the 11 levels and ~3 of the 4.4
  public points.
  - Across the nine family runs sb26 alone carries 34% of the per-game level variance; sc25 carries 11% and
    ar25 7%.
  - With F21 on, sb26 reached 7, 1, 6, 1. With F21 off it reached 1, 1, 1, 1, 2.
  - So the action-model carry plausibly enables sb26's deep run *when L2 falls*.
- **F21 does not raise the average.**
  - With F21 on, the four runs average 39.5 levels (public 9.09). The five runs without it average 41.4
    (9.56).
  - Without sb26, the F21 runs average 35.8 against 40.2 for the rest. That comparison is post hoc and about
    2 sd, so it is a warning, not a verdict.
- **The noise, measured on nine runs of this family.**

  | measure | sd | range |
  |---|---|---|
  | levels | 3.4 | 34–45 |
  | public-25 | 1.3 | 6.79–11.20 |

  The run report assumed an sd of ~2. The difference between two arms has sd 4.8 levels at one run each and
  3.4 at two each.
- **What an effect must be to show at 2 sd:** ≥ 9.6 levels at one run per arm, ≥ 6.8 at two, ≥ 4.8 at four,
  ≥ 3.9 at six. Every lever so far is at or under ~4 levels.

**So every single-run verdict in this family is inside the noise.** That covers F20 (41), F26 (42), F27 (37:
not "clearly harmful", only ~1 sd under the family mean), stack (39) and memory itself. The Phase 3/4 rule
(keep at +4 on one run, measured against memory's 45) was built on a lucky draw and cannot resolve a lever of
the size we build. `mem-noop` v2 and `mem-tools` v1 are **not pushed**, because single runs of them cannot
answer their question.

**Memory confirmation pushed 2026-09-28**: `nancyadhiambo/sheetu12b-memory` v2, code cells byte-identical
to v1 (pulled and compared). It was pushed alone: this week's runs total ~16–17 GPU-h with setup, and a
full run (~2.5 h) will not fit what is left, so a run cut short by the quota costs nothing that could have
been used. Then `mem-noop` v2 (byte-identical to v1) and `mem-tools` v1.

**The two-hypotheses rule (strategy item 4) fails its offline premise and is dropped, no GPU spent.**

- **The rule.** After 8 stuck steps, ask for two competing goal hypotheses and the action that separates
  them. It assumes losers hold one goal while winners revise.
- **The measurement.** Every lottery and frontier level in the six runs (88 winning level-runs, 84 losing
  ones with ≥ 9 steps). A goal statement is read wherever the model writes one; it almost never uses the
  `Goal model:` block (9% of prompts) and puts goals inside `World model:` as `Goal hypothesis: ...`.
- **Goals are rarely written down at all.** They appear in 8% of winners' steps and 13% of losers'.
- **Losers revise about as often as winners.** New goal hypotheses come at 0.48 per 10 steps for losers and
  0.56 for winners.
- **No signal to act on.** 70% of long losses show no new goal after step 8, but that is mostly an absence
  of written goals, not a defended one.

There is no winner/loser difference for the nudge to act on. Text nudges in this family have gone neutral
(F20), noise (F26) and −8 (F27).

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
