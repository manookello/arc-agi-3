# Reaching seventy requires changing the model itself

No idea we can apply at inference time is likely to move the public-25 mean from about 51 to about 70 by the November 2 deadline. If every lever with evidence behind it worked as hoped, the stack would land somewhere around **53 to 56**. The realistic route to 70 is a model that clears levels in fewer tokens, which in practice means post-training. A mean of 70 needs roughly **140 cleared levels per pass**. Today we clear 108, and the best depth each game has ever reached across 32 passes sums to 150. The target is therefore to make lottery levels, which the model already solves some of the time, clear almost every time. Our own post-mortem shows why harness work stalls:

- **76% of stopped level-runs were on levels the same game clears in another pass.**
- A level's token cost is a property of the model.
- Decode is saturated at about 700 tok/s.
- The scheduler already sits at the allocation limit that observable signals allow.

The literature agrees. Two things turn "sometimes solves" into "reliably solves". The first is selection against an external signal (best-of-N, tree search, replay-validated world models), which costs 4x to several hundred times our per-action token budget. The second is training on the model's own successes. The two teams likely already above 70 on the public set (Tufa Labs at 55.89 and Yi-Chia Chen at 48.59 on the leaderboard) have disclosed nothing, though their public footprints point to post-training. Every public attempt to train Flash-Next, our three SFT adapters included, has failed, and the RTX PRO 6000 cannot train it. My recommendation has two parts:

1. Spend the scarce Kaggle quota on at most one cheap lever that should transfer to the hidden set, plus a hedged final selection.
2. If 70 stays the goal, make a single time-boxed post-training bet behind an inference-only go/no-go gate. Train on games other than the public 25 so the target stays honest.

## Seventy means 140 levels a pass from a model that already reaches 150

The baseline is well measured.

- **Franzen's code:** 22 crowded passes averaged **47.01 per pass (sd 4.00) and 104.5 levels**.
- **Our scheduler lever (schedidx):** six passes averaged **50.71 (sd 3.37) and 108.0 levels**. That is +4.00 at 2.8 standard errors, confirmed against its pre-registered bar ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)).
- **The ceiling:** across all 32 passes of this stack, each game's best-ever depth sums to **150 of 183 levels, a score of 76.0**. Only 33 levels were never cleared.
- **How rarely games reach that best depth:** s5i5, cn04, ls20, sk48 and bp35 in only **3%** of passes; tn36, su15, g50t, wa30, sp80, ka59 and re86 in 12-16% ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)).

Interpolating between 108 levels at 50.7 and 150 levels at 76.0 gives about 0.6 points per level. Reaching 70 then needs about **140 levels per pass, or 93% of everything the stack has ever cleared, every pass**, against 72% today (computed). The archive's own verdict is "the ceiling is consistency, not capability".

The scoring rule removes the other obvious source of points, which is playing faster. Clearing k of L levels caps a game at 100·k(k+1)/(L(L+1)), and finishing a level under the human baseline earns nothing extra ([scoring-law note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/arc3-scoring-law.md>)). On the schedidx run, **cap efficiency was 100.1%**: every lost point was a level never reached, not one reached slowly ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). The 76 ceiling also cannot be harvested by playing a game several times, because the competition engine blocks multi-play ([scoring-law note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/arc3-scoring-law.md>)). Whatever closes the gap has to raise the chance that a single trajectory goes deep.

It is worth knowing what 70 would buy on the leaderboard. Hundreds of one-shot copies of Franzen's notebook average **25.77 with sd 3.93** ([forum 745062](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745062)). Against his code's 47.01 per public pass, that is a public-to-hidden ratio of about 0.55. Our own unschedidx'd draws (mean 28.46) put it nearer 0.6. A public mean of 70 therefore maps to roughly **38-42 on the leaderboard as a mean**, not as a best draw (computed).

That would place us third in expectation. The band of teams at 33-36 is largely noise selection. The expected maximum of 10 to 20 draws from N(25.77, 3.93) is 31.8 to 33.1, and of 84 draws about 35.3, which is close to Lord Han Solo's **36.61 after 84 submissions** (computed; [leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard); [forum 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)). Tufa's 55.89 comes from 155 submissions, so its true mean is probably several points lower. That is still well above 42.

The hidden games also appear about **twice as hard per level**. Replaying our scheduler with every level's cost doubled reproduces the leaderboard's level ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). Scott Le Grand saw a change lift his public score from 7.6 to 13 while slightly hurting hidden ([forum 740812](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/740812)). One paper claims every public game can be reached by non-intelligent strategies ([arXiv 2605.25931](https://arxiv.org/abs/2605.25931)). The cheapest ways to "reach 70 on the public 25" are game-specific hints, bypasses, or training on public trajectories, and all of them would be worthless. The target only means something if the public 25 stay out of training and tuning.

## Harness, serving and scheduling levers are worth three to six points combined

The post-mortem of 1,185 level attempts reduces the score to one product: **which solvable levels receive enough tokens before the deadline, times what those levels are worth** ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). Four measurements support that frame:

- A cleared level costs about the same whether 10 or 25 games are in flight (median ratio 1.03).
- 76% of stopped level-runs were on solvable levels.
- There is no early lock-in. The chance of clearing within the next median cost is **54% fresh, 63% at 1x, 46% at 2x and 39% at 3x**, and only past 4x does it collapse to 5%.
- Luck explains 27% of per-game level variance, concentrated in nine lottery games.

That frame leaves three knobs: allocation, tokens per run, and tokens per level. Each has been measured.

**Allocation is at its limit.** Schedidx's +4 comes entirely from pricing short games correctly: 6-level games gained 16.1 points and 8-10-level games lost 4.2. Its first leaderboard draw was a disappointing **25.70**, inconclusive against our four other draws at 28.46 (sd 1.4) ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). An oracle scheduler would add another +5 to +6. Capturing even +2 of that needs a predictor of a level's remaining cost with AUC around 0.76, and the best predictor built from action history plus board features reaches **0.62**. Below 0.72, tilting the scheduler loses points. Another public variant that also prices unstarted games simulates at about +1.5 ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). That is the remaining scheduling upside.

**Tokens per run are nearly fixed.** Decode runs at 685, 693 and 701 tok/s with 8, 9 and 10 requests in flight. That is flat, and our peak of 944-978 already equals Franzen's published 946 ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). More time would still pay, since levels per 15 minutes run 19, 23, 18, 8, 9, 14, 7, 4 and depth is still being bought at minute 120. Other Milestone 2 winners report peak decode up to 1,159 tok/s ([forum 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)), so 10-20% more throughput may exist. At the late-run clearing rate, +15% tokens is worth about **4-6 levels, or +2 to +4 points**, if it can be had at all (computed). There is a caution from an earlier harness: a +27% decode gain from MTP bought zero extra actions there, because that harness time-boxed each turn and tokens per action rose by the same 27% ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). The Franzen stack is token-bound rather than time-boxed, so this may not repeat, but it argues for measuring before building.

**Tokens per level belong to the model.** Every lever that tried to change this was neutral or negative:

- **Cutting thinking (reasoning-low)** hurt, which suggests per-level cost already sits near the model's own optimum.
- **Eviction compaction** fired as designed, kept 1.99x the messages, and still lost 6 levels as tokens per action rose 9%.
- **A persistent workspace** can save at most **3.9% of output** (about +1 point).
- **A model-free graph explorer** cleared two first levels and nothing deeper, worth **+0.6**.
- **A "two goal hypotheses" nudge** failed before any GPU time: losers revise goals as often as winners (0.48 vs 0.56 per 10 steps).

All five are recorded in the [run archive](<D:/ARC AGI 3/data/run_archive/README.md>).

The literature's large harness gains mostly do not transfer, for reasons it states itself.

- **Retained reasoning plus compaction (Provider Adapter).** This took GPT-6 Astra from 62.7 to 99.9 with **49% fewer tokens** ([ARC Prize](https://arcprize.org/blog/astra)), and GPT-5.6 Sol from 13.3 to 38.3 ([OpenAI](https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/)). The retention half is already in our stack: Franzen keeps thinking in history because "removing it leads to a large regression" ([Franzen write-up](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)). The compaction half appears to rely on a format the frontier model was trained to consume, and our untrained version lost.
- **PRO-LONG's lossless, code-queryable log.** It adds +18 points, but only because frontier models choose to grep it in 20% of their calls ([PRO-LONG](https://arxiv.org/html/2607.20064)). In 236 Python calls, our model defined a simulator twice and never replayed history through one ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)).
- **Twin's replay-validated world model.** It lifts GPT-5.6 Sol from 61.1 to 93.3, but at **~224K tokens per scored action** ([Twin](https://arxiv.org/html/2608.14490)), against our ~300 generated tokens per action at human pace.
- **Tycho's forced world-model repair.** It scored *below* letting the actor decide, despite far more accurate models ([Tycho](https://arxiv.org/html/2607.28287)).
- **Best-of-N.** It gains about 7 points at N=4, which costs 4x the tokens ([Zhu et al.](https://arxiv.org/pdf/2506.12928)).
- **Intrinsic self-correction.** Without external feedback it breaks more right answers than it fixes ([Huang et al.](https://arxiv.org/pdf/2310.01798)).

Sergei Makarov's controlled study on this exact stack found the same pattern: consensus sampling, reasoning discipline and a replay-validated world model all scored at or below baseline ([forum 743723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723)).

The table ranks every candidate. The gain column is my judgment from the evidence above, not a measurement.

| Rank | Idea | Expected gain, public-25 mean | Evidence | Cost to test | Risk | Closes 51→70? |
|---|---|---|---|---|---|---|
| 1 | Post-train Flash-Next on its own winning trajectories (rejection-sampling fine-tune or on-policy RL), trained on non-public games | 0 to +20; P(≥+10 by Nov 2) roughly 10% | Strong in other domains; circumstantial for ARC-AGI-3 leaders; every public Flash-Next attempt negative | ~2 GPU-h inference gate, then a rented H200-class node for 1-2 weeks plus quantize/publish | Very high | The only candidate |
| 2 | Serving throughput (MTP acceptance, kernels, KV layout) | 0 to +3 | Depth still bought late in the run; our peak already matches Franzen's | Days of engineering + 2-3 runs | Medium | No |
| 3 | Scheduler refinements (price unstarted games) | 0 to +1.5 | schedidx +4.0 confirmed; variant simulates +1.5; oracle unreachable | Free replay + 1-2 runs | Medium (hidden level mix) | No |
| 4 | Cheaper model for more tokens (Ornith-1.5-35B-A3B) | Likely negative | Near Flash-Next on code benchmarks; every model step down has cost us | Weight upload + 1-2 runs | Low cost, high chance of loss | No |
| 5 | Lossless queryable log; expectation-checked action batches | 0 to +2 | +18 on frontier models; our model rarely queries history; assay family neutral | Small build + 2-4 runs | Low | No |
| 6 | Adopt a third-party fine-tune if one is published by Oct 26 | Unknown | One forum promise | 1 run | Low | Possibly; outside our control |
| 7 | Text nudges, goal prompts, summaries, restarts, reasoning caps, real-environment best-of-N | ≤ 0 | Measured neutral or negative here; literature agrees | — | — | No |

Rows 2, 3 and 5 sum, optimistically, to about +3 to +6, which takes the mean to the mid-50s. They are not independent, and each needs several runs to confirm.

## Only a model that clears levels in fewer tokens can bridge nineteen points

The remaining failure is one of judgement, not information. In **83% of stuck-versus-successful forks**, the stuck run "had already tried the action type that later turned out to be decisive… it drew the wrong conclusion about the goal" ([forum 743723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723)). That is the "knowing-doing gap" documented in Gemma2: rationales were correct 87% of the time, yet the model still took the greedy action 58% of the time and the optimal one only 21% ([Schmied et al.](https://arxiv.org/html/2504.16078)). Exploration in bandits worked only when a summarized history replaced the raw one, and only for GPT-4 ([Krishnamurthy et al.](https://arxiv.org/abs/2403.15371)). Even Twin's frontier agent reports that "the harder problem is inferring the right goal" ([Twin](https://arxiv.org/html/2608.14490)).

The one intervention shown to narrow the knowing-doing gap itself is fine-tuning on the model's own outcomes. Prompting is not it ([Schmied et al.](https://arxiv.org/html/2504.16078)). Training on one's own successes is the textbook way to turn right-tail trajectories into typical ones, and it is exactly what 70 requires. The evidence that it can deliver gains of this size:

- **Agent Q:** Llama-3 70B went from **18.6% to 67.2%** after one round of fine-tuning on 600 of its own successes, and 81.7% with the full pipeline ([Agent Q](https://arxiv.org/pdf/2408.07199)).
- **AgentPRM:** a 3B model reached 88.1% on ALFWorld ([AgentPRM](https://www.alphaxiv.org/abs/2502.10325)).
- **Holotron4 Nano:** agentic SFT plus online RL took it from 21.0% to 76.3% on OSWorld ([H Company](https://hcompany.ai/newsroom/holo4)).
- **On ARC-AGI-3 itself:** rejection-sampling SFT on the Duck's own winning trajectories took Qwen3.6-27B from 1.25 to 1.94 on the leaderboard ([forum 739047](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047)).

The leaders' footprints point the same way. Tufa Labs forked the miles, verl and slime RL stacks on 09-09 ([Tufalabs GitHub](https://github.com/orgs/Tufalabs/repositories?type=all&sort=updated)). Its best score went from 4.71 on 09-04 to 18.81 on 09-13, four days after the fork ([Tufa note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/tufa-1881-points-to-post-training.md>)). It said in July that it expected gains from "additional post-training" ([forum 717133](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133)), and it will release its code only after the competition ends ([forum 742801](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801)). None of this is confirmed.

The evidence that *we* can execute post-training by November 2 is weak:

- **Other teams' Flash-Next attempts:** blakewest's SFT on H200s, with Qwen Max and Astra as teachers, made no "meaningful improvements… finetuning with Qwen Flash Next is very difficult because it's an MoE model". AAAAAtjc built and validated an RL pipeline on a full H200 node and "did not gain any performance". He adds that the RTX PRO 6000 "can not be used for training of any ~100B model" ([forum 742835](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742835)).
- **Gains that did not hold:** Scott Le Grand's behaviour-cloning gave +2 on public games that did not carry over to hidden, and a token-down-weighting experiment collapsed into turns with no action ([forum 742835](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742835); [forum 743319](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743319)).
- **Our own record:** three LoRA adapters on Qwen3.8-27B each cut held-out loss and none beat base (v1 fell from 30.7 to 18.3 levels per pass). The test-time-training gate G0 was killed when a literal level solution improved the 27B's moves by only 4.3 points, with a CI that includes zero ([Tufa note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/tufa-1881-points-to-post-training.md>)).
- **Generalization:** cross-game RL tends to generalize within a game family rather than across dynamics, and a heavy SFT warm-up undermines domains outside the training mix ([generalization-tax paper](https://arxiv.org/abs/2601.18217)). The hidden games are novel by construction.

A stronger base model is not an escape hatch either. Nothing above Flash-Next's Artificial Analysis index of 40 fits the card at a sane precision ([model survey](<D:/ARC AGI 3/MODEL_SURVEY.md>)).

- **Holo4-27B** targets GUI operation, not rule induction, and carries a non-commercial license ([H Company](https://hcompany.ai/newsroom/holo4)).
- **Ornith-1.5-35B-A3B** is MIT-licensed and close to Flash-Next on code benchmarks (SWE-bench Pro 59.6 vs 62.5) at half the active parameters ([MindStudio](https://www.mindstudio.ai/blog/ornith-1-5-35b-a3b-benchmarks); [Qwen model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)). Every model step in this competition has moved scores in the direction of model quality, and rellik13 found a public Flash-Next fine-tune "no better per token" ([rellik13 write-up](https://github.com/LohitSiriki/arc-agi-3-milestone2-solution/blob/main/WRITEUP.md)). So a swap made for throughput is more likely to cost points than to add them.

The rules permit training: competition data may be used "for any purpose", and freely available external data is allowed. Winners must publish weights and a reproducible method ([Kaggle rules](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules)), however. Whether Flash-Next's own license is prize-eligible is still unanswered ([forum 745079](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745079)).

## Four weeks and six GPU-hours a week buy one confirmed lever

The evaluation budget is the binding constraint on everything above. A two-pass, 25-game run of this stack consumes about **15,300 s (4.25 GPU-hours)** of quota ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). At about 6 GPU-hours a week, that is roughly **five runs (ten passes) before November 2** (computed). With a per-pass sd near 4.3 against a control measured to about 0.9 standard error, the run counts are:

- a **+4** lever needs about 6 passes (three runs) to clear 2 standard errors;
- a **+3** lever needs about 12 passes, which is the entire remaining quota (computed).

The leaderboard cannot help. One draw a day with sd 3.93 resolves nothing under about 8 points ([forum 745062](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745062)). Franzen avoided this bottleneck by renting about **150 GPU-hours** on single RTX PRO 6000 instances ([Franzen write-up](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)). Without similar rented capacity, at most one of rows 2-5 in the table can be confirmed before the deadline.

That points to a sequence.

1. **Lock in the free hedge.** Use the two final scored selections on one schedidx submission and one without it, as the archive already plans. The public gain is confirmed, but its hidden transfer depends on a level-count mix we cannot see.
2. **Run a gate that settles post-training cheaply, before any training spend.** Tufa's on-policy self-distillation law says the initial gap between student and self-teacher predicts the final gain ([OPSD, arXiv 2605.30070](https://arxiv.org/abs/2605.30070); R² 0.949 on Qwen3-8B per [Tufalabs/opsd-predictive-law](https://github.com/Tufalabs/opsd-predictive-law)). Our G0 harness already measures that gap on the 27B, so porting it to Flash-Next costs about two GPU-hours of inference. Measure on community games, not the public 25. If Flash-Next's gap is no larger than the 27B's +4.3, close the training route for this competition.
3. **Only if the gap is large, make the bet.** Rent an H200-class node for one to two weeks and fine-tune by rejection sampling on Flash-Next's *own* winning trajectories. Use the same model, because Scott Le Grand reports an "impedance mismatch" when cloning another model ([forum 742835](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742835)). Keep reasoning on, skip a heavy warm-up, and draw training games from community and synthetic sets, with engine-checked level completion as the reward. Community baseline lists disagree with the engine in 201 of 249 cases, so trust only the engine's completion signal ([community-games note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/community-games-metadata-unreliable.md>)). Keep the public 25 strictly as the evaluation set. Set a kill date near October 22, which leaves time to re-quantize to W4A16, publish the weights and validate the notebook.
4. **Spend whatever quota remains on throughput only.** Do so only if a concrete +15% shows up on paper first. Drop anything that adds text or work per level.
5. **Watch for a third-party fine-tune until October 26,** when public notebook publishing closes ([Kaggle timeline](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/overview/timeline)). One forum participant has promised to release one in mid-October ([forum dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261002.txt>)).

## Conclusion

The gap from 51 to 76 is not missing capability. It is missing reliability, and the unreliability sits in the model's judgement about goals rather than in what the harness shows it. That explains a pattern that looked like bad luck. Every text, tool, memory and verification lever we built was neutral or negative, and the frontier literature records the same failures for the same reason. Fixing a knowing-doing gap takes a change to the weights or an external selector, and the selectors that work cost 4x to several hundred times our token budget per action. The question for the remaining four weeks is therefore not which harness idea to try next. It is whether Flash-Next has a large enough self-teacher gap to be worth training, and two GPU-hours can answer that.

The target needs an honest framing. A public-25 mean of 70, earned without touching the public games, maps to roughly 38-42 on the hidden leaderboard, about third place. It would also mean we had matched what the two leaders appear to have done with cluster-scale post-training. If the gate comes back small, the rational November 2 objective changes from "reach 70" to "maximize the expected hidden mean and hedge the final two selections". The decisive information, Tufa's and NVARC3's code, arrives only after the deadline.
