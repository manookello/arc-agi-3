# Fix the prompt's falsehoods and hedge the finals

Prompt engineering has one productive move left on our stack, and it is small. A few lines tell Qwen3.8-Flash-Next something false about the game. The worst is the claim that every death raises `game_over`. Correcting those lines, and sending silent deaths into the failure diagnosis Franzen already wrote, is worth at best about **+1 to +2 points per public pass**. Rewording, trimming, advice blocks, worked examples and sampling changes have all measured at or below the noise, both on this stack and in the published literature. The ceiling is low for a structural reason. **94% of the 47 points we still lose per pass are levels never reached**, concentrated on about eight "lottery" games, and lifting every below-median run to the median would add only +2.6. A same-day 2-hour pair can flag only gains of about +4 or more, so it cannot confirm the correction bundle. Run the pair as a harm tripwire with pre-registered mechanism gates, and adopt the bundle if those gates pass. No public source offers a bigger inference-time lever. Every notebook scoring 28 or more on the Code tab is a Franzen copy, and the two leaders at 67-69 almost certainly post-trained. The literature's largest context lever, retained reasoning, is already on in our stack. What remains under our control, and costs no GPU, is selection. The roughly 20 daily submissions left should alternate the two finalist configurations, so that the two final picks rest on pooled evidence about the hidden games. The finalists are sched+notes and the same arm without schedidx. Schedidx's three leaderboard draws sit two points below our other draws.

## Ninety-four percent of the lost score is levels never reached

The shipping arm loses 47.1 points per public pass. We re-implemented the official formula and checked it against `final_score`: it matches all 900 rerun-profile game-runs with zero mismatches. On the shipping arm it attributes **44.2 points to levels never reached and only 2.9 to slower-than-baseline play** on levels that were cleared ([depth_variance.out](<D:/ARC AGI 3/research_notes/ARC3 score gains October update/audit_outputs/depth_variance.out>); [benchmark.json](<D:/ARC AGI 3/data/run_traces/franzen_solvedmem_truth_sched_notes_rerun4_v1/benchmark.json>)). An outside audit of Franzen's own 4-pass artifact found the same shape: **50.88 points lost to incomplete levels against 2.63 to action inefficiency** ([skarin audit](https://www.kaggle.com/code/skarin/arc-agi-3-27-80-lb-100-trajectory-audit)). Playing faster is not where the points are. Going deeper is.

The unreached levels fall into two groups that behave differently.

The first group is four **floor games**: bp35, sk48, lf52 and wa30. Between them they cost about 15.7 points per pass, yet they are nearly worthless to rescue. The score weights later levels heavily, so a second level of bp35 adds about +0.18 per pass. Schedidx already gives these games only 0.05-0.07M tokens per run, against an arm mean of 0.18M.

The second group is about eight **lottery games**, each with one "wall" level that some passes clear and others never get past. Seven other games (ar25, lp85, m0r0, r11l, sb26, tr87, vc33) already sit at or near 100 in every run ([depth_variance.out](<D:/ARC AGI 3/research_notes/ARC3 score gains October update/audit_outputs/depth_variance.out>)).

| Lottery game | Depth in the 4 shipping passes | Gain per pass if every run reached its best depth |
|---|---|---|
| cn04 | 1 / 2 / 4 / 5 of 6 | +1.48 |
| g50t | 1 / 1 / 2 / 5 of 7 | +1.43 |
| ka59 | 1 / 3 / 4 / 6 of 7 | +1.26 |
| s5i5 | 1 / 1 / 6 / 6 of 8 | +1.13 |
| cd82 | 3 / 5 / 6 / 6 of 6 | +1.08 |
| tn36 | 1 / 6 / 7 / 7 of 7 | +1.08 |
| sp80 | 1 / 3 / 3 / 4 of 6 | +0.95 |
| sc25 | 0 / 6 / 6 / 6 of 6 | +0.88 |

Converting a single stuck run is valuable. Taking s5i5 from depth 1 to depth 6 is worth about 2.2 points per pass, and a full tn36 about 3.9. The total is still bounded. Lifting every below-median run to the median adds **+2.6 per pass**. Reaching the best depth ever observed in every run would add +11.6, and nothing we have tried comes close to that.

The walls also hold most of the time across the pooled 36-pass history:

- s5i5 stopped at depth 1 in 13 of 36 runs.
- tn36 cleared 0 or 1 levels in 23 of 36.
- g50t cleared nothing in 16 of 36.

So a prompt change pays only if it changes what happens at a wall. The audit's own estimate for the best prompt fix is **at most about 1-2 points**, below the roughly 2.5-point standard error of a 4-pass comparison.

## Rewording, trimming and advice have never cleared the noise

On this stack, only allocation has produced a measured gain. Schedidx, the scheduler that ranks games by expected score per token, pooled to about **+4 points** over several draws. Its gain with notes on top is almost entirely allocation: +0.8 at equal tokens. Every lever that changed what the model reads came out neutral or negative ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>); [CLAUDE.md](<D:/ARC AGI 3/CLAUDE.md>)):

| Lever | What it changed | Result |
|---|---|---|
| truthfix | sandbox error notes | Neutral: 104.5 levels against 104.2 |
| brief + checkplan | thinking nudge, checked plans | DROP: 98 levels against 104.5 |
| seednotes | seeded cross-game lessons | −3.8 levels at equal tokens |
| rawhist + richmem | raw history text, uncut rules | −4.0 levels at equal tokens |
| temp10 | sampling temperature 1.0 | −4.2 levels at equal tokens |
| lean | removed ten repeated reminder lines | No gain (49.19 / 107 in the 2-hour eval) |

Lean is the most informative null. It fired cleanly and cut the reminder share of late-game context from **13-15% to 1.1-1.9%**. Compliance did not slip: python error rates were 8% and 15%, against 19% and 13% before. The score still did not move ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)).

Franzen reached the same conclusion: "Shorter prompts, different tones, and removing some reinsertion did not produce a consistently better result" ([Franzen write-up](<D:/ARC AGI 3/notebooks/milestone2/dfranzen/WRITEUP.md>)). rellik13 watched advice text cost him twice, **6.42 to 4.16 and 13.40 to 9.98** ([rellik13 write-up](https://www.kaggle.com/writeups/sirikilohit/arc-prize-2026-arc-agi-3-3-milestone-2)).

The outside evidence agrees:

- On AutumnBench, prompt variants moved scores by "typically Δ<0.1", and the best prompt differed by model. A "refined" prompt dropped Claude-4-Sonnet from **0.261 to 0.063**, and a tutorial cut it to 0.142 ([AutumnBench](https://arxiv.org/html/2510.19788v3)).
- On LMGame-Bench, run-to-run variability even among optimized prompts can exceed one standard deviation ([LMGame-Bench](https://arxiv.org/html/2505.15146v2)).
- Exploration instructions bought gpt-oss-120b about +2.6 pass@1. Its reasoning effort mattered roughly ten times more, from 31 to 56 ([Agents Explore but Ignore](https://arxiv.org/html/2604.17609v1)).
- Injecting an exploration summary hurt untrained small Qwen models (Qwen3-4B fell from 23.4 to 21.2) ([Explore-then-Act](https://arxiv.org/html/2605.16143v1)).
- Reasoning models' self-reflections are "predominantly confirmatory" ([First Try Matters](https://arxiv.org/abs/2510.08308)).

There is also a budget reason. Near our real budget of about 180K tokens per game, one more percent of tokens buys only **0.24-0.27% more score**. Text added to every request has to beat that flat curve to pay for itself ([Provorov handbook](https://www.kaggle.com/code/leoprovorov/fable-astra-play-arc-3-handbook-harness)).

Two kinds of text change do have evidence behind them, and both are corrections rather than additions.

**Removing statements that mislead the model.** Franzen's credited prompt gains came from fixing repeated openers that let "a previous game over or level completion... read like a fresh event", and from replacing a bare "The game is over" with a diagnosis of the death ([Franzen write-up](<D:/ARC AGI 3/notebooks/milestone2/dfranzen/WRITEUP.md>)). rellik13 summarized his fixes as "No instructions added; wrong ones removed" ([rellik13 write-up](https://www.kaggle.com/writeups/sirikilohit/arc-prize-2026-arc-agi-3-3-milestone-2)). The sharpest example comes from Shehab Anwer. His board view was read in **0 of 1,130 tool calls**, because the prompt said three times that a frame exposes "only" five fields. Correcting those lines raised use to 12-22% of calls. The cautionary half is that he saw **no visible score effect** (42 against 40 levels) ([forum 746295](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/746295)). Corrections change behavior measurably, but the score effect is too small to see.

**Feedback tied to an observed failure.** In GameVerse, a reflection written after a failed attempt raised Qwen3-VL-32B from **61.0 to 72.0** on the retry ([GameVerse](https://arxiv.org/html/2603.06656)). In Schema, removing the plan abort on a first misprediction cost **20.5 RHAE points**. Without the abort, 58% of actions were taken after a mismatch had already occurred ([Schema](https://arxiv.org/html/2609.39140)).

Retained reasoning has the strongest record of any context lever in the literature. It helped take GPT-5.6 Sol from 13.3% to 38.3% ([OpenAI](https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/)), and retaining thinking took MiniMax M2 from 64 to 87 on Tau² ([MiniMax](https://minimax.io/news/why-is-interleaved-thinking-important-for-m2)). It is **already on in our stack**:

- Franzen's notebook sets `ARC3_REASONING_HISTORY_KEY=reasoning_content` ([notebook](<D:/ARC AGI 3/kaggle_submission_franzen/baseline-eval/notebook.ipynb>)). That setting fixes the SGLang key mismatch that otherwise renders empty thinking blocks ([key-name note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/retained-reasoning-dropped-by-key-name.md>)).
- Franzen reports that removing thinking from history caused "a large regression" ([Franzen write-up](<D:/ARC AGI 3/notebooks/milestone2/dfranzen/WRITEUP.md>)).
- The model's own reasoning already fills **37-51%** of a full late-game request ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)).

Sampling is closed as well. Our temperature-1.0 arm lost 4.2 levels at equal tokens. That fits Qwen's own split: 1.0 for general thinking, 0.6 for precise work ([Qwen3.6 card](https://huggingface.co/Qwen/Qwen3.6-27B)).

## Five prompt lines tell the model something false

We audited 1,673 unique model replies, 994 openers and 1,650 tool results from 11 request logs covering 8 games. Franzen's fixes hold up: there were zero confusions about history semantics, and no stale "executed NO actions" reminder was misread as a new event. The remaining defects describe the environment wrongly or too narrowly ([audit3_out.txt](<D:/ARC AGI 3/research_notes/ARC3 score gains October update/audit_outputs/audit3_out.txt>); [audit2_out.txt](<D:/ARC AGI 3/research_notes/ARC3 score gains October update/audit_outputs/audit2_out.txt>)).

The worst is line 94 of the system prompt. It defines `game_over` as the signal of any failed attempt, "death or a limit ran out", after which "the level auto-resets" ([system prompt](<D:/ARC AGI 3/data/run_traces/_prompts_sched_notes/system_prompt.txt>)). In lives- and respawn-style games the level resets **without** the flag. The model then reasons its way out of the correct explanation. In m0r0 it wrote: "game_over was False!... So the drops didn't die from a hazard... Maybe they were BLOCKED and my whole trajectory was wrong from the beginning." In ls20 it decided an obvious respawn was "a teleport: 5 rows down and 15 cols right."

The logs contain **15 such replies across 5 of 11 logs**, including at least four multi-turn confusion episodes in m0r0, ls20 and sp80. These counts come from a regex census, so they are lower bounds. The cost runs deeper than confusion. Franzen's failure diagnosis is the one prompt mechanism with outside support (the GameVerse result above), and it fires only on the flag. **Only 24 of 100 shipping game-runs contained any automatic RESET, and none of the 994 sampled openers carried the GAME OVER guidance.** In the games that kill silently, the diagnosis never runs.

The fix has a text half and a harness half. The text half states the truth. The harness half detects the event:

1. After each action, compare the play area with the level's starting board. The play area means the cells more than 4 from the edge, which is the same band `gameplay_changed` already uses.
2. If they match, no flag fired, and the action was not UNDO or RESET, stop the rest of any batched sequence. This is Schema's abort-on-mismatch in its cheapest form.
3. Tell the model the play area returned to the level's start without a `game_over`, and that this most likely means a death or lost life.
4. Then show Franzen's existing diagnosis text, pointing it at the animation frames instead of `history[-2]`.

This adds facts, not advice, and it costs tokens only on the turns where the event occurs.

| # | What the prompt says | What the logs show | Fix | Gate metric |
|---|---|---|---|---|
| C1 | Deaths always raise `game_over` (system prompt lines 93-94) | 15 "reset but no game_over" replies; ≥4 multi-turn episodes in 3 of 8 games | True text, plus a silent-reset detector that stops the batch and runs the game-over diagnosis | Confusion replies, detector fires and false fires |
| C2 | Openers call an action a no-op when there is "no change inside the board area"; the system prompt defines `board_changed` as ANY cell | 52 of 994 openers carry guard notes; 5 conflations; 4 openers say both "not a no-op" and "no change" | Say "no change in the play area; edge cells such as a timer may still change"; never emit both notes in one opener | Conflation replies |
| C3 | "do not scan the whole board" with `.ascii` (lines 23 and 73), while nodes expose only a `boundary` polygon | 15% of replies scan `.ascii` in code anyway; 18% parse `boundary`; 38 rebuild a bounding box; about 60 discuss off-by-one crops | "Scanning `.ascii` in code is fine; never print it"; add `bbox` to segmentation nodes | Boundary-parsing and off-by-one replies |
| C4 | tools.json: snippets are "ephemeral... not saved"; line 108: functions are retained | 11% of tool calls error; 50 NameErrors; **42% of 720 retention notices are rejections** | "Variables do not persist; functions are kept if they use only their arguments, their own imports and other retained functions" | NameErrors per call; rejection rate |
| C5 | Pinned rules (600 chars) and lessons (240 chars) are hard-cut | 40% of 398 rules and 41% of 491 lessons end mid-sentence; 29 near-duplicate lesson pairs; cn04's level-1 "no overlap" rule pinned beside level 4's "overlaps are allowed" | End at the last full sentence within the same cap; dedupe lessons; label each rule with its level | Share of truncated pins |
| C6 | Opener says "step 1" while `current_frame.step` is 0 | About 2 genuine confusions | Report the frame's own counter | — |
| C8 | Typos and a merged bullet (lines 56-59) | Cosmetic | Fix | — |

The audit has blind spots. It covers 8 of 25 games, and none of the floor games, tn36 or g50t. So C1's frequency across the whole run is unknown, and Franzen's own GAME OVER text could not be checked at all. Where the C1 episodes fall matters too:

- **m0r0** is already saturated, so a fix there saves tokens, which the scheduler then hands to other games.
- **ls20 and sp80** are where a fix could move a wall.

That is why the bundle's ceiling is about 1-2 points rather than more. We considered one candidate outside the audit. It would state the actual scoring rule, replacing line 79's push for "the shortest reliable sequence". A forum member measured +28% on hidden games from that change in the 27B era ([forum 743060](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743060)). It is closer to advice than to correction, and it is a single draw, so it belongs in a later screen only if one becomes free.

## A two-hour pair is a tripwire, not a test of gain

Three older 120-minute runs scored 50.76, 50.25 and 48.52, an sd of about 1.2. Three runs pin an sd poorly, so the archive budgets up to 2.5 per run. On that basis a same-day pair difference has a standard error of 1.7-3.5, so **one pair flags only gains of about +4 or more** ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)). The correction bundle is expected to deliver half that at best. At about 4.3 points of sd per pass, a +2 lever would need roughly 20 rerun-profile passes, about 40 GPU-hours, to clear two standard errors (computed). The quota does not cover that before November 2.

There is a second gap: **no 2-hour control exists for the shipping config**. The lean screen could only be read against older, weaker configs, because the planned sched+notes-eval control was never pushed.

The workable design follows Lord Han Solo's rule: "Read low-variance metrics first... The score alone mostly shows the dice" ([Lord Han Solo write-up](https://www.kaggle.com/writeups/lordhansolo/arc-agi-3-milestone-2)). Judge a correction on whether its mechanism moved and whether the score fell, not on whether the score rose.

Before any GPU time, validate the C1 detector on the bundled offline environments for m0r0, ls20 and sp80. The classical solver provokes deaths there for free. Then replay the detector over the six shipping request logs, and add validator checks that each corrected line actually appears in the patched prompt.

The same zero-GPU slot should also replay the one new public scheduler idea, Affectify's D' slot priority, through `scheduler_replay.py`. Its authors simulate it at about +1.5 over Franzen's gate ([Affectify D'](https://www.kaggle.com/code/shiiin9/affectify-arc-31-54-in-a-single-sub); [D' port](https://www.kaggle.com/code/amatlas/dfranzen-fork-d-prime)). It belongs to the only family that has ever won here, allocation. A 2-hour eval runs in a different crowding regime from the rerun, and the archive warns that such evals "can misjudge levers that move tokens between games". D' should therefore live or die in replay, and our own scheduler refit already lost 0.5-1.5 there.

| When | Step | GPU | Pre-registered rule |
|---|---|---|---|
| 10-13 to 10-16 | Build the truth bundle (C1-C6, C8) as one lever with validator checks; test the detector offline; replay D' | 0 | Detector catches the known silent deaths with at most one false fire per game; D' survives only if it beats both gates in every replay world |
| From 10-17 (quota refresh) | Same-day pair: sched+notes-eval control, and sched+notes plus the truth bundle | about 4 h | Adopt if the mechanism gates move (fewer C1/C2 confusion replies, NameErrors and retention rejections; truncated pins near 0), compliance holds (python error rate within 1.5x, 12K-cap replies not doubled), and the treatment is within 4 points and 3 levels of control. Drop on any failure |
| 10-18 to 10-27 | If adopted, rebuild both finalists with the bundle; the control run also serves any later screen | 0-4 h | No new lever families |
| By about 10-28 | Freeze | 0 | Queues have run 6-17 h, submissions have stuck for about 3 days, and the scored-run image after the Python 3.13 switch is unconfirmed ([forum 745951](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745951); [forum 748173](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748173); [forum 745654](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745654)) |

Several candidates should not get GPU time, because each has failed on this stack or in the literature:

- **Advice blocks:** rellik13 lost to them twice.
- **Generic explore, reflect or verify prompts:** confirmatory, and they hurt small models.
- **Worked examples:** the tutorial cost Claude-4-Sonnet nearly half its score.
- **Tone or length rewrites:** Franzen found no gain, and lean showed none.
- **Presence penalty and temperature:** temp10 lost 4.2 levels.
- **Journals or compaction that replace history:** a journal that replaced history cleared **23 levels against 46** ([Provorov handbook](https://www.kaggle.com/code/leoprovorov/fable-astra-play-arc-3-handbook-harness)).
- **Model-written world models:** Franzen's largest gain in that area came from disabling his.
- **More resident context:** longhist dropped reuse from 93% to 72%.

## Final standing turns on selection, which costs no GPU

The final score comes from the other half of the 110 hidden games, played inside the same submission runs. "Private scores are calc'd at original run time. They aren't rerun" ([forum 729985](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)). Every submission already carries a private score we cannot see. Kaggle scores the better of the two we select ([competition page](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)).

That turns the final week into a selection problem, with three consequences:

1. **The best public draw of a config is mostly luck.** Identical copies of Franzen's notebook drew a mean of 25.77 with sd 3.93 ([forum 745062](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745062)). Picking finals by best public draw across configs selects on that noise.
2. **The config means are uncertain.** Schedidx won +4 offline, but its three leaderboard draws (**25.70, 28.19, 28.43**) sit below the 29.40 mean of our other Franzen-era draws ([CLAUDE.md](<D:/ARC AGI 3/CLAUDE.md>)). Its index was fit on public-game costs, and a replay with every level's cost doubled reproduces the leaderboard's level, so the hidden games appear about twice as hard per level ([run archive](<D:/ARC AGI 3/data/run_archive/README.md>)).
3. **Two independent draws from one config beat its mean by about 0.56 sd**, roughly +2.2 points (computed). Hedging across two configs keeps that bonus while covering the scheduler risk.

The practical plan is to spend every remaining daily submission as a paired experiment on hidden games. Alternate sched+notes and the identical arm without schedidx (notes, which drew 30.04) from now until November 1. That yields about ten draws each, for a standard error of about **1.8 on the difference** (computed). Pooled with the draws we already hold, that is enough to see a 3.5-point hidden-set penalty from schedidx if one exists. It is the only measurement available to us that observes the games the final is scored on.

Select one submission of each config, unless the pooled means separate by more than about 4 points. In that case, take two from the better config. Within a config, take the highest public draw. That choice costs nothing, and any luck shared between the two halves of a run carries over.

The leaderboard explains why selection, not another lever, is the realistic upside. Tufa Labs (**68.91**) and Yi-Chia Chen (**67.49**) pulled 22 points clear of third place this week. Yi-Chia climbed in four jumps over five days; Tufa jumped +12.4 in one. Neither pattern is noise, and both fit post-training:

- Yi-Chia, confirmed as Kaggle's threerabbits, builds attention-only LoRA RL on frozen 4-bit MoE weights ([forum 699126](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/699126)).
- Tufa invokes "overwhelming resources and compute" ([Tufa on X](https://x.com/tufalabs/status/2108463895128269084)).
- ARC Prize's co-founder remarks that "the model swallows the harness" ([Knoop on X](https://x.com/mikeknoop/status/2109493530465059261)).

The 40-45 band (mtg, NVARC3, the last dance, Majkel1337 at 42.66 in 16 submissions) is probably a real shift, but none of those teams has published anything. The public Code tab holds only Franzen copies and small add-ons, scoring inside his copy distribution. Its highest entries are Franzen's own page at 34.30 and copies at 33.22 and 32.38 whose scored path is unchanged ([Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard); [Digest board API](https://arc.markbarney.net/api/kaggle/arc-prize-2026-arc-agi-3/board)).

The provisional gold cutoff of **37.07** sits inside the range that best-of-many draws of a ~29-mean config can reach. On the private half, those maxima regress. A team that picks its two best public draws of such a config expects about 31-32 privately (computed). A config with a true leaderboard mean near 30, selected by config and hedged, therefore expects roughly **31-33 on the final** (computed). That sits at today's provisional silver line (31.53) and above bronze (30.18), with no new lever. Private cutoffs should fall rather than rise as the field's best-of-many draws regress, though that is an inference.

## Conclusion

The useful prompt-engineering method on this stack is not writing better instructions. It is reading the model's reasoning for places where it argues against the truth because the prompt told it otherwise. That audit costs no GPU and found the one defect with a credible path to points. It also implies a different standard of evidence. A correction cannot show a score effect at our noise floor, so it should be judged by its mechanism plus a harm tripwire, the way Franzen's and rellik13's fixes were adopted. A lever that shows no mechanism should not be judged at all.

The larger shift is in where the remaining controllable value sits. Allocation is near its limit, text is near zero, and model training is off the table. What remains is the choice of which already-scored runs represent us, and the daily submissions can measure the one open question, whether schedidx hurts on hidden games, directly on hidden games. A hedged pair of finals from a config with a true mean near 30 is a realistic silver-or-bronze position. Reaching the 40s would take something no public evidence supplies before November 2.
