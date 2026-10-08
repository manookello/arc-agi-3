# What the ARC-AGI-3 Kaggle community and top teams have disclosed about high scores (as of 2026-10-06)

Method note: Kaggle discussion pages are JS-rendered, so forum threads, the official rules and overview pages, and the live leaderboard were pulled verbatim on 2026-10-06 through Kaggle's anonymous internal web API (`discussions.DiscussionsService/GetForumTopicById`, `competitions.PageService/ListPages`, `competitions.LeaderboardService/GetLeaderboard`). Forum URLs below are the canonical topic pages. Quotes are verbatim. Items marked **[speculation]** are guesses by forum members, not disclosures.

Leaderboard snapshot, pulled 2026-10-06 ([leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)): 1 Tufa Labs **55.89** (155 submissions; members Dries Smit (leader), Jeroen Cottaar, IsaiahP, Stefano Viel, dlorah, InfiniteCreativity) · 2 Yi-Chia Chen **48.59** (solo, 22 submissions) · 3 "the last dance" 39.30 (gklambauer, fses91, Mykyta Ielanskyi, Lukas Aichberger) · 4 mtg 38.33 · 5 face-of-agi 37.94 (Richard Csaky, chev) · 6 NVARC3 37.51 (CPMP, Darragh, ivan, Elad Sarafian, Gal Kaplun, Yeyin Zhu) · 7 gng 36.78 · 8 Lord Han Solo 36.61 · ranks 9 to 30 sit at 33.3 to 36.2, mostly 5 to 20 submissions each. The competition has 3,864 teams and 44,615 submissions so far.

## Q1. What have Tufa Labs and Yi-Chia Chen (and other top teams) published or said?

### Takeaway
Tufa Labs has published nothing technical since the Milestone 1 Duck write-up (July 1). They declined Milestone 2 on purpose and promise to release their final solution after the competition. The circumstantial evidence points to post-training: they forked a full RL post-training stack on 09-09, they have a self-play-RL win in another competition, and their M1 write-up predicted gains from "additional post-training". None of this is confirmed. Yi-Chia Chen (solo, #2) has disclosed nothing technical. A Hugging Face account with the same name, possibly the same person, publishes agentic-RL and SFT-data work. NVARC3 and "the last dance" also withheld their solutions.

### Cited Findings
**Tufa Labs: what is confirmed**
- Milestone 1 (06-30) won with the Duck: Qwen 3.6 27B FP8 in a Python-REPL tool loop, image plus ASCII plus segmentation perception, and "infinite play via eviction". 1.21 LB and 1.60 ± 0.45 on the public 25 (20 tries per game). The best submission also drew as low as 0.77. — [Tufa write-up, forum 717133](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133); [tufalabs.ai/research/duck-harness](https://tufalabs.ai/research/duck-harness/)
- Tufa's own lessons from M1: "The main driver of improvement throughout our harness development came from better base models and introducing multi-modality. Against our intuition, hand-crafting specific tools for the model did not help." And: "we expect this approach to scale with better small models and additional post-training." They named context management (compaction, memory) and perception as the open improvements. — [forum 717133](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133)
- The M1 Duck deliberately did **not** expose UNDO ("the model fails to use it efficiently") and capped context at 64k, trimming to 32k. "We currently do not optimally use prefix caching." — [forum 717133](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133)
- Licenses: the Duck notebook is Apache 2.0 and the code dataset is MIT (Jeroen Cottaar, 2026-08-20). — [forum 717133](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133)
- 2026-09-23, Jeroen Cottaar: "We, Tufa Labs, will not be sharing our solution on September 30 for the second milestone prize, since we worry it may not be possible to beat the best of 4000 copies… We still plan to release our final solution when the competition ends." On 09-28, asked whether they would open-source if #1 did: "No, we'd just hope their solution is very different from ours." — [forum 742801](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801)
- The Tufalabs GitHub org forked/updated an RL post-training and serving stack on **2026-09-09**: miles (a slime fork, "RL framework for LLM and VLM post-training"), verl, slime (09-03), vllm, sglang, transformers, transformer-engine, flash-attention and flashinfer. The newest repo, `tufazip` (09-30), is an enwik9 compressor and is unrelated to ARC. — [github.com/orgs/Tufalabs/repositories](https://github.com/orgs/Tufalabs/repositories?type=all&sort=updated); [Tufalabs/tufazip](https://github.com/Tufalabs/tufazip)
- The Tufalabs org also hosts `opsd-predictive-law`, "A Predictive Law for On-Policy Self-Distillation From World Feedback (ICML RLxF 2026)". It shows the initial student/self-teacher gap linearly predicts the final gain (R² 0.949 on Qwen3-8B), on LiveCodeBench only, with about 720 B200-hours. — [Tufalabs/opsd-predictive-law](https://github.com/Tufalabs/opsd-predictive-law)
- Their latest research post (07-18) is "Scaling Reinforcement Learning to the Stars": winning Kaggle's Orbit Wars with self-play RL. Nothing about ARC has been posted since 07-01. — [tufalabs.ai/research](https://tufalabs.ai/research/)
- Our 09-24 archive notes record that Tufa went 4.71 → 18.81 between the 09-09 fork and 09-13. Tufa's history includes the StochasticGoose RL-CNN agent (1st in the ARC-AGI-3 preview, 12.58%). — [local: data/run_archive/README.md §"Why the top teams score 13–19"](../../data/run_archive/README.md); [tufalabs.ai preview write-up](https://tufalabs.ai/research/arc3-winning-solution/)
- On 09-29 a forum member noticed Tufa's latest run lasted "almost 10 hours". Others attributed this to queuing and runtime obfuscation. — [forum 744365](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744365)

**Yi-Chia Chen (Kaggle /threerabbits, solo, #2 at 48.59)**
- 09-28: "I'll let everyone know my final decision… by September 29, 23:59 Taiwan time." Update: "Given the complexity of the process, I've decided not to open-source my solution for the second milestone." — [forum 742935](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742935)
- ARC Prize on X: "New ARC Prize 2026 - ARC-AGI-3 High Score 28.34% by Yi-Chia Chen (new 1st place)". By 09-29 forum members cite 36.73. — [ARC Prize X post](https://x.com/arcprize/status/2104590501915787290/photo/1); [forum 742935](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742935)
- 10-01, after the Franzen copies reached 34: Yi-Chia Chen wrote "I regret it so much 🫠", which others read as a joke. Tong Hui Kang replied: "I thought your advantage has been a significantly better finetuned model, given your experience in dataset construction and finetuning." **[speculation by Tong Hui Kang, not confirmed]** — [forum 744545](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744545)
- A Hugging Face user "Yi-Chia Chen (ycchen)", GitHub `ycchen-tw`, publishes: an article "Agent-Factory-3: Training GPT-OSS-120B with Agentic RL on 4×H100"; models `gpt-oss-120b-dflash` (a speculative-decoding draft) and `gpt-oss-120b-e100-reap-merged3` (a REAP-pruned 95B); and datasets `nemotron-deepseek-sft-mix(-v2)` (17.9M/2.47M rows) and `Crystal-Math-Preview` (RLVR math). Nothing ARC-AGI-3-specific is public there. **Identity with the Kaggle competitor is NOT confirmed**; the Taiwan time zone and the name match. — [huggingface.co/ycchen](https://huggingface.co/ycchen)

**Other top teams**
- NVARC3 (CPMP and others, NVIDIA; ARC Prize 2025 winners): "I don't think we will share either… We will open source our code at the end of competition if we end up in gold." Also: "We only use publicly available code/models." — [forum 742801](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801); [forum 739186](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739186)
- On self-generated synthetic games, CPMP (09-24): "It never was considered as external data in past competition… we generated a large dataset last year and won arc agi2 competition with it. We shared it with our solution, after competition deadline." — [forum 742940](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742940)
- "the last dance" (Florian Sestak, per Tong Hui Kang) does not intend to open-source. — [forum 742935](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742935)
- Mostik.AI held #1 in early September. A team tweet described "12 PhDs" working on it, which prompted a rules complaint. They stopped submitting after 09-06. — [forum 739186](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739186)
- Lord Han Solo (M2 #2, 23.84; now 36.61 after 84 submissions) published no write-up. His M2 kernel returns 404 since 10-02. — [forum 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792); [local: notebooks/milestone2/README.md](../../notebooks/milestone2/README.md)
- face-of-agi (Richard Csaky) is now at 37.94, up from 20.00 at M2. I found no public write-up; our local copy shows a custom vLLM "arena" fork with int4 KV and 33 live games. — [local: notebooks/milestone2/README.md](../../notebooks/milestone2/README.md)

### Inferences
- The gap from Tufa (55.9) and Yi-Chia (48.6) down to the Franzen-copy cluster (31 to 37) is about 1.5x. Both leaders built their lead before the M2 serving tricks went public, and both held it after 10-01. That argues their edge is not the public serving/context recipe. It fits post-training on a model that fits the card, at cluster scale. This remains inference: no top team has confirmed training.
- Expect Tufa's and NVARC3's code only after 11-02. Nothing from the top two will be public before the final deadline.

### Gaps
- No primary statement from Tufa or Yi-Chia Chen on model, quantization, training or harness since M2. Tufa's X feed and MLST episodes were not retrievable (X is JS-gated).
- I could not retrieve the HF article "Agent-Factory-3" (404), and could not confirm that HF `ycchen` is the Kaggle competitor.
- I found no arcprize.org blog post for Milestone 2 (URL guess 404). Winners and amounts come from Kaggle and secondary search snippets.

## Q2. What do the Kaggle threads say works and what doesn't (including training and distillation claims)?

### Takeaway
The public consensus is that inference engineering was the 2026-09 unlock: the stronger Qwen3.8-Flash-Next, 4-bit weights, FP8 KV, prefix-cache-friendly blockwise trimming, 128K context, and few live streams plus a priority scheduler. Removing *misleading* harness text came next. Adding advice text, executable world models, consensus voting, summaries and higher-res images mostly failed. Every public training report is a failure or a small gain that didn't transfer, mainly because Flash-Next (about 125B MoE) cannot be trained on the 96 GB card. Nobody has published a large SFT, RL or distillation gain.

### Cited Findings
**What worked (published, with numbers)**
- Model upgrades dominate. Franzen: "Each switch [Qwen3.6-27B → 3.8-27B → 3.8-Flash-Next] brought a substantial improvement." rellik13: Flash-Next was "the first clear jump" (0.99 → 3.81). Ya Xu: Qwen3.8-27B gave "a consistent 2x score on the local 25". — [Franzen WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md); [rellik13 WRITEUP](https://github.com/LohitSiriki/arc-agi-3-milestone2-solution/blob/main/WRITEUP.md); [forum 735243](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/735243)
- Memory, not decode, was the binding constraint. rellik13 found his KV pool "91-97% full and requests queued for cache space". FP8 KV plus longer history (trim 37k→27k became 57k→45k) took him from 14.49 to 22.53 with no prompt changes: "At this context budget, the agent's own recent history is worth more than any instruction I could add." — [forum 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792); [rellik13 WRITEUP](https://github.com/LohitSiriki/arc-agi-3-milestone2-solution/blob/main/WRITEUP.md)
- Side by side, all three M2 winners use FP8 E4M3 KV and pools of 1.0 to 1.4M tokens. Franzen: 139K/131K context, 10 streams. Lord Han Solo: 147K/127K, 14 streams. rellik13: 69K, 16 streams plus a 48 GB host tier. Peak decode is 946 to 1,159 tok/s. Temperature 0.6 to 0.7. — [Tong Hui Kang's comparison, forum 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)
- Franzen's key changes:
  - Trim hysteresis: drop about 59k at once, which gave 93.4% prefix reuse.
  - Mamba-checkpoint retention patch for SGLang; calibrated, image-aware token estimates.
  - A priority scheduler (P = (A+B)·C, with C calibrated on 725 level attempts).
  - Animations exposed as REPL variables ("the strongest benefit" of the perception changes); 10× board images (the biggest image gain); diff and death images; `frame_diff()`.
  - UNDO exposed ("large improvement" on the competition set, combined with other changes); persistent model-written functions; no-op/stale/terminal action guards.
  - The structured world model disabled entirely: the largest gain in that area.
  - Keeping the model's thinking in history: "removing it leads to a large regression".
  
  He did no training, only about 150 rented RTX PRO 6000 hours of inference testing. — [Franzen WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)
- Stop misleading the agent. rellik13 renamed ACTION7 to UNDO, changed "The game is over" to "Level restarted", and deleted the "ignore the bar" line. Result: "No instructions added; wrong ones removed." Solved-level memory (the agent's own rule pinned in the system prompt) was "the only text addition that helped (+2.8)". Wang's sandbox, segmentation and prompts took him 9.96 → 13.40. His cleared levels used a median 0.8× the baseline actions. — [rellik13 WRITEUP](https://github.com/LohitSiriki/arc-agi-3-milestone2-solution/blob/main/WRITEUP.md); [forum 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)
- Official docs define ACTION7 as "Simple undo action". Naming it UNDO helped one forum member's best score. — [forum 742477](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742477)
- Concurrency saturates above about 16 requests on the card (Fususu, 09-07). — [forum 739938](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739938)
- Tong Hui Kang (10-01): he found the serving lever only after encountering "a REAP Qwen3.8 model… It feels like an entire untapped area to explore." xz uses NVFP4 KV with "very little NLL penalty". — [forum 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)

**What didn't work (published)**
- Sergei Makarov ran a controlled one-layer-at-a-time study (09-26/27). Consensus sampling, a reasoning-discipline block, higher-res images, and "an executable world model with replay validation and search-based planning" all scored at or below baseline. The model "largely ignored" the world-model scaffold, and its simulators rarely beat a "nothing changes" predictor on unseen transitions. In 83% of stuck-vs-successful forks, the stuck run "had already tried the action type that later turned out to be decisive… it drew the wrong conclusion about the goal". His reading: the remaining lever "appears to be the model itself, or training". — [forum 743723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723)
- rellik13's failures:
  - Prompt advice and summaries (6.42→4.16, 13.40→9.98).
  - Fresh-context restarts of stuck levels; temperature 1.0; an assumptions ledger.
  - Pruning a quarter of the experts ("more room, worse play").
  - Swift 1.5, a public Flash-Next fine-tune: "No better per token and about 35% slower to decode".
  - A LoRA on Qwen3.8-27B (Kaggle TPU), trained on an open game pool: "it scored badly".
  
  — [rellik13 WRITEUP](https://github.com/LohitSiriki/arc-agi-3-milestone2-solution/blob/main/WRITEUP.md)
- Franzen's failures: summarization (inserted or replacing context), composite animation images, prescriptive verification, extra guards, and elaborate priority rules. — [Franzen WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)
- gedouluhui (Qwen3.8-27B era) rejected T=0.3 (exploration collapsed, 12→8 games progressed) and an archetype playbook (premature classification). Writing the true scoring rule into the prompt gave +28% on hidden (1.12→1.43). — [forum 743060](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743060)
- Fususu: 5-role multi-agent pipelines cost "5× the LLM calls". Strategy libraries add game-specific bias. Training on his own human play "could only play that specific game". — [forum 739938](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739938)
- A team (NVIDIA-AVO style ideas) "haven't seen them beat our current harness yet" (09-07). Scott Le Grand says frontier coding agents "spin in circles or gold plate the harness". — [forum 737617](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/737617); [forum 741839](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/741839)
- DeepSeek-V4-Flash on the card: "decoding speed is low. And the vision not work", and it did not beat Flash-Next. — [forum 742788](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742788)

**Training, distillation and RL reports (every public one)**
- blakewest (09-30) trained on H200s with SFT, using Qwen Max **and Astra** as teachers. He tried synthetic variants of ls20/cd82, stall-point and periodic teacher-move SFT, several learning rates, and both Flash-Next and 3.8-27B: "No permutation of these has been able to make meaningful improvements… finetuning with Qwen Flash Next is very difficult because it's an MoE model." — [forum 742835](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742835)
- AAAAAtjc (09-24): "I successfully built and validated rl training pipeline of Qwen 3.8 Next Flash based miles, but I did not gain any performance… I used a full H200 node. rtx 6000 pro can not be used for training of any ~100B model." — [forum 742835](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742835)
- Scott Le Grand: behaviour-cloning his own Qwen 3.6 27B traces gave "a two-point jump on the public games but it didn't translate" to hidden. A LoRA gave +2 public. "You have to behaviorally clone from the same model or there's some sort of impedance mismatch." — [forum 742835](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742835); [forum 742801](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801); [forum 732854](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854)
- manas joshi (09-02) ran STaR/rejection-sampling LoRA SFT on the Duck's own winning Qwen3.6-27B trajectories: LB 1.25 → 1.94, with the gain seen on the leaderboard and not locally. Caveats: "Naively scaling the data hurt… Curation > quantity" and "Base-model-specific". — [forum 739047](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047)
- wkdrbwnd1 (09-25) fine-tuned a small adapter on 31 trajectories from 20 public games. Selectively down-weighting game-specific reasoning tokens to 0.1 caused a "no tool call" collapse: 1,474 of 4,767 turns produced no action, and the average fell 25.07 → 4.99 versus uniform 0.3 weighting. — [forum 743319](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743319)
- On distilling from Astra: OpenAI's Terms of Use prohibit "Use Output to develop models that compete with OpenAI", which makes released weights risky (Nikolai Nedovodin, 09-30). — [forum 742835](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742835)
- **[speculation]** Scott Le Grand (09-29): "I think they're just throwing more HW at distilling solutions into a tractable model like flash-nvp4… poor person's RSI by running the solver multiple times and then distilling in the best behavorial solutions." Other members guessed distillation from QwenMax and behaviour cloning on public plus synthetic games. — [forum 743952](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743952); [forum 744365](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744365)

**Frontier references (context, not Kaggle-legal)**
- GPT-6 Astra scored 62.7% on Semi-Private with the Standard harness ($26K) and 99.9% ($19K) with a Provider Adapter harness that "preserves opaque reasoning state between requests and uses compaction". — [arcprize.org/blog/astra](https://arcprize.org/blog/astra)
- NVIDIA AVO (08-21) took Claude Opus 5 from 30.2% to 100.00 RHAE on the 25 public games (all 183 levels) by changing the harness (memory, tools, feedback, recovery). — [NVIDIA blog](https://developer.nvidia.com/blog/nvidia-avo-reaches-100-on-arc-agi-3-demonstrating-a-frontier-level-general-purpose-architecture-for-long-horizon-autonomous-agents/)

### Inferences
- The public recipe is near-saturated. All three M2 winners converged on the same serving shape, and hundreds of copies average 25.77. Remaining public levers: a larger and better-cached context (FP8 KV, Mamba-state retention), the retained-reasoning/compaction idea (Astra 62.7→99.9), and removing misleading text.
- Every public training report is negative or small. They share one confound: training the 27B, or using a teacher from another family. No one has publicly reported on-policy, same-model training of Flash-Next at scale, which is the regime the top two teams likely have access to.

### Gaps
- No public ablation isolates the gain of UNDO, 128K context or the priority scheduler alone on the hidden set.
- No public report of successful RL or SFT on Qwen3.8-Flash-Next for ARC-AGI-3.

## Q3. Rules: training data, timeline (is there a Milestone 3?), code release, compute

### Takeaway
There is **no Milestone 3**. M2 (09-30) was "the second (and final) milestone".
- **Dates:** entry and team-merger deadline Oct 26 (public kernel publishing also closes Oct 26); final submission deadline **Nov 2, 2026 23:59 UTC**; winners announced Dec 4.
- **Training data:** freely and publicly available external data and pre-trained models are allowed, and nothing in the rules forbids training on the public 25 or community games. Chollet says the public games are a "demonstration set", not meant as training data.
- **Code release:** winners must release under CC-BY 4.0 (Kaggle) and provide a reproducible methodology including training details. Whether the Qwen Community License is acceptable remains unanswered.

### Cited Findings
- **Timeline:** Start Mar 25; M1 June 30 (optional); M2 Sept 30 (optional); **Entry Deadline Oct 26; Team Merger Deadline Oct 26; Final Submission Deadline Nov 2, 2026; Winners announcement Dec 4**. All at 11:59 PM UTC. — [Kaggle Timeline](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/overview/timeline)
- Competition metadata via the API: deadline `2026-11-02T23:59:00Z`, `kernelsPublishingDisabledDeadline` **2026-10-26T23:59Z** (public notebook publishing closes a week before the end), `maxDailySubmissions` 1, `numScoredSubmissions` 2 (two final selections), `leaderboardPercentage` 50, `maxGpuRuntimeMinutes` 540, `witholdFinalLeaderboardUntilItHasBeenVerified` true. — [Kaggle competition page](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
- arcprize.org gives Nov 2 for submissions, **Nov 8 "Papers due"** (paper track) and Dec 4 for results. — [arcprize.org/competitions/2026](https://arcprize.org/competitions/2026)
- "The second (and final) milestone prize will end September 30th." (Greg Kamradt, 07-13) — [forum 725002](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/725002)
- **Prizes (Kaggle, binding):**
  - Final Leaderboard: $40K / $15K / $10K / $5K / $5K.
  - Milestones 1 and 2: $25K / $7.5K / $5K each.
  - Grand Prize $700K if any team reaches 100%.
  - "participants eligible for a prize will be removed from the competition if they do not open source their solutions."

  — [Kaggle Prizes](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/overview/prizes). arcprize.org lists the M1/M2 2nd and 3rd prizes as $10K/$2.5K, which conflicts. Kaggle's figures match Greg's "$37.5K" M1 total. — [arcprize.org ARC-AGI-3](https://arcprize.org/competitions/2026/arc-agi-3); [forum 725002](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/725002)
- M2 winners: Daniel Franzen 27.89 ($25K), Lord Han Solo 23.84, rellik13/Lohit Siriki 22.53. All three run the Duck on TAAF with Qwen3.8-Flash-Next. — [forum 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)
- **Winner license (Kaggle Rules §5):**
  - "license your winning Submission and the source code… under CC-BY 4.0".
  - §5.a.1.a: "Submissions are required to have open source system, open source model, and open source weights/parameters, as defined in the checklist from the Open Source AI definition".
  - §5.a.3: "In the event that input data or pretrained models with an incompatible license are used… you do not need to grant an open source license… for that data and/or model(s)".
  - §5.b: winners may be required to give a description "where one must be able to reproduce the approach… architecture, preprocessing, loss function, training details, hyper-parameters" plus a code repository.

  — [Kaggle Rules](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules)
- arcprize.org instead says authored code must be "under a permissive public domain license (eg. CC0 or MIT-0)", third-party components "at least, an open source license which allows public sharing", and "Participants must open source their solutions before receiving official private evaluation scores". This differs from Kaggle's CC-BY 4.0. — [arcprize.org/competitions/2026](https://arcprize.org/competitions/2026)
- **Open question:** is Qwen3.8-Flash-Next (Qwen Community License 1.0, not OSI-approved) or NVIDIA's NVFP4 build (NVIDIA Open Model License) prize-eligible under §5.a.3? Asked 10-02, 10-04 and 10-05; **no host reply as of 10-06**. — [forum 745079](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745079); [forum 745837](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745837)
- **External data (§6):** "You may use data other than the Competition Data… [it must be] publicly available and equally accessible… at no cost… or satisfies the Reasonableness criteria". Purchasing data costing more than a prize "would not be considered reasonable". Code Requirements: "Freely & publicly available external data is allowed, including pre-trained models". — [Kaggle Rules](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules); [Code Requirements](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/overview/code-requirements)
- Competition Data use is checked "Competition Use and Commercial: You may access and use the Competition Data for any purpose." No rule prohibits training on the 25 public games. — [Kaggle Rules](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules)
- Chollet (X, as quoted in the forum 09-03): "the set of public ARC 3 games is called _demonstration set_ not _eval set_ nor _training set_. It is not meant to be used as training data". This is a statement of intent, not a rule. — [forum 739047](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047)
- Whether self-generated synthetic games count as External Data was asked 09-24. No host answer; CPMP's precedent is quoted in Q1. — [forum 742940](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742940)
- Whether a fine-tune's dataset and training script must be published is also unanswered by the host. Tong Hui Kang's reading is that the model must be published as a notebook dependency. — [forum 742801](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801); [forum 705043](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/705043)
- Team cap 8. "No private sharing outside of Teams." — [Kaggle Rules](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules)
- **Compute:**
  - RTX PRO 6000, 96 GB (`g4-standard-48`), after an H100 stockout on 05-07. Runtime was extended from 6 h to **9 h** (05-07). Internet is disabled. RTX instances may only be used for this competition.
  - 1 submission per day; a 5/day window (05-27 to 06-08) was a mistake and was rolled back.
  - Queues of 8 h or more, recurring as of 10-05.

  — [forum 697720](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/697720); [forum 697944](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/697944); [Upgraded accelerators](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/overview/upgraded-accelerators); [forum 705405](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/705405); [forum 745951](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745951)
- **Scoring mechanics (Greg Kamradt, 07-27):** "Private scores are calc'd at original run time. They aren't rerun." "the submission plays both datasets" (public and private halves in one run). The limit "for v3 it is 9hrs". — [forum 729985](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)
- The hidden set is "a separate, private set of 110 games… Half of these are used for the Public Leaderboard score, and the other half for the Private". Per-level score is min(human/agent, 1)², and the game score is weighted by level index. — [Kaggle Data](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/data). CPMP wrote "100 games… 55… 55", which conflicts; the data page says 110. — [forum 697944](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/697944)
- M1 rule practice: the milestone open-source deadline is 11:59 PM UTC on the milestone day. — [forum 713634](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/713634)

### Inferences
- Training on the public 25, on community games and on self-generated synthetic games appears allowed. The only binding constraints: data must be public or reasonably accessible, and winners must release the weights and the methodology. Training compute is not limited by the rules; only "excessive cost" of data and tools is. A team training off-Kaggle (as Tufa or NVARC plausibly do) is within the rules but must publish.
- No public notebooks can appear after Oct 26, so any last public "drop" must land before then.
- The prize-eligibility of Flash-Next is a live risk for every Flash-Next-based team, including ours, until the host answers.

### Gaps
- No host ruling on synthetic data, fine-tune dataset disclosure, frontier-model distillation, or the Qwen/NVIDIA license question.
- Whether the 110 environments are seeded identically across runs, and whether the public/private split is fixed, was asked (09-01) without a host reply. — [forum 738762](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/738762)

## Q4. Public datasets of ARC-AGI-3 trajectories and community game collections

### Takeaway
Several public resources exist: an official human-replay dataset, frontier-model trajectories on the public 25, a 14.6M-transition world-model trace set, Duck winning-trajectory SFT data (CC0), and at least three community game collections. All are tied to the 25 public games or are small and community-made. Our own check found community-game metadata unreliable.

### Cited Findings
- ARC Prize human dataset (04-14): 458 participants; for the public demo set, 342 step-by-step replays across 25 environments (145 solves). — [arcprize.org/blog/arc-agi-3-human-dataset](https://arcprize.org/blog/arc-agi-3-human-dataset)
- `schema-harness/arc-agi-3-schema-traces`: 50 trajectories (25 from Claude Opus 4.8/Fable 5, 25 from GPT-5.6 Sol). `guanning/arc-agi-3-schema-traces-opus48` holds the best Opus 4.8 trajectory per public game. `guanning/...-gpt56` holds 100 GPT-5.6 Sol runs (world_model_v5 harness). — [HF schema-harness](https://huggingface.co/datasets/schema-harness/arc-agi-3-schema-traces); [HF opus48](https://huggingface.co/datasets/guanning/arc-agi-3-schema-traces-opus48); [HF gpt56](https://huggingface.co/datasets/guanning/arc-agi-3-schema-traces-gpt56)
- `fredericowieser/arc-agi-3-wm-traces`: 14,619,505 transition rows (state, action, next_state, level_done), with rollouts, positive and novelty splits. — [HF wm-traces](https://huggingface.co/datasets/fredericowieser/arc-agi-3-wm-traces)
- Others: `ritwika96/arc-agi-3-full-curriculum` (168K stateful, 76K search, 96K physics episodes), `dnhkng/arc-agi-3-teaching-suite`, `Nabidnur/arc-agi-3-datasets-combined`, `zarczynski/arc-agi-3-public`. — [HF search results](https://huggingface.co/datasets/ritwika96/arc-agi-3-full-curriculum)
- Kaggle CC0 datasets from manas joshi: `arc3-sft-trajectories` (Duck winning trajectories in chat-JSONL), `arc3-duck-lora-sft` and `duck-eval-results`. — [forum 739047](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047)
- MagicSword "Human VCGT" dataset: video reconstructions of the human replays plus LLM-annotated explanations. — [forum 715611](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/715611)
- Community games: `theredbluepill/arc-interactive`; `NVIDIA/dream-team` ("25 curated Game-Creator-generated games"); a partial PushWorld port at arc3.games. — [forum 736540](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/736540)
- Our own check of the community collection: 201 of 249 baseline lists disagree with the engine. — [local memory: community-games-metadata-unreliable.md]

### Inferences
- These resources suffice for behaviour-cloning experiments but not for training goal inference that generalizes to the harder hidden set. The repeated failure reports in Q2 suggest the binding resource is on-policy RL compute plus many diverse environments, not trajectories.

### Gaps
- No public dataset of Qwen3.8-Flash-Next trajectories at the current level depth (100+ levels on the public 25).
- No large procedurally generated ARC-AGI-3-style game corpus has been published by a top team.

## Q5. How do public-25 scores relate to the hidden leaderboard?

### Takeaway
At today's levels the hidden-LB to public-25 ratio is roughly 0.55 to 0.6, up from about 0.3 when scores were in single digits. Single draws vary by ±4 LB points (sd 3.93 across hundreds of identical copies) and by more than 10 points on the public 25. By that ratio, ~70 on the public 25 maps to roughly 40 to 42 LB. That would still trail Yi-Chia (48.6) and Tufa (55.9).

### Cited Findings
- Hundreds of one-shot copies of Franzen's notebook drew mean 25.77, sd 3.93, median 26.19. "to be 90% sure that you make improvements you need to be at least 8 points above." — [forum 745062](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745062)
- Franzen stack on the public 25: v3 4-pass run gave 104.2 levels/pass and mean 46.49, against LB 27.89 (ratio about 0.60). Copies drew 21 to 34. A display bug shows 31 to 34 on his notebook page. — [local: notebooks/milestone2/README.md](../../notebooks/milestone2/README.md); [forum 746010](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/746010)
- Nick Pellegrin (10-04): about 105 levels (~40%) on the public 25 across 3 runs (105/103/106) → "~23% on the private set" (ratio about 0.58). Earlier (09-18): 7.6→3.35, 10.2→3.05, 7.7→4.42. — [forum 732854](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854)
- Highest public-25 claims (10-04/05): Nick2187 (LB rank 34) "56.76. 124 levels cleared and 11 games fully won"; Scott Le Grand "53.74 and I haven't been able to repeat it"; Lavin Wins 44.44. — [forum 732854](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854)
- Mark Barney (10-04): "seven or so games in the 25 public that are extremely difficult for the current solutions… the Slippery Seven". rellik13: "some of these games dont budge beyond 2nd level". — [forum 732854](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854)
- rellik13: practice 37 → LB 9.98 and practice 32 → LB 13.40. "The same notebook submitted three times scored 5.02, 5.50 and 6.42." — [rellik13 WRITEUP](https://github.com/LohitSiriki/arc-agi-3-milestone2-solution/blob/main/WRITEUP.md)
- Single-digit era: Fususu 22.26→5.37 and 17.34→6.91. Scott: "10 to 15 on the public… translates to three to five on the hidden". Tufa M1: 1.60 public vs 1.21 LB. — [forum 732854](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854); [forum 743723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723); [forum 717133](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133)
- Scott (09-12): a change that gave more time to games past L2 took public 7.6 → ~13 but "was a slight digression on the hidden data… if your solver is at ~3.5 or less, you're mostly not solving any level 2 or up of the hidden games. The arc people have said the hidden games are harder." — [forum 740812](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/740812)
- A forum observation on step-function dynamics: "As soon as your agent starts understand level 2 of the game, its very likely its going to be able to solve level 3,4, 5". This matches the quadratic depth-weighting of the score. — [forum 744365](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744365)
- Per-game outcomes are bimodal ("a game is either understood early or yields almost nothing"). Identical builds spread 4.5 to 9.4 on the public 25. — [forum 743723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723)
- Our internal fit on the older 732854 pairs gave r = +0.89 at a ratio of about 0.30. Our own current arms run ~47 to 51 public and ~28 to 30 LB (about 0.6). — [local: PLAN.md](../../PLAN.md); task context

### Inferences
- The ratio rises with depth. Once agents clear L2+ on hidden games, more of the public-set depth carries over. A projection from today's ~0.6: public 70 → LB about 42. Matching Tufa's 55.9 would take roughly 90+ on the public 25. This is speculative, because the hidden games are reportedly harder and the ratio is not stable.
- With LB sd about 4 per draw and 1 submission a day, LB differences under about 8 cannot be resolved in the four weeks left. Local multi-pass public runs (Franzen-style 4 passes) are the only usable validation signal.

### Gaps
- No team has published paired public/hidden numbers above LB 40. The ratio at Tufa/Yi-Chia depth is unknown.
- I found no official ARC Prize statement quantifying how much harder the hidden 110 are than the public 25.
