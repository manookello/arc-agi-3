# Agent consistency methods: what makes LLM agents reliable on interactive games under a fixed token budget

Scope note: all URLs below were retrieved or surfaced in search during this session (2026-10-06). Items marked
"(abstract figure, recalled)" are well-known abstract numbers that I did not re-fetch in this session; treat them as
needing a spot-check before quoting. Model sizes and token costs are given wherever the source reports them. Most
sources do NOT report token cost or run-to-run variance; that absence is itself a finding (see Gaps).

## Method-by-method evidence (survey: what was measured, where, at what model size and cost, and whether variance fell)

### Takeaway
Methods that add an external selection signal (environment-grounded tree search, best-of-N with a list-wise judge, a
trained PRM, replay-validated code world models) show the largest measured gains. Methods that add only model-internal
text (intrinsic self-correction, longer reasoning) are neutral to negative, and in agentic settings longer reasoning is
often worse. Almost no paper reports variance reduction directly. The exceptions are lmgame-Bench (prompt-variance
reduction) and tau-bench (pass^k as a reliability metric).

### Cited Findings

**Self-consistency / best-of-N / voting**
- Systematic test-time-scaling study for language agents: best-of-N gives the largest consistent gain (about +7 points at
  N=4). List-wise verification (a judge ranks the N candidates together) beats per-candidate scoring and majority vote by
  2-3 points, with the biggest effect on hard tasks and small budgets. "Knowing when to reflect" matters, and more
  diversified rollouts help. — [Zhu, Li, Zhou 2025, arXiv 2506.12928](https://arxiv.org/pdf/2506.12928); [HF page](https://huggingface.co/papers/2506.12928)
- Cost: best-of-N at N=4 is about 4x the rollout tokens. Their gains are measured against that multiple, not at fixed
  compute. — [Zhu et al. 2025](https://arxiv.org/pdf/2506.12928) (inference from the method's construction)
- Self-consistency on static reasoning: GSM8K +17.9 points over greedy chain-of-thought (abstract figure, recalled). — [Wang et al. 2022, arXiv 2203.11171](https://arxiv.org/abs/2203.11171)
- short-m@k: run k chains in parallel and stop when the first m finish, then vote. Within a question, the shortest chains
  are up to 34.5% more accurate than the longest. short-1@k matches or beats majority voting at low compute with up to 40%
  fewer thinking tokens. short-3@k beats majority voting at every budget with up to 33% less wall time. — [Hassid et al. 2025, arXiv 2505.17813](https://arxiv.org/abs/2505.17813); [VentureBeat summary](https://venturebeat.com/ai/less-is-more-meta-study-shows-shorter-reasoning-improves-ai-accuracy-by-34)
- Compute-optimal test-time scaling: allocating compute per prompt by estimated difficulty (pass@1) is more than 4x as
  efficient as best-of-N on math. On easy prompts, sequential revision beats parallel sampling. On hard prompts, a mix
  beats either extreme. — [Snell et al. 2024, arXiv 2408.03314](https://arxiv.org/pdf/2408.03314)

**Tree search (ToT, LATS, MCTS, best-first)**
- Best-first tree search in the real environment, with GPT-4o as policy and value: VisualWebArena success 26.4% (+39.7%
  relative over no search). WebArena 19.2% (+28.0% relative). — [Koh, McAleer, Fried 2024, arXiv 2407.01476](https://arxiv.org/abs/2407.01476)
- LATS (MCTS with LM value and self-reflection): HumanEval pass@1 92.7% with GPT-4 vs Reflexion 91.0% and base 80.1%.
  WebShop average score 75.9 with 38% success. HotPotQA 63% exact match with GPT-3.5 vs ReAct 32% and Reflexion 51%.
  — [Zhou et al., ICML 2024, arXiv 2310.04406](https://arxiv.org/pdf/2310.04406); [PMLR](https://proceedings.mlr.press/v235/zhou24r.html)
- Agent Q (guided MCTS + self-critique + off-policy DPO), Llama-3 70B on OpenTable booking: zero-shot 18.6%, then 67.2%
  after one round of RFT on 600 successes, 71.8% with outcome-only DPO, 81.7% with the full pipeline, and 95.4% with
  online MCTS at inference. Step-level critique beat outcome-only supervision by about 10 points. — [Putta et al. 2024, arXiv 2408.07199](https://arxiv.org/pdf/2408.07199)
- Tree of Thoughts, Game of 24: 74% vs 4% for chain-of-thought with GPT-4 (abstract figure, recalled). — [Yao et al. 2023, arXiv 2305.10601](https://arxiv.org/abs/2305.10601)
- Caveat for interactive games: Koh, LATS and Agent Q all assume the environment can be reset or backtracked to explore
  branches. Every branch costs real environment steps unless a simulator is available. — [Koh et al. 2024](https://arxiv.org/abs/2407.01476); [Agent Q](https://arxiv.org/pdf/2408.07199)

**Reflection (Reflexion) and self-correction**
- Reflexion: 91% pass@1 on HumanEval, and +22 points absolute on AlfWorld over 12 trials. The gain comes from repeated
  trials with an external success/failure signal (AlfWorld figure is an abstract figure, recalled). — [Shinn et al. 2023, arXiv 2303.11366](https://arxiv.org/pdf/2303.11366)
- Intrinsic self-correction (no external feedback) is net-destructive. GPT-3.5 on GSM8K fixed 7.6% of wrong answers but
  broke 8.8% of right ones. GPT-4 fell from 95.5% to 91.5% after one round and 89.0% after two. — [Huang et al., ICLR 2024, arXiv 2310.01798](https://arxiv.org/pdf/2310.01798)
- In agent test-time scaling, when to reflect matters more than reflecting always. — [Zhu et al. 2025](https://arxiv.org/pdf/2506.12928)

**Overthinking (directly relevant to token-bound runs)**
- Large reasoning models in agentic tasks show "Analysis Paralysis", "Rogue Actions" and "Premature Disengagement". The
  authors report that simple mitigations, such as picking the trajectory with the lower overthinking score, improve
  performance by about 30% while cutting compute by 43%; native function calling and selective RL also reduce
  overthinking. (One search summary frames the same 30%/43% as the harm overthinking causes; the paper's abstract frames
  it as the mitigation gain.) — [Cuadron et al. 2025, arXiv 2502.08235](https://arxiv.org/pdf/2502.08235); [HF page](https://huggingface.co/papers/2502.08235)
- TTI ("Thinking vs Doing") proposes scaling the number of interaction steps instead of per-step thinking. Prompting the
  agent to "think and act again" after it decides to stop raised WebArena success from 23% to ≥28%. Curriculum online RL
  on Gemma 3 12B reached 64.8% on WebVoyager and 26.1% on full WebArena, the open-source state of the art at the time.
  — [Shen et al. 2025, arXiv 2506.07976](https://arxiv.org/abs/2506.07976); [project page](https://test-time-interaction.github.io/)

**Hypothesis testing, active experimentation and resets**
- AutumnBench / WorldTest (43 grid-world environments, 129 tasks, reward-free exploration then a scored test): humans
  scored 93.5% (517 participants) vs 39.9% for the best model, Claude Opus 4.6. Scaling compute helped in only some
  environments. Humans used RESET far more than models, as an experimental control: they replay near-identical sequences
  after a reset to isolate one variable. — [Benchmarking World-Model Learning, arXiv 2510.19788](https://arxiv.org/html/2510.19788v3)
- In-context exploration in bandits: no configuration explored robustly except GPT-4 with chain-of-thought plus an
  externally summarized history (play counts and mean reward per arm), which replaced the raw history. — [Krishnamurthy et al., NeurIPS 2024, arXiv 2403.15371](https://arxiv.org/abs/2403.15371)

**Curiosity / exploration bonuses / systematic exploration**
- Gemma2 2B/9B/27B in bandits and tic-tac-toe compared several exploration aids: try-all, epsilon-greedy, an exploration
  bonus (+1 reward for untried actions), self-correction, self-consistency, context randomization and context summary.
  "Try-all" (force each action once) gave the largest gain, with 27B nearly matching UCB. The exploration bonus raised
  action coverage from 50% to 70%. Self-correction gave modest gains. — [Schmied et al., ICLR 2026, arXiv 2504.16078](https://arxiv.org/html/2504.16078)
- Intelligent Go-Explore (archive of states, foundation model picks which state to return to and explore from; GPT-4
  class): +36% over ReAct on TextWorld Cooking. It was the only method to solve TextWorld Coin Collector, where
  Reflexion failed. It reaches 100% on Game of 24 70.8% faster than the best classic graph search. — [Lu, Hu, Clune, ICLR 2025, arXiv 2405.15143](https://arxiv.org/html/2405.15143v2)
- ARC-AGI-3 Preview, 1st place StochasticGoose (12.58%, 18 levels, 255,964 actions): a CNN learned online which actions
  change the frame (an affordance/curiosity model). It first wasted about 350 no-op clicks before learning what was
  clickable. 2nd place Blind Squirrel (6.71%, 13 levels) built a state graph from frames, pruned loop-making actions, and
  ranked state-action pairs with a ResNet18 value model. LLM entries scored lower: "DSL + LLM" 8.04% with 5 levels,
  "Random + LLM Video" 4.37%. — [ARC Prize, ARC-AGI-3 Preview 30-day learnings](https://arcprize.org/blog/arc-agi-3-preview-30-day-learnings)
- Training-free graph exploration (no LLM): frame segmentation, salience-prioritized actions, and a directed graph of
  visited states and tried actions. Median 30 of 52 levels across six preview games, 3rd on the private preview board.
  — [Rudakov et al., arXiv 2512.24156](https://arxiv.org/pdf/2512.24156)

**World models learned as code**
- Twin (test-time digital twin, frontier coding agent, ARC-AGI-3 public 25): an action is executed only after the
  candidate program reproduces every previously observed transition. Mismatches become counterexamples for repair.
  Result: 179/183 levels; 158 of those faster than humans; goal inferred before reward on 156. The headline score goes
  from 7.8% for the base model, to 61.1% with an off-the-shelf harness, to 93.3% with Twin. No token-cost or variance
  figures in the abstract. — [Twin, arXiv 2608.14490](https://arxiv.org/pdf/2608.14490)
- Tycho (programmatic world models as "parameterized rendered deterministic Moore machines", ARC-AGI-3 public 25 / 183
  levels): actor-requested delegation 88.49 RHAE vs automatic repair 83.07 with Claude Opus 4.8. GPT-5.6 Sol and Opus 5
  reach 100.00. The paper warns that "transition match indicates whether a simulator reproduces observed dynamics, not
  whether it has identified the objective." — [Tycho, arXiv 2607.28287](https://arxiv.org/pdf/2607.28287)
- A verified code world model can still lose. It can pass a sampling gate at 100% transition accuracy and be ≥98%
  state-accurate on the planner's own search distribution, yet lose systematically because it omits rare but
  strategically crucial rules (play cost 0.091, 95% CI [0.065, 0.117], n=4,800). The paper's danger formula is
  play_cost × (1−rarity)^N. LLMs did "rule translation, not inference": omitted rules were not recovered across GPT-5.x
  models or with DAgger. — [arXiv 2607.14169](https://arxiv.org/pdf/2607.14169)
- Code World Models for General Game Playing (DeepMind): an LLM writes a Python simulator, value heuristics and
  hidden-state inference, then MCTS plans. It outperformed or matched Gemini 2.5 Pro used directly as policy in 9 of 10
  games. — [Lehrach et al., ICLR 2026, arXiv 2510.04542](https://arxiv.org/pdf/2510.04542)
- PoE-World (product of many small programmatic experts, 4000+ lines for Montezuma vs under 100 for WorldCoder): the only
  method with positive Montezuma's Revenge score from a short demonstration. Hard constraints barely changed prediction
  accuracy but strongly affected planning, the same accuracy-vs-play-adequacy split as above. — [Piriyakulkij et al., NeurIPS 2025, arXiv 2505.10819](https://arxiv.org/html/2505.10819v3)
- Compiled Agency (frontier coding agents build no-LLM controllers, from roguelikes to StarCraft II and Civilization):
  environment access adds 10 to 78 points of held-out success over construction-only controls. Refreshing validation
  panels mid-session raised shipped success 12.4 points in 9 of 9 pairs. — [arXiv 2609.18996](https://arxiv.org/pdf/2609.18996)

**Structured memory / harness modules**
- lmgame-Bench: without a harness, 75% of models scored zero on hard games such as Sokoban. With perception and memory
  scaffolds, 86.7% of runs beat random, up from 40%. Perception matters most for spatial games (Sokoban), memory for
  temporal planning (2048). Two-stage prompt optimization cut prompt-induced variance by 33.8% to 63.5% on 2048. — [Hu et al. 2025, arXiv 2505.15146](https://arxiv.org/html/2505.15146v1)
- General Modular Harness (perception + memory + reasoning, GPT-4 class): consistently above the un-harnessed baseline.
  Memory dominates in long-horizon puzzles and perception in visually noisy arcade games. — [arXiv 2507.11633](https://arxiv.org/pdf/2507.11633)
- Agent Workflow Memory (induced reusable workflows): +24.6% and +51.1% relative success on Mind2Web and WebArena
  (abstract figures, recalled). — [Wang et al. 2024, arXiv 2409.07429](https://arxiv.org/abs/2409.07429)

**Verifiers, critics, process reward models**
- AgentPRM (Monte Carlo-rollout PRM, actor-critic style) on ALFWorld: Llama-3.2 3B reached 88.1% success, above GPT-4o and
  Claude 3.5 Sonnet with ReAct. With best-of-N (N=16) guided by the PRM it reached 91.0%, vs Claude 3.5 Sonnet's 76.1%.
  — [Choudhury 2025, arXiv 2502.10325](https://www.alphaxiv.org/abs/2502.10325)
- AgentPRM (step-wise promise and progress, Fudan): a more stable and robust improvement trend as inference compute
  scales. — [arXiv 2511.08325](https://arxiv.org/html/2511.08325)

**Restart vs continue, portfolios**
- Luby's universal restart schedule (1,1,2,1,1,2,4,…) × quantum needs no knowledge of the runtime distribution and is
  within a logarithmic factor of the optimal fixed cutoff. Restarts pay off when runtimes are heavy-tailed. — [Lorenz, "Runtime Distributions and Criteria for Restarts", arXiv 1709.10405](https://arxiv.org/pdf/1709.10405)
- Bet-and-run: start several short runs, then continue only the most promising. It is a generic speedup for stochastic
  local search. — [Weise et al., arXiv 1806.08984](https://arxiv.org/pdf/1806.08984)
- Luby restarts have only begun to appear in LLM-driven optimization: one 2026 paper applies them to LLM heuristic
  synthesis and stresses that they need independently verifiable runs. — [arXiv 2603.20537](https://arxiv.org/pdf/2603.20537); [metareasoning issue #45](https://github.com/microprediction/metareasoning/issues/45)

### Inferences
- The consistent pattern is that gains come from selection against an external signal: real-environment search, a
  list-wise judge, a PRM, or replay validation against recorded transitions. Pure generation-side additions (reflection
  without feedback, more thinking) don't help. This matches the project's finding that information-only levers were
  neutral.
- Tree search and best-of-N in the real environment are not free on ARC-AGI-3: each branch costs scored actions (RHAE)
  and tokens. Their main transferable form is search inside a simulator, which means a code world model.

### Gaps
- Per-method token costs are almost never reported (Koh, LATS, Agent Q, IGE, Twin and Tycho give success but not tokens
  per success). Cost-normalized comparisons have to be inferred from N or the search budget.
- I did not find TextArena method-level (variance or consistency) results in this pass. Not covered.
- I did not verify ELLM or other LLM-curiosity results for Crafter or NetHack in this pass.

## Which methods have shown gains on ARC-AGI-3 or similar novel-rule interactive games?

### Takeaway
On ARC-AGI-3 itself, the measured winners are (a) systematic state-graph or affordance exploration, with no LLM or a tiny
CNN (the Preview board), and (b) frontier coding agents that build replay-validated programmatic world models (Twin
93.3%, Tycho 88.49-100 RHAE). On sibling benchmarks (BALROG, lmgame-Bench, VideoGameBench), harness scaffolding is the
best-evidenced lever. Raw frontier LLMs remain near zero on the hardest games.

### Cited Findings
- Frontier LLMs used directly score below 1% on ARC-AGI-3 (Gemini 3.1 Pro about 0.37%, Claude Opus 4.6 about 0.2%, March
  2026), while humans solve 100% of environments. — [ARC-AGI-3 paper, arXiv 2603.24621](https://arxiv.org/abs/2603.24621); [ARC Prize technical report PDF](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)
- Twin: base model 7.8%, then 61.1% with an off-the-shelf harness, then 93.3% with replay-validated world models (23/25
  games, 179/183 levels). — [arXiv 2608.14490](https://arxiv.org/pdf/2608.14490)
- Tycho: 88.49 RHAE with actor-requested delegation vs 83.07 with automatic repair (Opus 4.8). 100.00 with GPT-5.6 Sol and
  Opus 5, which used 61% fewer scored actions than human baselines. — [arXiv 2607.28287](https://arxiv.org/pdf/2607.28287)
- Preview board (2025): CNN frame-change learner 12.58% (1st), state-graph explorer 6.71% (2nd), graph exploration without
  an LLM 3rd (median 30/52 levels). LLM-based entries scored lower. — [ARC Prize blog](https://arcprize.org/blog/arc-agi-3-preview-30-day-learnings); [arXiv 2512.24156](https://arxiv.org/pdf/2512.24156)
- BALROG (BabyAI, Crafter, TextWorld, Baba Is AI, MiniHack, NetHack): partial success only on easier games. Llama 3.1 70B
  and Llama 3.2 90B are strong on language-only Baba Is AI. The best NetHack progression was o1-preview at 1.5%. Several
  VLMs did worse with images added to text. — [Paglieri et al. 2024, arXiv 2411.13543](https://arxiv.org/abs/2411.13543)
- VideoGameBench: the best model (Gemini 2.5 Pro) completed 0.48% in real time and 1.6% in the paused "Lite" mode. —
  [Zhang et al. 2025, arXiv 2505.18134](https://arxiv.org/html/2505.18134v3)
- lmgame-Bench (Sokoban, 2048, Tetris, Candy Crush and others): the harness lifted above-random runs from 40% to 86.7%.
  — [arXiv 2505.15146](https://arxiv.org/html/2505.15146v1)
- AutumnBench (novel-rule grid worlds, close in spirit to ARC-AGI-3): humans 93.5% vs best model 39.9%. Humans use RESET as
  an experimental control far more than models do. — [arXiv 2510.19788](https://arxiv.org/html/2510.19788v3)
- A verified code world model can still lose when rare strategic rules are missing. Play-adequacy, not transition
  accuracy, is the right gate. — [arXiv 2607.14169](https://arxiv.org/pdf/2607.14169); same caution in [Tycho](https://arxiv.org/pdf/2607.28287)

### Inferences
- The two families that work on ARC-AGI-3 share one property: the decision to try an untried action, or to trust a
  hypothesis, is enforced by code (a state graph, or replay validation before acting) rather than left to the LLM's
  judgement. For a mid-size model this suggests moving exploration bookkeeping, such as "which actions from this state are
  untried" and "which hypotheses are falsified by recorded transitions", into the harness.
- The base 7.8% to harness 61.1% jump in Twin, the lmgame-Bench 40% to 86.7% jump, and the project's own Franzen/Duck
  results all say the harness dominates. The world-model step (61.1% to 93.3%) has so far been shown only with frontier
  coding agents.
- The play-adequacy result predicts the project's memory "AVO's bottleneck is the harness / Qwen wrote perfect world
  models": a model that matches every transition can still miss the goal rule. A gate on "does planning with this model
  clear the level in simulation" is the measured fix.

### Gaps
- I found no published ARC-AGI-3 result with a mid-size open model at fixed token budget outside Kaggle leaderboard
  entries. Twin and Tycho do not report token costs or per-run variance in their abstracts.
- Twin and Tycho run-to-run variance (n runs per game) is not reported in the abstracts. Full PDFs may have it; not
  extracted here.

## Which methods help small/mid-size open models (not only frontier models)?

### Takeaway
For open models of 3B-70B, the strongest measured gains come from training (RL fine-tuning on own rationales, PRM-guided
RL, MCTS+DPO, interaction-length curriculum RL) or from harness scaffolding. Prompt-only techniques with gains are mostly
shown on GPT-4-class models. Exploration aids that the harness enforces (try-all, exploration bonus) help Gemma2 at
inference time without training.

### Cited Findings
- Gemma2 2B/9B/27B, bandits and tic-tac-toe:
  - RL fine-tuning on self-generated chain-of-thought raised tic-tac-toe win rate against a random opponent from 15% to
    75%, and moved it from −0.95 to 0.0 (draws) against MCTS.
  - On 10-arm bandits, the 2B model gained +12% action coverage after 30K updates.
  - Without training, "try-all" gave the largest gain (27B near UCB), and an exploration bonus raised coverage from 50% to
    70%.
  - Doubling the per-step generation budget from 256 to 512 tokens let 2B match 9B, at much higher cost.
  - Frequency bias was 96% for 2B vs 14% for 27B.
  — [Schmied et al., arXiv 2504.16078](https://arxiv.org/html/2504.16078)
- Llama-3.2 3B with AgentPRM: 88.1% on ALFWorld, and 91.0% with PRM best-of-16, above Claude 3.5 Sonnet's 76.1% with
  ReAct. — [arXiv 2502.10325](https://www.alphaxiv.org/abs/2502.10325)
- Llama-3 70B with Agent Q: 18.6% to 81.7% zero-shot, and 95.4% with online MCTS (OpenTable). — [arXiv 2408.07199](https://arxiv.org/pdf/2408.07199)
- Gemma 3 12B with TTI interaction-scaling RL: 64.8% on WebVoyager and 26.1% on WebArena, open-source state of the art.
  — [arXiv 2506.07976](https://arxiv.org/abs/2506.07976)
- Qwen2.5-3B distilled to write game code world models: SFT improves syntactic correctness, and RLVR improves
  execution-level rule adherence. The abstract gives no numbers vs the teacher. — [arXiv 2605.24375](https://arxiv.org/html/2605.24375)
- Llama 3.1 70B and 3.2 90B were competitive on language-only Baba Is AI in BALROG. — [arXiv 2411.13543](https://arxiv.org/abs/2411.13543)
- In-context exploration in bandits worked only for GPT-4 with summarized history and chain-of-thought. Weaker models
  failed in every configuration tested. — [arXiv 2403.15371](https://arxiv.org/abs/2403.15371)
- Self-correction ability is model-size dependent and often absent without external feedback. — [Huang et al., arXiv 2310.01798](https://arxiv.org/pdf/2310.01798)

### Inferences
- Given the project's memory that SFT attempts drifted (v1 −40% levels, v2 gated out), the training route is the
  best-evidenced but highest-risk lever. The evidence favors RL with an outcome or verifiable reward over SFT: Schmied,
  AgentPRM, Agent Q and TTI all use RL or preference optimization, and Agent Q found outcome-only training weaker than
  step-level critique.
- The no-training levers with evidence on small models are harness-enforced exploration policies (try-all, untried-action
  bonus) and replacing raw history with sufficient statistics. Both reduce what the model must judge rather than adding
  prompt text, so they are not in the "information-only" family the project found neutral.

### Gaps
- No paper found that tests list-wise best-of-N judging, LATS or IGE with a mid-size (20-40B) open model on a game
  benchmark.
- No ARC-AGI-3-specific RL fine-tuning result for an open model was found in this pass.

## Converting "sometimes solves" into "reliably solves" under fixed compute (variance reduction, early verification, judges, portfolios)

### Takeaway
The literature treats the pass@k vs pass@1 gap as a selection problem (best-of-N plus a verifier) and a compute-allocation
problem (difficulty-adaptive allocation, early stopping on long chains, restarts only when runtimes are heavy-tailed).
Under a hard token budget, the evidenced cheap levers are:
- truncating or discarding long, lost trajectories (short-m@k, overthinking selection);
- allocating compute by estimated difficulty (Snell; the project's own +3.7);
- validating hypotheses against recorded transitions before acting (Twin).

Explicit variance-reduction measurements are rare.

### Cited Findings
- Reliability decays fast under repetition. On tau-bench, GPT-4o drops from about 61% pass^1 on retail to about 25%
  pass^8. pass^k (all k succeed) is the recommended reliability metric. — [Yao et al. 2024, arXiv 2406.12045](https://arxiv.org/pdf/2406.12045); [Sierra blog](https://sierra.ai/blog/tau-bench-shaping-development-evaluation-agents)
- Prompt sensitivity, not sampling, drives most measured instability. On BFCL, semantics-preserving prompt perturbations
  produced paired SDs 11-58x larger than plain reruns. At temperature 0, reruns flipped only 0.7-2.7% of items.
  Malformed-output rates ranged from under 1% to 30% across endpoints. — [Noise Floor Audit, arXiv 2608.22331](https://arxiv.org/pdf/2608.22331)
- lmgame-Bench reduced prompt-induced variance by 33.8% to 63.5% (2048) with two-stage prompt optimization. — [arXiv 2505.15146](https://arxiv.org/html/2505.15146v1)
- Best-of-N gives about +7 at N=4 (about 4x cost). List-wise judging adds 2-3 points over voting, most at small budgets.
  — [arXiv 2506.12928](https://arxiv.org/pdf/2506.12928)
- Difficulty-adaptive allocation is more than 4x as efficient as uniform best-of-N. — [arXiv 2408.03314](https://arxiv.org/pdf/2408.03314)
- First-finished or shortest chains are more often right: up to 34.5% more accurate. Halting at the first m finished
  chains saves up to 40% of thinking tokens at equal or better accuracy. — [arXiv 2505.17813](https://arxiv.org/abs/2505.17813)
- Picking the lower-overthinking trajectory: about +30% performance at 43% less compute (SWE tasks). — [arXiv 2502.08235](https://arxiv.org/pdf/2502.08235)
- Early verification. Twin executes an action only after its world-model program reproduces all prior transitions, and
  every mismatch drives a repair (93.3% vs 61.1% with the harness alone). Compiled Agency: refreshing validation panels
  mid-session raised shipped success 12.4 points in 9/9 pairs. — [arXiv 2608.14490](https://arxiv.org/pdf/2608.14490); [arXiv 2609.18996](https://arxiv.org/pdf/2609.18996)
- Restarts. Luby's schedule is within a log factor of the optimal cutoff for unknown distributions, and its benefit
  depends on heavy tails. Bet-and-run (several short starts, then continue the best) is a generic portfolio speedup.
  — [arXiv 1709.10405](https://arxiv.org/pdf/1709.10405); [arXiv 1806.08984](https://arxiv.org/pdf/1806.08984)
- Humans reset far more than models when learning unknown dynamics, using resets for controlled experiments. — [arXiv 2510.19788](https://arxiv.org/html/2510.19788v3)

### Inferences (mapped to the project's diagnosis)
- Restarts and the constant hazard:
  - The project measures a roughly constant clearing chance per token up to about 3x a level's typical cost. That is a
    memoryless (exponential-like) hazard, and restarting a memoryless process gains nothing in expectation, so Luby-style
    restarts within that window should be neutral.
  - The gain lies beyond about 3x, if the hazard decays there (a heavy tail). There, a hard cutoff with reallocation to
    other games, or the bet-and-run pattern, is the textbook move. It is consistent with the +3.7 already measured from
    expected-value-per-token reallocation and with Snell's difficulty-adaptive allocation.
  - A fixed cutoff near 3x typical cost, followed by reallocation, is the cheapest test.
- The pass@32 vs mean gap:
  - "Lottery levels" cleared in 30-60% of runs mean pass@32 (~150 levels) far exceeds the mean (~105). Closing that gap
    needs a selector that picks the winning line before spending real actions.
  - In ARC-AGI-3, real-environment best-of-N costs scored actions. The two evidenced cheap selectors are an executable
    model replayed against the recorded transitions (Twin) and a list-wise judge over N candidate plans (Zhu et al.).
  - The project found that Qwen-written world models were neutral as information. The literature suggests that using them
    as a hard gate on action selection, and checking play-adequacy rather than transition accuracy, is a different lever
    from offering them as context.
- Token-neutral variance cuts: short-m@k and the overthinking result imply that long, lost reasoning turns are
  lower-yield per token. Capping or abandoning turns that run past a length threshold, and reallocating those tokens, is
  a variance cut that does not add tokens. This is an inference from static and SWE tasks, not tested on games.
- The Noise Floor Audit suggests that, at low temperature, prompt brittleness may add more spread across games than
  sampling noise. It does not explain run-to-run spread for a fixed prompt, which is the project's issue.

### Gaps
- No paper found measuring restart policies (Luby, bet-and-run) for LLM game agents, or run-to-run variance before and
  after a method on a game benchmark. Variance claims above are drawn from tau-bench, BFCL and lmgame-Bench prompt
  variance.
- No found study gives the runtime (tokens-to-success) distribution of LLM agents per level. Whether the hazard is heavy-
  tailed beyond about 3x is an empirical question for the project's own archived traces.

## Evidence on the "judgement" failure (the agent saw or tried the decisive evidence but did not act on it) and fixes

### Takeaway
This failure is documented as the "knowing-doing gap" (Schmied et al.), alongside greediness and frequency bias.
Measured fixes are: RL fine-tuning on own rationales; harness-enforced exploration (try-all, untried-action bonus);
replacing raw history with summarized sufficient statistics (Krishnamurthy et al.); and external verification gates.
Intrinsic self-reflection without external feedback does not fix it and can make it worse.

### Cited Findings
- Knowing-doing gap (Gemma2): 87% of rationales were correct, yet when the rationale was correct the model still took the
  greedy action 58% of the time and the optimal action only 21% of the time. Greediness: models commit early to the first
  rewarding action. Action coverage was 40% for 2B and 65% for 9B/27B (10 arms), 25% without chain-of-thought, and
  plateaued after about 10 steps. RL fine-tuning narrows the gap and increases exploration, but still trails UCB. —
  [Schmied et al., arXiv 2504.16078](https://arxiv.org/html/2504.16078); [arXiv abs](https://arxiv.org/abs/2504.16078)
- Exploration succeeded only when the history was externally summarized (per-arm counts and means) together with
  chain-of-thought (GPT-4). With raw histories, models failed to explore or exploit robustly. — [arXiv 2403.15371](https://arxiv.org/abs/2403.15371)
- Overthinking patterns include "Premature Disengagement" and "Analysis Paralysis": reasoning models trust internal
  simulation over environment feedback. — [arXiv 2502.08235](https://arxiv.org/pdf/2502.08235)
- Intrinsic self-correction flips more right answers to wrong than wrong to right. — [arXiv 2310.01798](https://arxiv.org/pdf/2310.01798)
- Matching the dynamics is not the same as knowing the objective. Tycho flags this explicitly. The "verified but losing"
  paper shows an LLM-written model passes 100% of transition checks yet omits the decisive rule, and LLMs do not infer
  omitted rules. — [arXiv 2607.28287](https://arxiv.org/pdf/2607.28287); [arXiv 2607.14169](https://arxiv.org/pdf/2607.14169)
- ARC-AGI-3 preview winner: an action-effect predictor learned online moved the agent from blind clicking (about 350 wasted
  moves) to targeted actions. The judgement of "what does something" was learned by a small network, not reasoned by an
  LLM. — [ARC Prize blog](https://arcprize.org/blog/arc-agi-3-preview-30-day-learnings)
- Twin acts only after the model reproduces all prior transitions, and infers the goal before reward on 156/179 levels. —
  [arXiv 2608.14490](https://arxiv.org/pdf/2608.14490)

### Inferences
- The competitor's statistic (83% of stuck forks had already tried the decisive action) matches Schmied's pattern: the
  evidence is in context but the policy defaults to frequency or greed. Schmied's data suggest prompt-level fixes
  ("reflect", "remember") are weak. The fixes with measured effect change what the model sees or what the harness allows:
  - a compact table of "action → observed effect" per state, as sufficient statistics replacing raw history;
  - forced coverage of untried or rarely tried actions;
  - an external check before committing.
- Because the project's information-adding levers were neutral, the distinction matters. Krishnamurthy's fix replaces the
  raw history with a summary rather than appending a memory. That keeps tokens flat or lower, so it is not in the family
  the project already ruled out.
- RL fine-tuning on own chain-of-thought is the one fix shown to narrow the knowing-doing gap itself. It is a training
  intervention with the risks noted in the previous section.

### Gaps
- The "83% of stuck forks" forum statistic was not located in a primary source in this pass. Cite it as the caller's
  secondhand report only.
- No study found that measures the knowing-doing gap in a complex, game-like environment (beyond bandits and
  tic-tac-toe), or for models above 27B open-weight.
