# Inference-time and harness-level methods for ARC-AGI-3-style "learn the rules by acting" agents (single GPU, fixed open-weight model, offline)

Scope notes for the report writer:
- Researched 2026-10-13. Nearly all ARC-AGI-3 evidence comes from 2025-2026. Older sources are labeled.
- Read every public-set number with two caveats. First, the public 25 are saturated and easy to game: one paper reports all 25 public games fall to non-intelligent strategies, and a "null-coordinate" bug bypasses 18 of them in one step ([arXiv 2605.25931](https://arxiv.org/abs/2605.25931)). Second, the frontier models postdate the public games ([arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)).
- Our budget, for the feasibility judgments below (an inference from the brief): ~700 generated tok/s x ~9 h is about 22.7M generated tokens for ~110 hidden games, or about 0.2M generated tokens per game. The frontier ARC-AGI-3 agents below spend 30-100x that per game.

---

## Q1. Program-synthesis world models (WorldCoder, PoE-World, OneLife, AutumnBench/WorldTest, executable-world-model coding agents, OPINE-World): measured gains, HUD/stochastic handling, minimal version for our harness

### Takeaway
Executable world models with exact-replay verification are the best-measured harness feature on ARC-AGI-3, but every measurement uses frontier API models at 30-100x our token budget. In the one controlled ablation, verification ranked first in all 4 model/effort cells, sometimes narrowly, at 1.5-3.2x the cost of a text-only world model, and a plain textual model was competitive. The largest ARC-AGI-3 ablation effect is not the code model itself: exploration aimed at what the model cannot yet explain (OPINE-World's Bayesian "ontology error" layer) added +20 RHAE and 8 more completed games. That is the part most relevant to games that stall at level 1-2.

### Cited Findings
**Executable world models on ARC-AGI-3 (Rodionov, SingularityNET, 2026)**
- v1 (May 2026). A Codex-CLI coding agent builds `world_model_engine.py`, `world_model_state_io.py` (state reconstruction and rendering) and `world_model_main_planner.py`. It has a world-model verifier that replays recorded observations, a planner verifier that requires LEVEL_COMPLETED inside the model for solved levels, and a plan executor that compares predicted and observed settled ASCII frames after each step and stops on a mismatch — [arXiv 2605.05138](https://arxiv.org/html/2605.05138v1)
- v1 results with GPT-5.4: 29 runs over the 25 public games, mean per-game RHAE 32.58%, median 14.65%, 7 games fully solved. Run-to-run variance was huge: cn04 scored 62.15% in one run and 0.01% in another, g50t 21.43% vs 34.03%, dc22 24.60% vs 34.23%. Estimated API cost was $34-$620 per run — [arXiv 2605.05138](https://arxiv.org/html/2605.05138v1)
- v1 failure modes: (1) "early tunnel vision", where the agent commits to an initial object or goal hypothesis and keeps elaborating it, which is "most damaging on first levels"; (2) a planning gap on later levels despite a partly correct model. ka59, sc25 and wa30 solved zero levels in at least one run — [arXiv 2605.05138](https://arxiv.org/html/2605.05138v1)
- The abstract also reports, with GPT-5.5 high, 15 games fully solved and mean RHAE 58.12%, against 8 games and 41.29% for GPT-5.4 — [arXiv 2605.05138 (via search abstract)](https://arxiv.org/pdf/2605.05138)
- v2 (July 2026) is the controlled ablation: four nested variants, 25 public games, one playthrough per game per cell (400 playthroughs). RHAE (levels of 183):

  | model/effort | Textual | Executable | +Simplification | +Verification |
  |---|---|---|---|---|
  | gpt-5.4 high | 34.16 (98) | 33.54 (91) | 30.60 (95) | 39.16 (105) |
  | gpt-5.4 xhigh | 40.67 (112) | 44.72 (110) | 53.10 (124) | 53.72 (138) |
  | gpt-5.5 high | 58.85 (147) | 51.16 (130) | 58.35 (149) | 65.64 (161) |
  | gpt-5.5 xhigh | 72.51 (166) | 69.70 (166) | 73.09 (169) | 74.78 (171) |

  — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)
- v2 cost, in millions of weighted cost tokens per 25 games (cached input /60, uncached /6, output x1): textual 63-98, verification 148-222, so verification costs ~1.8-3.2x textual. Real uncached API cost was ~5x the projection — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)
- v2 conclusions: "requiring an executable deliverable is not universally beneficial" (textual beat executable in both gpt-5.5 cells). Simplification helped in 3 of 4 settings, failing in the weakest. Verification ranked first throughout, "sometimes narrowly". Gains from a stronger model or more effort "often exceed" the gaps between variants. With gpt-5.6-sol, the textual variant alone completed every level (RHAE 95.97 at max) — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)
- v2 verification details. Exact cell-for-cell match is required only on settled nonterminal frames: intermediate animation frames are shown as evidence but excluded from the exact test. A narrow "renderer override hook" covers unresolved visual details, and each use is logged as "modeling debt". The paper does not describe any HUD or counter masking — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)
- v2 failure modes: tunnel vision (r11l scored 4.76 under verification at gpt-5.5/xhigh, against ≥85.93 in the other conditions); sk48 level 1 took 1,008 actions against a human baseline of 61 in a discarded block; "premature simplification may damage a partially correct model" — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)
- v2 controller. It reads only status, level, attempt, action count and whether new actions occurred. After GAME_OVER it runs a "death analysis" before RESET. On no progress it sends a reminder, and a second consecutive no-progress return ends the run. A 1,500-action cap applies per level. A supervisor restarts the agent with a fresh conversation plus a recovery prompt after 30 min of inactivity (up to 10 times) — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)

**OPINE-World (Courtis, Li, Sanner, U. Toronto; v3 2026-09-26, under review at ICLR 2027)**
- It extends WorldCoder with a Bayesian hypothesis space over provisional objects, incomplete causal explanations and unresolved interactions, shared by exploration and program revision — [arXiv 2607.01531](https://arxiv.org/abs/2607.01531)
- On the 25 public games (Claude Opus 4.8 high; 2,000-action budget per game; stall cutoff at >500 actions on a level): full system 78.4 ± 6.3 RHAE, 160/183 levels, 20/25 games. Without the Bayesian layer: 58.2 ± 8.3, 126/183, 12/25. Other agents in the same table: DreamTeam 38.1 (98/183, 6/25), "Continual" 20.5, OpenClaw 5.2. The base model alone scores 1.5% — [arXiv 2607.01531 v3](https://arxiv.org/html/2607.01531v3)
- "Ontology error" in practice: object-action-context outcome groups are scored by posterior predictive entropy; the groups with the largest n·entropy go to program synthesis for splitting; each resulting subgroup becomes an exploration priority based on how often its most common outcome fails to dominate — [arXiv 2607.01531 v3](https://arxiv.org/html/2607.01531v3)
- Scope limits. It assumes deterministic, discrete environments. Hidden state is handled by adding replayed history to the state when it can be recovered deterministically, and irreducible randomness is declared out of scope. No seed count is given (standard errors are across games), and no open-weight model was tested — [arXiv 2607.01531 v3](https://arxiv.org/html/2607.01531v3)

**PoE-World (Piriyakulkij, Ellis et al., NeurIPS 2025 spotlight)**
- The world model is a weighted product of many small LLM-written Python "experts". Each expert is a distribution, so the product is probabilistic and handles stochasticity. Partial observability is handled by conditioning on the full action-observation history — [arXiv 2505.10819](https://arxiv.org/html/2505.10819v4)
- Atari results with a planner (mean ± sd): Pong −12.33 ± 0.88 vs WorldCoder −17.00 ± 3.00 and ReAct −20.00; Montezuma's Revenge 100 ± 0 vs 0 for WorldCoder, ReAct and PPO at 20M steps. It learns from fewer than 1,000 demonstration frames — [arXiv 2505.10819](https://arxiv.org/html/2505.10819v4)
- Cost and limits. It uses gpt-4o (~$20 per world-model run, ~8 h). Planning often uses up to 100 CPUs, and most runs finish within 24 h. The MR model is 4,000+ lines against WorldCoder's <100. Planning succeeds in only 4-5 of 9 MR attempts. Inputs are symbolic objects (OCAtari), not pixels, and the method "does not address exploration" — [arXiv 2505.10819](https://arxiv.org/html/2505.10819v4)
- WorldCoder (NeurIPS 2024, older) writes transition and reward code and revises it when it conflicts with data, and it assumes determinism. In the PoE-World comparison it "hallucinates abilities" (e.g. letting the player fly) — [WorldCoder, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/820c61a0cd419163ccbd2c33b268816e-Paper-Conference.pdf); [arXiv 2505.10819](https://arxiv.org/html/2505.10819v4)

**OneLife (ICLR 2026)**
- It models dynamics as conditionally-activated programmatic laws (precondition-effect) in a probabilistic programming framework, aimed at stochastic dynamics with sparse rule activation and learned from unguided, single-life exploration. It beat a strong baseline on 16 of 23 Crafter-OO scenarios. The abstract does not name the LLM — [arXiv 2510.12088](https://arxiv.org/abs/2510.12088)

**AutumnBench / WorldTest (Warrier, ..., Tenenbaum, Ellis, Tavares; 2025, ICML 2026)**
- The benchmark has 43 interactive grid-world environments and 129 tasks (masked-frame prediction, planning, rule-change detection), with reward-free exploration followed by a test in a related environment. 517 humans outperform the frontier models, and "scaling compute improves performance only in some environments". The ICML version attributes the gap to exploration and belief updating — [arXiv 2510.19788](https://arxiv.org/html/2510.19788v3); [ICML 2026 poster](https://icml.cc/virtual/2026/poster/64404)

**Our own stack (local evidence)**
- Franzen's Milestone 2 write-up: "completely turning off the original text-based world model mechanism worked best" once context was larger, and "a stronger step-verification hint did not improve the measured score" — [Franzen WRITEUP, local](D:\ARC AGI 3\notebooks\milestone2\dfranzen\WRITEUP.md)
- Lord Han Solo's Milestone 2 source has `save_module`: code is persisted only if its tests pass against frozen observations. This is a light form of verified code retention, with no ablation published — [milestone2 README, local](D:\ARC AGI 3\notebooks\milestone2\README.md)

### Inferences
- **Full executable world model plus exact-replay verification is infeasible at our scale.** Rodionov's verification arm costs 148-222M weighted tokens per 25 games, about 6-9M per game, against our ~0.2M generated tokens per game. Even his textual arm is about 2.5-4M per game. No ARC-AGI-3 world-model result exists for an open model of our size.
- **A minimal version that fits:**
  - Keep the model's retained Python helpers (already in Franzen's harness) and add one optional retained `predict(frame, action)`.
  - The harness, not the model, replays that function against recorded transitions on CPU for zero tokens. It scores interior cells only, since Franzen's `gameplay_changed` already excludes a 4-cell border, and it masks detected status-bar components, as Rudakov does before hashing (Q2).
  - Rodionov's protocol also needs only settled frames: animation frames are excluded from the exact test.
  - These three choices remove the failure that sank our assay lever (HUD and counter cells breaking a 90% exact match).
  - Expect a small effect: Rodionov's own verifier advantage was narrow in strong-model cells, and Franzen saw no gain from stronger verification prompting.
- **Consistency evidence favors OPINE-style directed exploration over verification.** Its ablation moved games completed from 12 to 20 of 25, the largest swing in the literature here, and it targets exactly the tunnel vision Rodionov names as most damaging on first levels. A cheap port: the harness keeps a table of (object color/shape, action) → outcome-class counts from segmentation diffs, computes per-group outcome entropy on CPU, and lists the 2-3 most ambiguous object-action pairs in the opener when a level stalls. The table costs zero generation tokens; listing the pairs adds a few hundred tokens to the opener. This is untested on any open model (inference).
- **Stochasticity and HUDs:** PoE-World handles them with probabilistic experts, OneLife with conditional laws, OPINE declares randomness out of scope, and Rodionov uses an override hook. None reports an explicit HUD-masking ablation. ARC-AGI-3 games are deterministic per the Franzen game-over prompt ("the game is deterministic"), so the practical problem is timers and counters, not randomness, and masking handles it.

### Gaps
- No paper reports a code world model on ARC-AGI-3 with an open-weight model in the 20-80B active range. The only open-model ARC-AGI-3 agent found (AERA, Qwen2.5-0.5B) is in Q2.
- No paper reports equal-token comparisons (textual vs verified) on ARC-AGI-3; Rodionov reports cost but not score at matched cost.
- OPINE-World's NL ablation, its ε-greedy baseline and its per-run variance appear only in figures, and there is no seed count.
- No explicit treatment of HUD, timer or counter cells appears in any world-model verification paper. Only Rudakov's graph explorer reports masking status bars.

---

## Q2. Exploration strategies for unknown-rule games: systematic probing, novelty/state-graph search, hybrid LLM + search. Measured results on ARC-AGI-3?

### Takeaway
In the 2025 preview, classical exploration (frame-change CNN, state graphs) beat every LLM entry on levels. ARC Prize then redesigned the games to resist brute force, and StochasticGoose reportedly fell to 0.25% on the launch benchmark. A training-free graph explorer with status-bar masking is well documented and runs on CPU for zero tokens, but it degrades beyond the first 2-3 levels of large-state games. No verified result shows an open-weight LLM + search hybrid adding levels on ARC-AGI-3. The relevant use for us is as a stall-triggered probe, not as a solver.

### Cited Findings
- Preview competition top three (July-August 2025; 3 public and 3 private games). StochasticGoose (Tufa Labs) 12.58%, 18 levels, 2 games, 255,964 actions, using a CNN with "simple RL" that predicts which actions change the frame. Blind Squirrel 6.71%, 13 levels, using a state graph from frames, pruning loop-causing actions, and a ResNet18 value model that is back-labeled with distances and retrained toward the next milestone. Explore It Till You Solve It 3.64%, 12 levels, 278,158 actions. The best LLM entry by levels, Fluxonian (DSL + LLM), scored 8.04% but completed only 5 levels — [ARC Prize 30-day learnings](https://arcprize.org/blog/arc-agi-3-preview-30-day-learnings)
- ARC Prize's lessons: "AI agents struggled to efficiently make progress"; humans "explore briefly, then execute successfully"; some games were "too friendly to random search", so future games are designed to resist brute force — [ARC Prize 30-day learnings](https://arcprize.org/blog/arc-agi-3-preview-30-day-learnings)
- StochasticGoose encodes 64x64 frames with a four-layer CNN that learns which actions change the frame — [ARC-AGI-3 technical report](https://arxiv.org/html/2603.24621v2). On vc33 it spent nearly 350 clicks with no result before it "learns" what is clickable — [ARC Prize 30-day learnings](https://arcprize.org/blog/arc-agi-3-preview-30-day-learnings). It reportedly scored 0.25% on the full launch benchmark (secondary source) — [DataCamp](https://www.datacamp.com/blog/arc-agi-3)
- **Rudakov et al. graph explorer** (training-free; AAAI 2026 workshop; code at github.com/dolphin-in-a-coma/arc-agi-3-just-explore):
  - Frames are segmented into single-color components, and probable status bars are detected and masked before hashing, so the state ID is the hash of the masked image.
  - Click targets fall into 5 priority tiers by size, morphology and color salience.
  - It tries an untested action of priority ≤ p in the current state, otherwise takes the shortest path to the nearest state with one, otherwise raises p.
  - [arXiv 2512.24156](https://arxiv.org/html/2512.24156v1)
- Rudakov results:
  - At 4,000 interactions per game (median of 5 runs) it solved 19 levels over 6 games. Random play solved 6 private plus 3 public levels, and the LLM+DSL baseline solved 5 private levels, "underperform[ing] even a random policy".
  - Favoring untested actions without full graph search dropped as66 from 7 levels to 4.
  - Full 8-h runs: median 16 private and 14 public levels. The official result was 12 levels (3rd), blamed on a bug where reset-triggering actions were never marked tested.
  - Performance degraded on ft09 level 6+ and ls20 level 3+ ("exhaustive exploration became intractable"), and the method assumes determinism and full observability.
  - [arXiv 2512.24156](https://arxiv.org/html/2512.24156v1)
- AERA (EXPLORE → VERIFY → PLAN; Qwen2.5-0.5B): RHAE 0.2116 on the public 25, 4/25 solved, against 0.0000 for the random and no-explore baselines. The linked Kaggle code reports RHAE 0.30 on the 55-game private evaluation. The same paper argues the public set cannot separate exploration from trivial heuristics — [arXiv 2605.25931](https://arxiv.org/abs/2605.25931). A search snippet attributes a BFS "pre-solve before LLM planning" Kaggle hybrid to this paper, but the abstract does not describe it, so it is unverified — [search result for arXiv 2605.25931](https://arxiv.org/pdf/2605.25931)
- OPINE-World's directed (ontology-error) exploration: +20.2 RHAE over the same system without it (Q1). An ε-greedy baseline was run but reported only in a figure — [arXiv 2607.01531 v3](https://arxiv.org/html/2607.01531v3)
- ARC-AGI-3 technical report: both preview winners "used informed search, exploring as much of the action space as possible in hopes of hitting a winning sequence by chance". It cites "limitations in exploration strategies, hypothesis revision, and efficient planning under uncertainty" — [ARC-AGI-3 technical report](https://arxiv.org/html/2603.24621v2)
- ARC-AGI-3 technical report: official runs are capped at 5x the human median action count per level, and per-level score is (h/a)² capped at 1.15 — [ARC-AGI-3 technical report](https://arxiv.org/html/2603.24621v2). Rodionov's discarded sk48 block (1,008 actions against a 61-action baseline, >16x) suggests the API did not enforce such a cap in his runs — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)
- A Stanford CS224R project replaces Rudakov's hand-coded priority with learned priority functions (needs training; out of scope) — [CS224R project](https://cs224r.stanford.edu/projects/pdfs/Kyle%20Avery%20Feinstein%20Steve%20Roy%20Mendeleev%20Ryan%20Bookman%20submission_416280185/CS_224R_Project_Paper-3.pdf)

### Inferences
- **Hybrid design.** A Rudakov-style explorer costs zero LLM tokens, and tokens are our binding resource. Its cost is environment actions (RHAE penalty) and wall-clock time. A hybrid should therefore fire only on levels that are otherwise headed for zero credit, for example level 1-2 with no progress after X tokens, the same signal our scheduler's C-term already tracks.
  - The explorer runs a bounded burst (a few hundred actions) of untested-action probing over masked-hash states and returns a compact action → effect table plus any newly reached states to the model.
  - The bound should respect the possible 5x-baseline cap: if the cap is enforced, brute force must stay under 5n per level.
- **Do not expect the explorer to solve deep levels.** Its gains in the literature are concentrated in early levels, and it collapses at ls20 level 3+ and ft09 level 6+. That matches our need, rescuing level-1/2 stalls, and not the depth that pays quadratically.
- **The CNN action-effect learner is a different trade.** It is tiny online learning, not LLM training, and would run on CPU. Its value collapsed once games resisted brute force, so it is weaker evidence than the graph explorer.
- **Our repo already contains the pieces.** `agent/classical_solver.py` and `agent/segmentation.py` already implement novelty search over the action graph with ACTION6 limited to object centers ([CLAUDE.md, local](D:\ARC AGI 3\CLAUDE.md)). The missing pieces are status-bar masking in the state hash, the frontier shortest-path logic, the reset-marking fix, and the hand-off to the LLM.

### Gaps
- No published measurement exists of an LLM + classical-explorer hybrid adding levels on ARC-AGI-3 over the LLM alone, for any model size.
- It is not confirmed whether the Kaggle competition environment enforces the 5x-human-baseline action cap, or what each environment step costs in wall-clock.
- StochasticGoose has no primary write-up. Its 0.25% launch figure is secondary.

---

## Q3. Test-time compute allocation within a game: restarts with fresh context, independent attempts, best-of-n, parallel hypotheses. When does restarting beat continuing?

### Takeaway
Outside ARC-AGI-3, independent parallel attempts (best-of-N) are the most reliable test-time scaling win for agents (+7 points on GAIA), while reflecting at every step does not help. Multi-turn degradation research also supports "consolidate, then restart in a fresh conversation" over continuing a degraded context. On ARC-AGI-3 itself:
- The biggest harness effect is the opposite of restarting: retaining reasoning plus compaction (frontier models only).
- On our stack, summarization, refresh and compaction were all neutral or negative.
- No ARC-AGI-3 study isolates restart-vs-continue.

The one consistent positive on our stack, cross-game allocation, is already in place.

### Cited Findings
- "Scaling Test-time Compute for LLM Agents" (GAIA validation, 165 questions, GPT-4.1; one question ≈ 0.6 pt):
  - Best-of-N 63.03 vs 55.76 baseline (+7.27). Step-wise BoN +3.03, beam search +1.21, DVTS +0.
  - Reflection at every step 55.15 (−0.61). Reflection only when a step scores below 2 reached 56.36 (+0.61, within noise).
  - List-wise verification and merging beat scoring and voting by 2.4-4.9 points.
  - Mixing models raised pass@4 from 69.14 (GPT-4.1 only) to 74.55.
  - [arXiv 2506.12928](https://arxiv.org/html/2506.12928v1)
- "LLMs Get Lost in Multi-Turn Conversation" (ICLR 2026):
  - The average drop is 39% across six tasks: aptitude falls 16% (non-significant) while unreliability rises 112%.
  - Lowering temperature "is ineffective", and unreliability stays ~30% even at temperature 0.
  - Recap (consolidating all info at the end) recovers 50.4 → 66.5 for GPT-4o-mini and 59.1 → 76.6 for GPT-4o, against 86.8 / 93.0 for single-turn. Snowball recovers 15-20%.
  - The authors recommend "try again" in a new conversation, and to "consolidate before retrying".
  - [arXiv 2505.06120](https://arxiv.org/html/2505.06120)
- ARC Prize on GPT-6 Astra (Semi-Private), where the harness alone moves scores a lot:
  - The Provider Adapter harness preserves opaque reasoning state between requests and compacts long conversations. It scored 96.7-99.9% across effort levels, against 17.5-62.7% for the Standard (notes-only) harness.
  - It used 49% fewer total tokens on the 167 game-reasoning pairs both harnesses solved and ran 3.66x faster. No ablation separates retained reasoning from compaction.
  - [ARC Prize blog, Astra](https://arcprize.org/blog/astra)
- Secondary report: OpenAI's retained-reasoning + compaction harness moved GPT-5.6 Sol from 13.3% to 38.3% on the public set with the same weights — [Agentpedia (secondary)](https://agentpedia.codes/blog/gpt-5-6-sol-arc-agi-3-agent-harness-guide)
- Duck/Franzen: the Duck harness deliberately retains the model's thinking in history, and "removing it leads to a large regression in score" — [Franzen WRITEUP, local](D:\ARC AGI 3\notebooks\milestone2\dfranzen\WRITEUP.md)
- Franzen: "summaries inserted into the history and summaries replacing preceding context. Neither gave a clear improvement". Resume-prompt variants also gave no consistent gain — [Franzen WRITEUP, local](D:\ARC AGI 3\notebooks\milestone2\dfranzen\WRITEUP.md)
- Rodionov's agents restart only on technical failure: a fresh conversation plus recovery prompt after 30 min of inactivity, up to 10 times. A level that makes no progress twice ends the run. Neither mechanism has a measured effect — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)
- Rodionov's GAME_OVER protocol forces a "death analysis" before RESET. Franzen's game-over prompts likewise force diagnosis of the death frame and forbid replaying the fatal sequence ("the game is deterministic"), with no isolated measurement — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2); [Franzen WRITEUP, local](D:\ARC AGI 3\notebooks\milestone2\dfranzen\WRITEUP.md)
- Symbolica's Arcgentica uses an orchestrator that never touches the environment, with subagents that return compressed summaries (effectively a fresh context per sub-task). It scored 36.08% on the public set (113/182 levels, 7/25 games, $1,005, Opus 4.6), self-reported and unverified — [Symbolica blog](https://symbolica.ai/blog/arc-agi-3); [ARC-AGI-3 technical report](https://arxiv.org/html/2603.24621v2)
- Duck Milestone 1: mean 1.6002 ± 0.4475 over 20 runs per game (Qwen 3.6 27B). Some games had over 40% of levels solved while others never solved level 1. "The solvability of a game [is] dependent on model capability, while the cost is mostly dictated by the harness" — [Tufa Labs Duck write-up](https://tufalabs.ai/research/duck-harness/)
- Franzen's cross-game scheduler, with priority P = (A+B)·C, where C is a Gaussian fade fitted to 725 level attempts: completion probability falls with actions (scale 115) and tokens (scale 62,000) spent on a level — [Franzen WRITEUP, local](D:\ARC AGI 3\notebooks\milestone2\dfranzen\WRITEUP.md)

### Inferences
- **Best-of-N on ARC-AGI-3 is limited.** The environment cannot be forked, so best-of-N there means either sequential re-attempts of a level (each costs actions and resets) or best-of-N over plans scored in a simulator, which needs the world model from Q1. The cheapest consistency analogue is a second, independent fresh-context attempt at a stalled level.
  - The game is paused while that stream runs on a consolidated brief: verified facts, the action→effect table, and the hypotheses already falsified.
  - This is the "consolidate before retrying" recommendation applied at the scheduler's eviction handover, which Franzen already uses as the natural re-prefill point, so prefix-cache cost is roughly unchanged.
- **The evidence is mixed on our stack.** The GAIA and multi-turn evidence favors restarting, but Franzen's summary-replacement and our refresh and compaction results were neutral or negative. The difference may be timing: those levers fired on all games or at evictions, not specifically on low-C stalled levels. A stall-only restart at level 1-2 is untested; this is the inference, not a finding.
- **Diversity matters more than repetition.** Mixing models raised GAIA pass@4 by 5.4 points. With one fixed model, the available diversity is the start: different seed, different first hypothesis (an OPINE-style ambiguous-pair list), and the context-free brief. Lowering temperature does not fix multi-turn unreliability, consistent with our temperature results.
- **Retained reasoning plus compaction is the largest ARC-AGI-3 harness effect anywhere**, but our memory file notes it is unproven on the open model and blocked by a chat-template key-name risk. That is a known item, not new.

### Gaps
- There is no ARC-AGI-3 (or comparable interactive game) measurement of restart-with-fresh-context against continuing on stalled levels, for any model.
- There is no published equal-token comparison of N independent shorter attempts against one long attempt per level on ARC-AGI-3.
- The Astra harness ablation does not separate retained reasoning from compaction.

---

## Q4. Memory and knowledge transfer across levels and across games (episodic memory, skill libraries, Voyager-style code libraries)

### Takeaway
On web and SWE agents, distilled strategy memory gives modest gains (+3 to +8 points), retrieving the single most relevant item beats retrieving several, and memory multiplies the value of parallel attempts. On ARC-AGI-3 the failure that memory should address ("solved the level but didn't learn the game") is documented. The cheap within-game mechanisms (retained functions, level-transfer prompts) are in Franzen's baseline. Cross-game text memory has not clearly helped on our stack.

### Cited Findings
- ARC Prize analysis of 160 GPT-5.5 and Opus 4.7 replays named three systematic errors: a true local effect paired with a false world model, wrong abstractions borrowed from familiar games, and "solved the level but didn't learn the game" (no lock-in of the winning rule for the next level) — [ARC Prize blog](https://arcprize.org/blog/arc-agi-3-gpt-5-5-opus-4-7-analysis); [The Decoder (secondary)](https://the-decoder.com/even-the-latest-ai-models-make-three-systematic-reasoning-errors-arc-agi-3-analysis-shows/); [Towards AI (secondary)](https://pub.towardsai.net/françois-chollet-quit-google-to-build-the-ai-test-llms-cant-pass-humans-100-gpt-5-5-0-43-3eca944549b1)
- DreamTeam ("Workspace Optimization", a workspace not weights) raised a protocol-matched agent from 36% to 38.4% on the public 25 (mean of 2 runs) with 31% fewer actions. Its lead over humans crossed over at ~5.3 h, which the authors attribute to rebuilding workspace at each level transition while "a human reuses a mechanic learned at one level at the next almost for free" — [arXiv 2605.09650](https://arxiv.org/abs/2605.09650); [search summary](https://arxiv.org/pdf/2605.09650)
- ReasoningBank (Google, 2025; Gemini 2.5 and Claude 3.7 only, no open models):
  - WebArena success +8.3 / +7.2 / +4.6 points over no memory, and +3.7 to +6.2 over the best of Synapse and AWM, with 0.7-1.4 fewer steps.
  - SWE-bench Verified +4.6 (Flash) and +3.4 (Pro).
  - Adding failure-derived items helped ReasoningBank (+3.2) but hurt AWM (−2.2).
  - Retrieving 1 experience was best: 49.7 for one, falling to 44.4 for four.
  - Memory-aware parallel scaling at k=5 reached 55.1 against 52.4 without memory aggregation.
  - [arXiv 2509.25140](https://arxiv.org/html/2509.25140v1)
- Agent Workflow Memory (ICML 2025): +24.6% relative step-wise success on Mind2Web cross-task and +51.1% relative on WebArena, with fewer steps — [AWM, PMLR](https://proceedings.mlr.press/v267/wang25bx.html); [arXiv 2409.07429](https://arxiv.org/html/2409.07429v1)
- ACE (Agentic Context Engineering, ICLR 2026) keeps an evolving "playbook" of strategies, updated by generation, reflection and curation instead of compressed summaries. It reports +10.6% on agents and +8.6% on finance, adapts from execution feedback without labels, and on AppWorld matches the top production agent "despite using a smaller open-source model" — [arXiv 2510.04618](https://arxiv.org/pdf/2510.04618). That the model was DeepSeek-V3.1 is a secondary claim — [ML at Scale (secondary)](https://machinelearningatscale.substack.com/p/agent-context-engineering)
- Franzen (Milestone 2): retaining model-defined Python functions for the whole game "prevent[s] unnecessary token generation". A level-up prompt tells the model to carry forward mechanics, inspect new elements and reassess the goal. Combined with UNDO and action info, these "produced a large improvement" on the competition set (not isolated) — [Franzen WRITEUP, local](D:\ARC AGI 3\notebooks\milestone2\dfranzen\WRITEUP.md)
- Lord Han Solo's `save_module` keeps code only if its tests pass on frozen observations, a verified skill library. No ablation was published — [milestone2 README, local](D:\ARC AGI 3\notebooks\milestone2\README.md)
- Our own lever history ([CLAUDE.md, local](D:\ARC AGI 3\CLAUDE.md)):
  - Solved-level memory (rellik13's port): +2.8 LB for him, neutral for us.
  - Cross-game notes: +2.0 levels at equal tokens, not established.
  - Seeded cross-game lessons: −3.8 levels.

### Inferences
- **ReasoningBank's top-1 result points to precision over volume.** Pinning one relevant fact helps; pinning many hurts. That is consistent with our seednotes loss (12 seed lessons at game start).
- **A verified mechanics module is the gap memory should fill.** The documented ARC-AGI-3 failure is not losing the rule text but failing to lock in a working mechanic. The best-matched cheap mechanism is a per-game, test-gated code memory: functions retained only if they reproduce recorded transitions (Lord Han Solo's `save_module` idea, verified by the harness on CPU as in Q1). This is unmeasured anywhere for ARC-AGI-3.
- **Cross-game memory has weak support.** Most of the hidden-set games are distinct mechanics, and our two cross-game attempts were null or negative. Expected value is low.
- **Memory pays off through repeated attempts.** ReasoningBank's MaTTS result suggests memory helps most when combined with repeated attempts, for example a re-attempt of a stalled level (Q3) that starts from a curated brief rather than the whole history.

### Gaps
- No ARC-AGI-3 measurement exists of cross-level or cross-game memory for any model besides our own and rellik13's Kaggle draws, which are inside LB noise (sd ~4).
- Voyager-style skill-library numbers were not re-verified in this pass (2023, older). AWM and ReasoningBank are the best-measured current analogues.
- No memory method has a measurement on open models under ~100B. ReasoningBank tested only proprietary models, and ACE's open-model claim is secondary.

---

## Q5. ARC Prize 2025/2026 technical reports and ARC-AGI-3 preview/Milestone write-ups: which harness features did top systems credit?

### Takeaway
Credited features fall into four families:
- **Exploration/search:** the preview winners.
- **Perception and execution plumbing for a Python-REPL agent:** Duck in Milestone 1, Franzen in Milestone 2.
- **History and context management:** Duke, Arcgentica, Astra's adapter.
- **Verified executable world models with directed exploration:** the frontier-model research agents.

Only perception/plumbing and context management have been demonstrated with an open model on one GPU. Tufa's own Milestone 2 method (LB ~52) is unpublished.

### Cited Findings
- Preview (2025): StochasticGoose (CNN action-effect learner), Blind Squirrel (state graph + value model) and the Rudakov graph explorer took the top 3. LLM entries trailed on levels — [ARC Prize 30-day learnings](https://arcprize.org/blog/arc-agi-3-preview-30-day-learnings)
- ARC-AGI-3 technical report:
  - Opus 4.6 scored 0.0% without a harness and 97.1% with the Duke harness on a TR87 variant, but 0.0% under both on BP35. Duke lets the model run arbitrary Python to selectively retrieve and transform its action history.
  - Arcgentica's orchestrator and subagents return compressed summaries.
  - "maintaining a naive rolling window of observations quickly exhausts a model's context budget"; systems "struggle to achieve consistent performance without significant external scaffolding".
  - It warns that harnesses tuned to public environments inflate scores.
  - [ARC-AGI-3 technical report](https://arxiv.org/html/2603.24621v2)
- Milestone 1 winner, Duck (Tufa Labs; Qwen 3.6 27B FP8; single GPU):
  - A minimal coding harness with a Python REPL whose observations are Python variables, plus pre-built helpers, image and text representations of the grid, eviction of the oldest messages, and 20 tries per game.
  - Mean 1.60 ± 0.45 on the public 25.
  - About "an order of magnitude cheaper" than the executable-world-model agent (GPT-5.4, best of 2) while solving "a similar set of games".
  - Improvement areas named: "context management and perception".
  - [Tufa Labs Duck write-up](https://tufalabs.ai/research/duck-harness/)
- Milestone 2, Franzen (LB 27.89; Qwen3.8-Flash-Next W4A16, SGLang, 10 streams x 128K):
  - **Credited:** a better model ("each switch brought a substantial improvement"); exposing animation frames as REPL variables (the "strongest benefit" among perception changes, with a hint only when transient pixels exist); 10x image upscale (the "biggest score improvement" among image changes); difference images; game-over frames; UNDO; no-op, stale-state and terminal guards on interior-board change; larger context with prefix-cache engineering (93.43% prompt tokens reused); retained functions; a token-throughput focus; and the cross-game priority scheduler.
  - **Not helpful:** structured world-model updates (disabling them was best), summarization, resume-prompt variants, composite animation images, stronger verification hints, repeated-state, no-op-memory and death-ledger guards, and more elaborate priority rules.
  - [Franzen WRITEUP, local](D:\ARC AGI 3\notebooks\milestone2\dfranzen\WRITEUP.md)
- The other public Milestone 2 entries (local summary):
  - rellik13: 14.49 → 22.53 "from FP8 KV plus longer history alone".
  - Lord Han Solo: `save_module` test-gated code persistence and a strategy-audit prompt.
  - face-of-agi: a serving rebuild (33 live games).
  - All are stock Duck + Flash-Next with no training.
  - [milestone2 README, local](D:\ARC AGI 3\notebooks\milestone2\README.md)
- Frontier research agents on the public 25 (all API models; public-set saturation caveat):
  - OPINE-World 78.4 RHAE (Opus 4.8) — [arXiv 2607.01531 v3](https://arxiv.org/html/2607.01531v3)
  - Rodionov verification arm 74.78 (gpt-5.5 xhigh) and 98.97 (gpt-5.6-sol xhigh) — [arXiv 2607.15439](https://arxiv.org/html/2607.15439v2)
  - DreamTeam 38.4 — [arXiv 2605.09650](https://arxiv.org/abs/2605.09650)
  - Arcgentica 36.08 — [Symbolica blog](https://symbolica.ai/blog/arc-agi-3)
  - Schema claims "~99%" on public (self-reported, title only; not checked) — [Schema harness](https://schema-harness.github.io/)
- Astra: the provider harness's retained reasoning plus compaction reached 96.7-99.9% Semi-Private, against 17.5-62.7% for the Standard harness — [ARC Prize blog, Astra](https://arcprize.org/blog/astra)

### Inferences
- **Feasibility inventory for our constraints** (one GPU, fixed Qwen3.8-Flash-Next, offline, ~0.2M generated tokens/game; consistency focus):

  | Method | Best evidence | Effect (n) | Compute | Feasible here? | Consistency relevance |
  |---|---|---|---|---|---|
  | Directed exploration of ambiguous object-action pairs (OPINE ontology error) | 2607.01531 | +20.2 RHAE, games 12 → 20/25 (25 games, Opus 4.8) | CPU stats + small prompt | Yes, as a harness-side entropy table plus a stall hint; untested on open models | High: targets level-1 tunnel vision |
  | Stall-triggered classical graph probe (masked-hash states, untested-first, frontier BFS) | 2512.24156; preview | 19 vs 9 levels (random) at 4k actions; median of 5 runs | 0 tokens; env actions | Yes; partly built in `agent/classical_solver.py` | Medium: early levels only; collapses on deep or large-state levels |
  | Harness-side replay verification of the model's retained predictor (interior cells, settled frames, status bars masked) | 2607.15439 | verification top in 4/4 cells, often narrowly; 1.8-3.2x cost with frontier models | CPU replay is free; model-side cost is what matters | Partly: only the free CPU check; full renderer authoring is too token-heavy | Low-medium |
  | Fresh-context re-attempt of a stalled level from a consolidated brief | 2505.06120; 2506.12928 | Recap +16-17 pts (non-game); BoN +7.3 (GAIA, n=165) | Re-prefill at eviction handover | Yes; untested on ARC-AGI-3; our summary and refresh levers were neutral | Medium-high in principle |
  | Test-gated code memory (save only helpers that reproduce recorded transitions) | Lord Han Solo source | not measured | CPU tests | Yes | Medium: addresses "solved but didn't learn" |
  | Top-1 strategy memory (ReasoningBank-style) | 2509.25140 | +3.4 to +8.3 pts (web, SWE; proprietary models) | small prompt | Yes; our cross-game variants were null or negative | Low |
  | Retained reasoning plus compaction | Astra blog | 17.5-62.7 → 96.7-99.9 (frontier) | template-dependent | Blocked by template risk (known) | High if it transferred |
  | Executable world model + planner (Rodionov or PoE-World scale) | 2605.05138; 2505.10819 | strong with frontier models | 6-9M weighted tokens/game; PoE: 100 CPUs, 24 h | No | n/a |
  | Online CNN action-effect learner (StochasticGoose) | preview | 18 levels in preview; reportedly 0.25% at launch | CPU | Technically yes; evidence collapsed post-redesign | Low |
  | Weight training / RL / SFT | Tufa's suspected route | n/a | GPU training | Out of scope | n/a |

- **Every documented top-scorer gain on our hardware came from plumbing, perception and allocation**, not world models or memory. That is consistent with Duck's finding that solvability tracks the model while cost tracks the harness. The methods with the best consistency mechanism (directed exploration, stall-triggered probing or re-attempts) are measured only on frontier models or outside ARC-AGI-3, so any port is a bet, to be judged on the rerun profile.

### Gaps
- Tufa Labs' Milestone 2 method (LB ~52, per our memory file) has no write-up, and no official Milestone 2 winners page was found.
- I did not open the ARC Prize 2025 technical report (arXiv 2601.10904, ARC-AGI-2 refinement loops). Its relevance to interactive ARC-AGI-3 harnesses is unverified.
- The Arcgentica harness internals (`/blog/arcgentica`) and the Schema harness were not read. Only headline numbers are recorded, and both are self-reported.
- DreamTeam's architecture details and models are not given in the abstract, and OPINE-World's table lists it at 38.1 rather than 38.4 (a different run or protocol).
