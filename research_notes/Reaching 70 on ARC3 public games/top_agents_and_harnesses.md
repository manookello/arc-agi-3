# Top ARC-AGI-3 agents and harnesses: how they score, and what could transfer to a small offline open model

Research date: 2026-10-06. Sources are mostly July-September 2026. Most web pages were read through a summarizing fetch tool, so exact wording in "quotes" may be paraphrased. Wherever a number is my own arithmetic, it is marked **(computed)**. Local project files are cited by path; they are first-hand copies of public material (Kaggle write-ups) or the team's own notes.

Context for the reader: every ~100 result below is **self-reported on the 25 public games** (183 levels, human baseline 17,135 actions in total) and uses a **frontier API model**. ARC Prize's own "verified" numbers are on the **semi-private** set. No source reports an ARC-AGI-3 result for an open-weight model outside the Kaggle competition.

---

## Q1. What do ARC Prize's official results and the lab reports say about GPT-6 Astra, Fable 5 and the other top agents? What is the "provider-adapter harness", and why does it lift 62.7 to 99.9?

### Takeaway
The "Provider Adapter" harness is ARC Prize's evaluation harness adapted to each provider's stateful API. It keeps the model's **opaque reasoning state between requests** and **compacts** long conversations, where the Standard harness only carries notes the model chooses to write. On the same weights it is worth +37 points for Astra, +44 for GPT-6.1 Sol, +25 for GPT-5.6 Sol (OpenAI's own test) and +25 for Gemini 3.8 Flash. It also uses fewer tokens. The mechanism is context continuity, not extra compute. Fable 5 has **no verified ARC Prize ARC-AGI-3 score**. Its ~97 comes from third-party harnesses (Duke's PRO-LONG, Schema).

### Cited Findings
**GPT-6 Astra (ARC Prize blog, 2026-09-03)**
- Standard harness: 62.7% on the semi-private set at max reasoning effort, for $26,098. Across reasoning levels it ranged from 17.5% (low) to 62.7% (max), at a cost of $26,098-$49,791. — [ARC Prize: OpenAI's GPT-6 Astra on ARC-AGI-3](https://arcprize.org/blog/astra)
- Provider Adapter harness: 99.9% at high effort for $18,817. Across reasoning levels it ranged from **96.7% ("none") to 99.9% (high)**, at $17,332-$23,457. — [ARC Prize Astra blog](https://arcprize.org/blog/astra)
- Definitions as ARC Prize gives them. The Standard harness "enables a model to carry forward notes it chooses to keep with it throughout the environment". The Provider Adapter "preserves opaque reasoning state between requests and uses compaction for longer conversations, allowing the model to reuse prior work." — [ARC Prize Astra blog](https://arcprize.org/blog/astra)
- On the 167 game/reasoning pairs that both harnesses solved, the Provider Adapter runs were "approximately 3.66x faster by aggregate recorded elapsed time and used 49% fewer total tokens". — [ARC Prize Astra blog](https://arcprize.org/blog/astra)
- Astra (max) "used fewer actions than the human baseline on 96.0% of levels and used 51.7% fewer actions per level on average". — [ARC Prize Astra blog](https://arcprize.org/blog/astra)
- The blog says Astra invented its own algebraic notation and built game-specific parsers, state models and solvers "when using the PRO-LONG harness with code execution access". This wording comes from the fetch summary and is **unverified**; it is not clear whether ARC Prize itself ran PRO-LONG. — [ARC Prize Astra blog](https://arcprize.org/blog/astra)
- Press coverage frames the gap as "the harness is worth about a third of the final score". — [The Next Web](https://thenextweb.com/news/openai-astra-arc-agi-3-harness-62-7-vs-99-9-benchmark-revisions); [beam.ai](https://beam.ai/agentic-insights/gpt-6-astra-ai-agents)
- A headline says OpenAI sells Astra "but not the system that scored 98.6%". The article body would not load, so the 98.6% figure is **unverified** and its context is unknown. — [The New Stack](https://thenewstack.io/openai-astra-harness-arc-agi-3/)

**Other models under both harnesses**
- GPT-6.1 Sol: 52.7% for $7.6K (Standard) and 96.4% for $4.4K (Provider Adapter). ARC Prize: "comparable to GPT-6 Astra's 99.9% but at a 77% lower cost". — [ARC Prize on X](https://x.com/arcprize/status/2105391846067249649)
- Gemini 3.8 Flash. Standard: high 10.37%, medium 3.99%, low 5.99%. Provider Adapter: high **35.00%**, medium 24.20%, low 15.07%. — [ARC Prize results: Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash)
- OpenAI, 2026-07-29/30. GPT-5.6 Sol scored 13.3% on the public set with the official harness and **38.3%** with "retained reasoning" and "compaction" turned on in the Responses API, using "about 6x fewer output tokens". The article reports no ablation that separates the two settings. Its diagnosis is that the harness "was not letting it remember what it had learned". — [OpenAI](https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/); [OpenAI on X](https://x.com/OpenAI/status/2082616636989952217); [DEV summary](https://dev.to/alifar/openai-says-two-api-settings-tripled-gpt-56-sols-arc-agi-3-score-1de8)

**Official standard-harness levels (model alone)**
- Reported 2026-07-26: Opus 5 at 30.2% on ARC-AGI-3, previous record GPT-5.6 Sol (Max) at 7.8%, "Fable-class models ~20%". The article says official scores "count only the language model's own performance". — [The Decoder](https://the-decoder.com/anthropics-opus-5-blows-past-fable-5-and-gpt-5-6-sol-on-the-benchmark-designed-to-measure-real-intelligence/)
- At launch (March 2026), frontier systems scored below 1%. — [ARC-AGI-3 technical report, arXiv 2603.24621](https://arxiv.org/abs/2603.24621)

**Fable 5**
- ARC Prize had early access but did **not** run verified semi-private ARC-AGI-3 evals, citing Anthropic's data-retention terms for "Mythos-class" models. — [ARC Prize on X](https://x.com/arcprize/status/2064399134099153344)
- Its results page says "ARC-AGI-3 testing is ongoing". Only ARC-AGI-1/2 scores are shown (dated 2026-08-03). — [ARC Prize results: Claude Fable 5](https://arcprize.org/results/anthropic-claude-fable-5)
- This conflicts with The Decoder's "Fable-class ~20%", which may be unofficial. **Unresolved.** — [The Decoder](https://the-decoder.com/anthropics-opus-5-blows-past-fable-5-and-gpt-5-6-sol-on-the-benchmark-designed-to-measure-real-intelligence/)
- Fable 5 in third-party harnesses, on the public 25:
  - PRO-LONG with Claude Code: 82.1 best@2 at the default cap, and **97.4% best@2 at a 2,000-action cap for $1,750 in total**.
  - Schema: 84.4 best@2 with Claude Code, and 99.0 best@2 for $6,447.
  - Source: [PRO-LONG paper, arXiv 2607.20064](https://arxiv.org/html/2607.20064)

### Inferences
- The same pattern shows up in four models from three labs. Keeping the model's own reasoning plus a compacted history beats a stateless agent with self-curated notes, and costs **fewer** tokens: Astra −49% tokens, GPT-5.6 Sol 6x fewer output tokens. Continuity substitutes for re-derivation.
- Under the Provider Adapter, Astra at reasoning "none" (96.7) is almost level with "high" (99.9). Under the Standard harness, low-to-max effort spans 17.5 to 62.7. So once context is continuous, per-turn reasoning effort matters far less for a frontier model.
- For the smaller Gemini 3.8 Flash, effort still matters a lot even with the adapter (15 → 24 → 35). That is the closer analog for a small model.
- The provider gains rely on **provider-native**, likely trained, mechanisms: encrypted reasoning items, and server-side compaction the model was trained to consume. This is my inference; ARC Prize does not describe the adapter's internals.
  - An open model served by SGLang already "retains reasoning" if the harness keeps thinking text in history, which Franzen's does.
  - What it lacks is a compaction format the model was trained on. That may explain why summarization/compaction has not helped open-model teams (see Q4).

### Gaps
- No public spec or code for the Provider Adapter harness: compaction trigger, summary format, reasoning-item handling. No ablation of reasoning retention versus compaction for any model.
- No official per-level or per-action token figures for Astra, GPT-6.1 Sol or Gemini 3.8 Flash.
- The 98.6% figure (New Stack) and the "Fable-class ~20%" figure (The Decoder) could not be verified.

---

## Q2. What ablations exist (which component is worth how much), and what is known about token budgets per action or level?

### Takeaway
Clean ablations exist in five places:
- the Provider Adapter versus Standard pairs (Q1);
- PRO-LONG's tool ladder and log/workspace ablations;
- Tycho's world-model policy ladder;
- Twin's no-twin ablation;
- OpenAI's two-settings test.

Recurring results:
1. A **complete, queryable interaction log** beats model-written notes.
2. **Python access** is the largest single tool gain.
3. **Executable world models** add +6 to +32 points for frontier models, but at 85K-715K tokens per action.
4. **Forcing** model repair (the "trigger" policy) scores *worse* than letting the actor decide, even though the forced models are far more accurate.

Frontier harnesses spend roughly 10x our output-token budget per action.

### Cited Findings
**PRO-LONG (Duke; Fox, Wang, Rosu, Dhingra; arXiv 2607.20064, 2026-07-22)**
- Every observation, action and outcome is appended losslessly to `logs.txt`. The agent reads it with grep/sed/awk and Python ("programmatic memory"). Nothing is summarized. — [PRO-LONG](https://arxiv.org/html/2607.20064)
- Average gain of **+18.0 pp** (range 15.7-21.0) over a base coding agent across frontier models. Up to 76.1% pass@1. **4.2-5.8x fewer tokens** than the specialized harnesses it was compared with. — [PRO-LONG abstract](https://arxiv.org/abs/2607.20064)
- Tool ladder (GPT-5.5): Read only 23.1 → +grep/regex 27.2 → **+Python 38.3** → +Write/Edit 41.2. Python is worth more than 10 pp. — [PRO-LONG](https://arxiv.org/html/2607.20064)
- Workspace persistence (GPT-5.5): PRO-LONG scores 41.2 ± 3.5 with a persistent workspace and 40.7 ± 3.6 with it cleared every call, a drop of 0.5. The No-Log baseline drops from 24.0 to 19.9. The log, not the notes, carries performance. — [PRO-LONG](https://arxiv.org/html/2607.20064)
- Tool-call mix, PRO-LONG vs No-Log: Python 60.6% vs 40.8%; writing notes 4.6% vs 30.3%; log parsing 20.3% vs 0%. Without a log, the agent spends its calls on notes. — [PRO-LONG](https://arxiv.org/html/2607.20064)
- Truncating the log to the last 25 actions hurts, and "the gap widens with k" on long-horizon games. — [PRO-LONG](https://arxiv.org/html/2607.20064)
- Variance is large. GPT-5.5 scores 41.2 pass@1 but **60.1 best@5** (+18.9). One game (bp35) cost $298 alone. — [PRO-LONG](https://arxiv.org/html/2607.20064)
- Setup:
  - Text 64x64 grid, one hex character per pixel.
  - Animation frames are logged as `[frame 1/N]...[settled]`.
  - 500 actions per game, at most 20 per turn.
  - Actions are written to `actions.json`.
  - The prompt advises "short lists (1–2 actions) when testing a new hypothesis… scale up toward action_cap for proven sequences".
  - The base agent's context is ~250K tokens per turn.
  - Source: [PRO-LONG](https://arxiv.org/html/2607.20064)

**Tycho (Lehmann/Aioanei/Vahdati, TU Dresden/TIB/Amazon; arXiv 2607.28287, 2026-07-29; Apache-2.0)**
- Opus 4.8 policy ladder, RHAE / games / levels / actions:

  | Policy | RHAE | Games | Levels | Actions |
  |---|---:|---:|---:|---:|
  | no_world_model | 79.07 | 19 | 157 | 10,354 |
  | single (actor edits model) | 85.36 | 19 | 162 | 11,576 |
  | **orchestrator** (builder subagent on request) | **88.49** | 21 | 166 | 10,354 |
  | trigger (forced repair on verification failure) | 83.07 | 18 | 162 | 9,442 |

  The identical 10,354-action counts for two rows may be an extraction artifact. — [Tycho](https://arxiv.org/html/2607.28287)
- Key diagnostic: "trigger attains 88.1% accepted transition match… yet scores below single and orchestrator, whose accepted transition match is 13.9% and 16.2%." Trigger also made 1,192 builder calls, against 147 for orchestrator. — [Tycho](https://arxiv.org/html/2607.28287)
- Orchestrator with frontier models: GPT-5.6 Sol and Opus 5 both reach **100.00 RHAE** (25/25 games, 183/183 levels) in 7,766 and 6,641 actions respectively. — [Tycho](https://arxiv.org/html/2607.28287)
- Cost:
  - Opus 4.8, 25-game totals: no_world_model ~$5.66k, single ~$7.27k, orchestrator ~$5.78k, trigger ~$8.03k.
  - Output tokens: 32.8M / 34.3M / 35.8M / 63.1M.
  - Opus 5: ~$2.99k, with ~322M fresh input, 947M cache read, 50.7M cache write.
  - GPT-5.6 Sol: ~$4.47k.
  - Source: [Tycho](https://arxiv.org/html/2607.28287)
- Planner recommendations followed exactly: orchestrator (Opus 4.8) 35/68; GPT-5.6 Sol 634/644; Opus 5 109/129. — [Tycho](https://arxiv.org/html/2607.28287)

**Twin (Skoutnev, Acharya, Longhitano, Udell, Ellis, Drori; arXiv 2608.14490, 2026-08-14)**
- Same model, GPT-5.6 Sol: direct play **7.8** → off-the-shelf Codex harness **61.1** → Twin **93.3**. Twin clears 179/183 levels and 23 games, against 148 levels and 13 games without it. — [Twin](https://arxiv.org/html/2608.14490)
- Hard gate: "No scored move is issued while validation is nonempty". The executable twin must reproduce every past transition before the agent may act.
  - Plans come from BFS in the twin: depth 8 and 20K nodes normally, 14 and 30K for goal discovery.
  - `ExecuteChecked` halts at the first mismatch.
  - 92.9% of scored actions were pre-tested plans and 7.1% deliberate probes.
  - Source: [Twin](https://arxiv.org/html/2608.14490)
- Tokens: **~224K per scored action** (2.60B in total, 91.4 h wall clock). The no-twin ablation used ~48K per action. Rodionov's EWM used ~715K per action. — [Twin](https://arxiv.org/html/2608.14490)
- Lesson: "Building a usable world model is simpler than anticipated, whereas the harder problem is inferring the right goal." Prediction accuracy was 79.0% on first-seen state/action pairs, and the first goal hypothesis was right on 87.2% of the levels it cleared. The two unsolved games had accurate dynamics but unresolved goals (hidden timers, state-dependent goals). — [Twin](https://arxiv.org/html/2608.14490)

**Retrodict (ryanbbrown, 2026-07-19)**
- gpt-5.6-sol at max effort: **99.86 RHAE**, 183/183 levels, 7,703 actions, **660M tokens, $654**. About 5.5x fewer tokens than baseline1's best run (98.97 RHAE, 3.64B tokens, same model). — [Retrodict README](https://github.com/ryanbbrown/Retrodict)

**AVO (NVIDIA, 2026-08-21)**
- Opus 5: 100.00 RHAE, 6,624 actions. NVIDIA contrasts this with Opus 5 at ~30% under the official harness. **No component ablations** are published. — [NVIDIA AVO blog](https://developer.nvidia.com/blog/nvidia-avo-reaches-100-on-arc-agi-3-demonstrating-a-frontier-level-general-purpose-architecture-for-long-horizon-autonomous-agents/)

**Rodionov, "Executable World Models" (arXiv 2605.05138, 2026-05-06)**
- GPT-5.5 high: 15/25 games fully solved, mean per-game RHAE 58.12.
- GPT-5.4 high: 8 games, 41.29.
- Source: [arXiv 2605.05138](https://arxiv.org/abs/2605.05138); model names confirmed via [search abstract](https://arxiv.org/html/2605.05138v2)

**Token arithmetic (all computed from the figures above)**
- Retrodict: 660M / 7,703 ≈ **85.7K tokens per action**, ≈ 26.4M tokens per game.
- Tycho Opus 5: (322 + 947 + 50.7)M / 6,641 ≈ **199K tokens per action**, mostly cache reads.
- Tycho GPT-5.6 Sol: (69.8 + 949 + 512)M / 7,766 ≈ **197K tokens per action**.
- Tycho Opus 4.8 output tokens, assuming the 25-game totals above: orchestrator 35.8M / 10,354 ≈ **3.5K output tokens per action**, ≈ 1.43M output tokens per game; trigger ≈ 6.7K per action.
- Our budget: 700 tok/s × 9 h ≈ 22.7M generated tokens / 110 games ≈ **206K generated tokens per game**. At the public-set human pace (17,135 / 25 ≈ 685 actions per game) that is ≈ **300 generated tokens per action**, about **1/10 of Tycho-Opus-4.8's output per action**. Input-side frontier figures (85K-224K per action) are not comparable, because our prefix cache makes input nearly free.

### Inferences
- **Notes are the weak memory.** PRO-LONG's No-Log baseline, ARC Prize's Standard harness, and the team's own failed ledger/notes experiments all rely on model-curated notes and all underperform raw continuous context or a raw queryable log.
- **World-model accuracy is not the lever; usage is.** Tycho's trigger policy got the most accurate models and the lowest score of the three world-model policies. Forced repair burns calls, and Opus 4.8's planner advice was followed only about half the time. This matches the team's finding that a small model rarely uses simulator scaffolds.
- The large frontier world-model gains (Twin +32) cost roughly 5x more tokens per action than the same agent without a twin (224K vs 48K). That is not affordable at ~300 generated tokens per action.
- Best@k far exceeds pass@1 (PRO-LONG +18.9 at k=5). Much of the remaining frontier error is variance from early commitments, matching rellik13's report that the same notebook draws 5.02 / 5.50 / 6.42 (Q4).

### Gaps
- No per-level token breakdowns anywhere. No ablation that separates retained reasoning from compaction.
- Tycho's per-game token columns are ambiguous (per game or 25-game totals). I treated them as totals because cost × 25 matches the stated totals.
- NVIDIA AVO and VISTA publish no component ablations. Schema's page did not render (image-only).

---

## Q3. Which published high-scoring ARC-AGI-3 agents exist, open-source or documented, and what techniques do they use?

### Takeaway
Six or more harnesses reach ~93-100 on the public 25, all with frontier models. They fall into two families:
1. **Executable world model plus verify-before-act**: Tycho, Twin, Retrodict, baseline1/EWM, Schema, OPINE-World.
2. **Continuous context plus lossless memory, no program synthesis**: AVO, VISTA, PRO-LONG. The Provider Adapter belongs here too.

Most use text 64x64 grids (some PNG), act in batches, and log every frame. The top three community entries all "build and verify an executable Python world model".

### Cited Findings
**Community leaderboard (public set, self-reported)**

| Entry | Score | Cost | Date | Description |
|---|---:|---:|---|---|
| Tycho | 100.0 | $2,986 | 07-29 | growing per-game conversation plus a delegated, falsification-tested executable world model |
| Retrodict | 99.9 | $654 | 07-19 | hypotheses must retrodict recorded history before live actions |
| baseline1 | 99.0 | $400 | 07-15 | builds, verifies and plans through an executable Python world model |
| NOOA | 85.1 | $332 | 07-09 | CodeAct, reusable NumPy world-model helpers, memory/Markdown knowledge files |
| OPINE-World | 78.4 | $1,040 | — | two-agent CEGIS loop over an executable engine |
| Vision-CL v1 | 63.1 | — | — | — |
| Read-Grep-Bash | 50.2 | — | 03-13 | "search and Python scripting over game logs" |
| TELL | 43.9 | — | — | single conversation plus MEMORY.md |
| DreamTeam | 38.1 | **$18,000** | — | six fixed roles |
| Continual Harness | 20.5 | — | — | — |
| Polyphony | 19.8 | $115 | — | — |
| a-evolve | 12.3 | $5,300 | — | — |
| OpenClaw | 5.2 | — | — | — |

— [ARC Prize community leaderboard](https://arcprize.org/leaderboard/community)

**Tycho** — [arXiv 2607.28287](https://arxiv.org/html/2607.28287); [GitHub NIMI-research/Tycho](https://github.com/NIMI-research/Tycho)
- `world_model.py` contract: `init_state`, `transition`, `render` (may abstain on undetermined cells) and `outcome`.
- Verification replays the latest attempt of each level from its first frame and reports transition match, coverage, terminal recall and false-positive rate.
- History is typed by frame role (decision, transient, terminal, reset, next level).
- A RESET costs one action.

**Twin** — [arXiv 2608.14490](https://arxiv.org/html/2608.14490); [GitHub](https://github.com/Alexyskoutnev/TWIN-ARC-AGI-3)
- Separates dynamics (T̂) from goal (R̂).
- Goal candidates come from visual-change heuristics (colors appearing, local changes) and are tested by planned routes.
- Replay-validation gate, BFS in the twin, and `ExecuteChecked` halting at the first mismatch.

**Retrodict** — [README](https://github.com/ryanbbrown/Retrodict)
- Every frame is logged.
- Hypotheses are tested by Python replay over past frames ("being wrong costs nothing").
- **Each queued action carries its expected board.** The runner halts on mismatch and returns only the diff.
- `playbook.md` marks each belief "checked" or "assumed" and survives context resets.
- Observations are structured: parsed boards, per-step diffs, connected-component objects (`arclog`).
- Escalation: after 300 actions stuck on a level, the agent must write a `step(state, action)` simulator that retrodicts every frame before searching.
- A vision model "primes" hypotheses from the opening board.

**VISTA** (2026-08-05) — [VISTA](https://vista-research.github.io/)
- Opus 5: 100.00; GPT-5.6 Sol: 98.27. 7,542 actions against 17,135 human (56% fewer).
- **No program synthesis.**
- 512x512 PNG observations (8x upscale), plus `GUIDE.md` (durable) and `WORKING.md` (per level).
- Lossless frame memory with `inspect`/`read_pixels` tools.
- Minimal prompt: "Build and use a compact, revisable model" and "state what you expect to see" before acting.
- Representation ablation: text grid, PNG and 3D render all cleared level 1. No numbers given.

**NVIDIA AVO** — [NVIDIA blog](https://developer.nvidia.com/blog/nvidia-avo-reaches-100-on-arc-agi-3-demonstrating-a-frontier-level-general-purpose-architecture-for-long-horizon-autonomous-agents/)
- Loop: inspect context → plan → implement → evaluate → diagnose/repair.
- Persistent memory of prior implementations, evaluations and reasoning.
- A **supervisor** watches the trajectory for stagnation and redirects.
- Text-only 64x64 grid, "no images or image tokens".
- No explicit programmatic world model.

**PRO-LONG** — [arXiv 2607.20064](https://arxiv.org/html/2607.20064)
- Lossless log plus a coding agent (Claude Code or Codex).
- Python stdlib only; no vector DB or index.
- The Milestone-1 blog mentions a "Duke Harness" as a predecessor that Tufa's Duck resembles. — [ARC Prize Milestone 1 blog](https://arcprize.org/blog/arc-prize-2026-milestone-1)
- Read-Grep-Bash (2026-03-13, 50.2) matches PRO-LONG's design and is likely its earlier form. **Unverified inference.**

**Harnesses described inside the PRO-LONG paper** — [PRO-LONG](https://arxiv.org/html/2607.20064)
- **WorldModeler** (Rodionov): Codex, ~600-line prompt, vision, two subagents; 45.1 pass@1 with GPT-5.5.
- **Arcgentica** (Symbolica AI): Opus 4.6, orchestrator plus Explorer/Theorist/Tester/Solver subagents, shared memory DB.
- **Schema** (Impossible Research): Claude Code with 12 custom MCP tools, a `step(grid, action)` model, a backtest tool and **BFS planning**.

**Preview-era, model-free**
- Rudakov, Shock and Cowley (arXiv 2512.24156, 2025-12-30): no LLM. Frame segmentation, visual-salience action prioritization, a directed state graph, and shortest path to untested state-action pairs. Median 30/52 levels over six preview games; 3rd on the preview private leaderboard. — [arXiv 2512.24156](https://arxiv.org/abs/2512.24156)

### Inferences
- The two families converge on one principle: **never lose evidence, and test hypotheses against recorded evidence before spending live actions.** Family 1 encodes the test as code (retrodiction). Family 2 keeps the evidence in context (continuous reasoning, lossless frames) and lets the model check it in language.
- VISTA and AVO reach 100 without program synthesis on frontier models. Executable world models are therefore **sufficient but not necessary** at the frontier.
- **Expectation checking** recurs as a cheap, model-agnostic piece: VISTA's "state what you expect to see", Retrodict's per-action expected boards, Twin's `ExecuteChecked`.
- Cost spread: DreamTeam paid $18,000 for 38.1 while NOOA paid $332 for 85.1. More agents or roles does not buy score.

### Gaps
- Schema's site did not render, so its tool list and cost per action come only from PRO-LONG's description.
- NOOA (NVIDIA, 85.1 at $332, the cheapest per point among the high scorers) has no write-up that I could locate in this pass.
- No harness reports results on the private/semi-private set, except ARC Prize's own Standard and Provider Adapter runs.

---

## Q4. What is known about small and open models on ARC-AGI-3, and what helped them?

### Takeaway
No ARC-AGI-3 result for an open-weight model has been verified by ARC Prize. Kimi K3, DeepSeek V4 and Qwen3.8-27B have verified ARC-AGI-1/2 scores only. All open-model ARC-AGI-3 evidence comes from the Kaggle competition, where it went:
- **Milestone 1 (June)**: Qwen3.6-27B Duck, ~1.6 mean on the public games.
- **Milestone 2 (September)**: Qwen3.8-Flash-Next forks at 22-28 on the hidden LB.
- **Training teams (October)**: ~50-56, method unpublished.

What measurably helped open models:
1. a better base model;
2. more **retained raw history**, made affordable by memory and prefix-cache engineering;
3. keeping reasoning in history;
4. animation frames, perception fixes, UNDO and honest game-over text;
5. code-writing as the action interface;
6. cross-game compute scheduling.

What did *not* help:
- added advice text;
- summaries or compaction;
- structured world-model sections;
- fresh-context restarts;
- higher temperature;
- expert pruning;
- naive SFT.

### Cited Findings
**Verified ARC Prize status for open models**
- Kimi K3: "ARC-AGI-3 testing is still in progress". — [ARC Prize results: Kimi K3](https://arcprize.org/results/moonshot-kimi-k3)
- Qwen3.8-27B: verified on v1 (87.5%) and v2 (42.4%) only. — [ARC Prize on X](https://x.com/arcprize/status/2105751611570069908)

**Milestone 1 (2026-06-30)**
- 1st, Tufa Labs "The Duck": Qwen 3.6 27B FP8, local.
  - The agent writes Python in a live REPL.
  - Observation is multimodal (rendered images, ASCII grid, segmentation tools).
  - "Infinite play via eviction" of the oldest messages.
  - Key finding: "Hand-crafted tools actually hurt the model; letting it improvise worked better". Gains came from "multimodality and better base models, not hand-built tools".
  - Source: [ARC Prize Milestone 1 blog](https://arcprize.org/blog/arc-prize-2026-milestone-1)
- 2nd and 3rd, Reki and "forge": Gemma-4-31B as a vision policy emitting one JSON action per step.
  - Reflection memory refreshed every ~10 steps.
  - A "dead-signature" mechanism stops clicks on object types that proved ineffective.
  - A NumPy click heuristic.
  - Source: [ARC Prize Milestone 1 blog](https://arcprize.org/blog/arc-prize-2026-milestone-1)
- Tufa's own write-up: the public-game "mean score across all public games is 1.6002 +/- 0.4475" (25 games × 20 tries). Duck is "an order of magnitude cheaper on each game" than GPT-5.4, with similar solving patterns. — [Tufa Labs: Duck Harness](https://tufalabs.ai/research/duck-harness/)

**Milestone 2 (deadline 2026-09-30)**
- Winners: Daniel Franzen 27.9% ($25K), Lord Han Solo 23.8%, Lohit Siriki 22.5%. Figures from a search snippet of ARC Prize's competition page. — [ARC Prize 2026 ARC-AGI-3 competition](https://arcprize.org/competitions/2026/arc-agi-3)
- All public 20+ notebooks are stock Duck/TAAF plus Qwen3.8-Flash-Next, with **no training**. Their gains came from:
  - FP8 KV and 4-bit weights;
  - 128K context;
  - few live streams;
  - cross-game scheduling.
  - Source: local `notebooks/milestone2/` copies and the team's memory note; [Franzen repo](https://github.com/da-fr/arc-agi-3-solution)

**Franzen write-up (public LB 27.89)** — [da-fr/arc-agi-3-solution WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md); local copy `D:\ARC AGI 3\notebooks\milestone2\dfranzen\WRITEUP.md`
- "Each switch" of model (Qwen3.6-27B → Qwen3.8-27B → Qwen3.8-Flash-Next) "brought a substantial improvement".
- Retaining the model's thinking in history is deliberate: "removing it leads to a large regression in score".
- Context: 128 Ki harness window with hysteresis trimming back to ~57 Ki, 10 admitted streams, and a Mamba-checkpoint prefix-cache patch. Prefix reuse was 93.43%, decode P90 836.6 tok/s, harness-side 609 tok/s.
- Perception and action changes:
  - "Of all perception changes, exposing animations… showed the strongest benefit". Frames are exposed as REPL variables, with a hint only when "transient pixels" are present.
  - 10x image upscale (up from 4x) was "the biggest score improvement in terms of images".
  - Plus difference images, game-over fatal frames, a structured `frame_diff()`, UNDO, and no-op/stale/terminal guards.
  - Model-defined Python functions are retained for the whole game.
- No clear gain from:
  - structured world-model updates ("the largest improvement… came from disabling" them);
  - summaries, whether inserted or replacing context;
  - composite animation images or an auto-inserted timeline;
  - stronger step-verification hints;
  - repeated-state, no-op-memory and death-ledger guards;
  - more elaborate priority rules.
- Priority scheduler: P = (A + B) · C. C is a Gaussian fade in actions and tokens spent on the level, calibrated on 725 observed level attempts.
- No training: ~150 rented GPU-hours of inference only.

**rellik13 / Lohit Siriki write-up (public LB 22.53)** — [LohitSiriki/arc-agi-3-milestone2-solution](https://github.com/LohitSiriki/arc-agi-3-milestone2-solution); local copy `D:\ARC AGI 3\notebooks\milestone2\sirikilohit\WRITEUP.md`
- Score history: 0.99 (Duck) → 3.81 (Qwen3.8-Flash-Next) → 6.42 (SGLang, more games) → 7.14 (49K context) → 9.96 (solved-level memory, +2.8) → 13.40 (Wang's sandbox, segmentation, code-testing prompts) → 14.49 (UNDO renamed, "Level restarted", deleted the "ignore the bar" line, animation frames) → **22.53**.
- The last step came only from an FP8 KV cache and longer history: trims of 36,864 → 26,624 became 57,344 → 45,056. Context went from 49,152 to 69,632, with 16 games at once.
- Advice text hurt twice: 6.42 → 4.16, and 13.40 → 9.98. His diagnosis: "every repeated line of instructions pushed out some of the agent's own recent turns… The agent already knew how to play; it lacked memory of what it had tried."
- Also did not help:
  - fresh-context restart ("chance of clearing a level didn't fall with time spent on it");
  - temperature 1.0;
  - an assumption ledger ("never used");
  - 25% expert pruning;
  - higher-resolution images;
  - Swift 1.5 fine-tune;
  - LoRA on Qwen3.8-27B.
- Noise: the same notebook scored 5.02, 5.50 and 6.42. A practice-37 notebook got 9.98 on the LB.

**Leaderboard top**
- A search snippet of the Kaggle leaderboard shows Tufa Labs 55.89, Yi-Chia Chen 48.59, "the last dance" 39.30, face-of-agi 37.94. **Unverified, date unknown.** — [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- The team's own pull on 2026-10-02: Tufa 52.51, Yi-Chia Chen 48.07. — local `C:\Users\OKELLO\.claude\projects\D--ARC-AGI-3\memory\why-top-teams-score-19.md`
- Tufa's method is unpublished. Circumstantial evidence points to RL post-training:
  - a 2026-09-09 fork of verl/slime/miles;
  - its stated plan for "additional post-training";
  - its OPSD paper, arXiv 2605.30070.
  - **Unverified.** — local `...\memory\tufa-1881-points-to-post-training.md`

**Other small-model data**
- "Explore Before You Solve" (Liew Keong Han, arXiv 2605.25931, 2026-05-25):
  - Three-phase EXPLORE / VERIFY / PLAN agent ("AERA").
  - Qwen2.5-0.5B on the public 25: 0.2116 with 4 games solved (scale ambiguous: 0-1 RHAE). Code-track private 55-game: 0.30.
  - Claims every public game is "reachable through non-intelligent strategies: 10 in a single blind step, 5 after one probing action, 1 via repeated ACTION1 presses".
  - Source: [arXiv 2605.25931](https://arxiv.org/abs/2605.25931)

### Inferences
- **The open-model winners' gains map onto the frontier's main lever.** rellik13's last +55% LB came only from keeping more raw history, and Franzen's from retained reasoning plus 128K context. This is the open-model version of "retain reasoning, don't lose context", achieved by systems engineering instead of a trained compaction API.
- The open-model failure list (summaries, notes/ledgers, structured world-model text, advice) is the same set the frontier evidence ranks as weak: self-curated notes in the Standard harness and PRO-LONG's No-Log baseline, and forced world-model repair in Tycho's trigger policy.
- Duck at 1.6 and Milestone-2 forks at 22-28 used the same harness lineage. That ~15x came mostly from a better model and serving/context engineering, which supports "model and memory first, harness tricks second" for small models.

### Gaps
- No published controlled ablation on an open model separates context length from reasoning retention from animation exposure. All are single or few runs at high noise (rellik13: "none of these were researched properly").
- No open-model result on the public 25 under any frontier-style harness (PRO-LONG, Tycho, Twin). Every paper skipped open models.
- Tufa's and Yi-Chia Chen's methods are unknown until final open-sourcing (after 2026-11-02 per team notes).

---

## Q5. Which elements could plausibly transfer to a ~30-80B open model with a fixed small token budget (~200K generated tokens per game)?

### Takeaway
The transferable core is: **never lose evidence, keep reasoning continuous, make the full history queryable from code, and check expectations mechanically at no LLM cost.** The things to avoid are the expensive parts: model-written simulators gated before every action, multi-agent roles, and summary-based compaction. All of these either cost 5-10x our per-action budget or have already failed on open models.

### Cited Findings
- **Full lossless, code-queryable log** (high transfer potential):
  - PRO-LONG gains +18 pp, independent of workspace notes, while *saving* 4-6x tokens. Python is the biggest tool step (+11 pp). — [PRO-LONG](https://arxiv.org/html/2607.20064)
  - Duck/Franzen already exposes `history[-k].frame` and `.action` in the REPL. — [Franzen WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)
- **Retained reasoning plus longer raw history** (proven on open models):
  - Franzen: removing reasoning is "a large regression". — [Franzen WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)
  - rellik13: longer history alone took him from 14.49 to 22.53. — local `notebooks\milestone2\sirikilohit\WRITEUP.md`
  - Frontier analog: Provider Adapter +25 to +44 pts. — [ARC Prize Astra](https://arcprize.org/blog/astra); [Gemini 3.8 Flash](https://arcprize.org/results/google-gemini-3-8-flash)
- **Expectation-checked execution** (cheap, untested on open models):
  - Retrodict attaches an expected board to each queued action; the runner halts on mismatch and returns the diff. — [Retrodict](https://github.com/ryanbbrown/Retrodict)
  - Twin uses `ExecuteChecked`. — [Twin](https://arxiv.org/html/2608.14490)
  - VISTA prompts "state what you expect to see". — [VISTA](https://vista-research.github.io/)
  - Franzen's no-op guards are the degenerate "expect change" version and were kept in his submission. — [Franzen WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)
- **Batch sizing rule**: 1-2 actions per test, long sequences once proven, at most 20 per turn. — [PRO-LONG](https://arxiv.org/html/2607.20064)
- **Goal inference as a separate, explicit step**:
  - Twin's goal hypotheses come from visual-change heuristics and are tested by routes. Goals, not dynamics, were the frontier's residual failure. — [Twin](https://arxiv.org/html/2608.14490)
- **Stagnation supervisor**: AVO's supervisor redirects stalled trajectories. No ablation is published. — [NVIDIA AVO](https://developer.nvidia.com/blog/nvidia-avo-reaches-100-on-arc-agi-3-demonstrating-a-frontier-level-general-purpose-architecture-for-long-horizon-autonomous-agents/)
  - Open-model counter-evidence: fresh-context restarts did not help rellik13, whose clear chance "didn't fall with time spent". — local `sirikilohit\WRITEUP.md`
- **Executable world model with a replay gate** (low transfer at our budget):
  - +32 for GPT-5.6 Sol in Twin, but at ~224K tokens per action. — [Twin](https://arxiv.org/html/2608.14490)
  - Tycho's ladder adds only +9.4 on Opus 4.8, and forced repair is worse than discretionary. — [Tycho](https://arxiv.org/html/2607.28287)
  - Open-model winners removed structured world models. — [Franzen WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)
- **Compaction or summarization** (low transfer):
  - The frontier gain rides on provider-native opaque reasoning plus compaction. — [ARC Prize Astra](https://arcprize.org/blog/astra)
  - Open-model summary attempts showed no clear gain (Franzen) or failed (rellik13). — [Franzen WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md); local `sirikilohit\WRITEUP.md`

### Inferences
Ranked by expected value for the team. These are judgments, not measured results.

1. **Make eviction lossless, not just cheaper.** Evicted turns should stay queryable as Python data in the REPL:
   - every action, frame, animation frame, outcome and level/attempt index for the whole game;
   - ideally also the model's own past plans and hypotheses as text.
   - One short line in the system prompt would mark it as available. This is PRO-LONG's lever, in the one form that adds no tokens per turn. Its success on a small model is untested: PRO-LONG's gain depends on the model *choosing* to grep its log, and frontier models did that 20% of the time.
   - Cheap check before building: measure how often Qwen already reads `history[...]` older than the visible window.
2. **Spend memory on raw history, not text.** Every open-model datapoint and the frontier adapter results agree.
   - The remaining knob is per-game retained context versus number of streams: rellik13's 45-57K, Franzen's 57K-128K.
   - Tune it against the scheduler, because the run is token-bound.
3. **Expectation-checked batches as a runner feature.**
   - Let `act()` take an optional expected effect (cells or object moves). Halt and return the diff on mismatch, generalizing Franzen's no-op guard.
   - The cost is the model writing expectations, which may raise tokens per action. Make it optional, and measure dead-action rate and tokens per action.
4. **Do not build model-written simulators or multi-agent roles.**
   - At ~300 generated tokens per action at human pace, a Twin/Tycho-style gate is 100-700x over budget on input and ~10x on output.
   - Tycho shows even frontier models gain most when modeling is *optional* and delegated.
5. **Goal inference.** The frontier's last failures are goal failures. Small models likely fail goals earlier still.
   - A harness-owned (zero-LLM) list of "salient changes so far", meaning which colors or objects appeared, disappeared or merged across the whole game log, is the cheap analog of Twin's goal-candidate heuristic.
   - Untested, and in the "richer observation" family that has failed before, so it would need a strict A/B.
6. **Variance is the dominant noise.** PRO-LONG's best@5 exceeds pass@1 by 18.9 pp on frontier models. Judge any arm on multiple runs or on token-matched comparisons, as rellik13 did.

### Gaps
- No experiment anywhere tests PRO-LONG-style log access, expectation-checked actions or goal-candidate lists on a ≤80B open model.
- No public data on how often small models use a queryable log when one is offered.
- The Provider Adapter's compaction format is undisclosed, so it cannot be imitated faithfully. Whether an open model *without* compaction training benefits from any compaction format is unknown, and the current evidence leans negative.
