# Prompt and context engineering with measured gains for LLM agents in unknown-rules interactive games

Scope note: compiled 2026-10-13. Every number below is as reported by its source. "[2024]" marks pre-2025 sources. "Self-reported" means a vendor or author measured their own system with no independent check. Several primary pages could not be fetched (OpenAI's ARC-AGI-3 post returned 403); where a number comes from a secondary summary, that is stated.

## Q1. Which prompting and context strategies have measured gains on ARC-AGI-3, ARC-AGI-1/2 with reasoning models, and interactive game benchmarks?

### Takeaway
The large measured gains on ARC-AGI-3 all come from carrying state across turns or from execution-checked world models, not from wording. Examples: OpenAI's retained reasoning plus compaction (13.3% to 38.3%), and Schema's executable model with plan-abort on misprediction (an ablation from 72.9 down to 52.4). Across the benchmarks that tested prompt wording (AutumnBench, LMGame-Bench), the variants typically moved scores less than run-to-run noise. Several ARC-AGI-3 competitors found that removing extra machinery helped.

### Cited Findings

**ARC-AGI-3 (2025-2026)**
- **OpenAI, GPT-5.6 Sol, 2026-07-29, self-reported:** score rose from 13.3% under the official harness to 38.3% on the public 25 games after enabling two API settings, retained reasoning and compaction instead of truncation. OpenAI says the change also cut output tokens about 6x. [OpenAI post](https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/) (direct fetch returned 403; figures from search summaries of the post).
  - Secondary coverage says the official harness discarded the model's private reasoning after every action and truncated history past 175,000 characters. The same coverage says the 38.3% is a custom public-set run; ARC Prize's verified page lists Sol at 13.33% public and 7.78% semi-private. [runtimewire](https://runtimewire.com/article/openai-gpt-5-6-sol-arc-agi-3-memory-settings); [agentpedia](https://agentpedia.codes/blog/gpt-5-6-sol-arc-agi-3-agent-harness-guide).
  - I found no ablation separating the two settings.
- **Schema ablation, Claude Opus 4.8, 10 hardest ARC-AGI-3 games (75 levels, 2,000-action budget):** full Schema scored 72.9 RHAE. Removing one component at a time gave:
  - prose world model (no executable program): 58.8
  - without certification (replaying all recorded transitions against the model): 62.3
  - without planning: 59.2
  - without verification (abort the plan at the first predicted-vs-observed mismatch): 52.4
  - The paper gives no run counts. [Schema paper](https://arxiv.org/html/2609.39140)
- **Schema trace evidence:**
  - Without verification, the agent kept going for 42 actions after the first mismatch on LS20 L2. Post-mismatch continuations were 58% of actions across the ten games.
  - Program vs prose on CN04 L5: 279 vs 1,219 actions.
  - Without certification, history agreement on AR25 fell from 97.7% to 65.2%.
  - [Schema paper](https://arxiv.org/html/2609.39140)
- **Schema headline (self-reported, public set):** Claude Code baseline harness 42.83% vs Schema 98.98% (Opus 4.8 + Fable 5 pairing); Schema with Sol 95.35%. Schema also runs "discovery actions" chosen so that rival rules predict different outcomes. That component is not separately ablated. [Schema site](https://schema-harness.github.io/)
- **Continual Harness:** an agent that refines its own prompt, skills and memory online scored 20.54% on the ARC-AGI-3 public set for $774. I found no component ablation. [Karten Substack](https://sethkarten.substack.com/p/continual-harness-an-efficient-self)
- **Prime Agent (Prime Intellect, 2026-08, vendor-reported):** IPython REPL plus Continual Harness, ARC-AGI-3 RHAE Best@1 rose from 30% to 95.5% with Opus 5. No component ablation was found. [AIWeekly](https://aiweekly.co/alerts/prime-intellects-prime-agent-lifts-arc-agi-3-from-30-to-955)
- **ARC Prize Milestone 1 write-ups:**
  - Tufa Labs' Duck (Qwen 3.6 27B FP8) reported that "hand-crafted tools actually hurt the model" and that letting the model improvise worked better. It credits gains to multimodality and better base models. No numbers are published; this is ARC Prize's paraphrase. [ARC Prize blog](https://arcprize.org/blog/arc-prize-2026-milestone-1)
  - Third place, "forge" (Gemma-4-31B): the top-scoring run used a profile that turned off all extra machinery (generator/arbiter, confidence prompt). The team also found local public-game checks "weren't a reliable leaderboard proxy." [ARC Prize blog](https://arcprize.org/blog/arc-prize-2026-milestone-1)
  - Second place, Reki (Gemma-4-31B): asks for a JSON with "what changed", a short plan and 1-4 actions, keeps reflection memory refreshed about every 10 steps, and stops clicking an object type after it never changes anything ("dead signature"). Its env-var toggles were built for ablation, but no measured results are published. [ARC Prize blog](https://arcprize.org/blog/arc-prize-2026-milestone-1)
- **ARC-AGI-3 preview, 2025:** won by StochasticGoose (Tufa Labs), a CNN/RL non-LLM agent, at 12.58% and 18 levels. It reportedly fell to about 0.25% on the full benchmark at launch. [ARC Prize preview page](https://arcprize.org/competitions/arc-agi-3-preview-agents)

**ARC-AGI-2 with reasoning models (2025)**
- **Poetiq refinement loop, Gemini 3 Pro:** generate, critique, refine, then verify against the training pairs by code execution. Verified by ARC Prize: 31% at $0.81/task to 54% at $31/task. Comparable gains were reported on Claude Opus 4.5. [ARC Prize 2025 technical report](https://arxiv.org/pdf/2601.10904); [bdtechtalks](https://bdtechtalks.com/2025/12/09/poetiq-arc-agi-2-solution/)
- The feedback in this loop is execution against ground truth, not unaided self-reflection.

**Interactive game benchmarks**
- **LMGame-Bench (ICLR 2026), harness vs none:**
  - Without the harness, 40% of game runs failed to beat random play; with it, 86.7% did.
  - Claude-3.5-Sonnet on 2048 went from 57.8±16.4 to 108.2±5.8.
  - [LMGame-Bench](https://arxiv.org/html/2505.15146v2)
- **LMGame-Bench module ablation, 3 runs each, ZS / +Memory:** the memory module helped non-reasoning models a lot but thinking models little or not at all.

  | Model | 2048 ZS | 2048 +Memory |
  |---|---|---|
  | Llama-4-Maverick | 44.6 | 98.1 |
  | GPT-4o | 70.4 | 107.0 |
  | Gemini-2.5-Pro (thinking) | 120.5 | 118.0 |
  | Claude-3.7 (thinking) | 114.2 | 107.1 |
  | o4-mini | 97.6 | 115.1 (exception) |

  [LMGame-Bench](https://arxiv.org/html/2505.15146v2)
- **LMGame-Bench prompt sensitivity:** variability can exceed ±1 sd even among empirically optimized prompts. DSPy prompt optimization cut variance across initializations on 2048 by 33.8-63.5%. [LMGame-Bench](https://arxiv.org/html/2505.15146v2)
- **AutumnBench / WorldTest (43 grid-world environments, 129 tasks, 517 humans):**
  - Humans spent about 12.5% of actions each on resets and no-ops. All reasoning models spent under 7% combined (Claude 4 Sonnet 2.1%, o3 11.5%).
  - Models "often fail to update" when evidence contradicts their earlier rules.
  - More compute helped monotonically on SetA (25 environments) and not at all on SetB (18 environments).
  - One trajectory per problem per model.
  - [AutumnBench](https://arxiv.org/html/2510.19788v3)
- **AutumnBench prompt robustness (Appendix E.3.2, 8 environments, 4 prompt variants including a tutorial):**
  - The best prompt differed by model, and the authors conclude differences are "typically Δ<0.1".
  - Claude-4-Sonnet scored 0.261 with the original prompt, 0.063 with a "refined" one and 0.142 with the tutorial.
  - o3 gained from the tutorial (0.177 to 0.221). Gemini-2.5-Pro varied by about 0.025.
  - [AutumnBench](https://arxiv.org/html/2510.19788v3)
- **BALROG [2024], non-thinking models, history of 16 observations:**
  - Adding images lowered average progress for most models: GPT-4o 32.34 to 22.56, Llama-3.2-90B 23.66 to 13.43. Claude-3.5-Sonnet was stable (29.98 vs 29.08).
  - The paper documents a "knowing-doing gap": models state a rule correctly when asked but violate it in play.
  - It does not ablate CoT or few-shot.
  - [BALROG](https://arxiv.org/html/2411.13543v1)
- **GameVerse (2026-03), "reflect-and-retry", 7 VLMs, 15 games, 3-20 trials per game:** a reflection from the failed attempt plus tutorials carried into the retry, measured on Qwen3-VL-32B (semantic mode, 3-game average):

  | Condition | Score |
  |---|---|
  | No reflection | 61.0 |
  | Reflection from failures only (Self-F) | 72.0 |
  | Failures + tutorials (Self) | 76.7 |

  - Gemini-2.5-Pro gained 6.47% in GUI mode.
  - Reflections written by another model did not help (GPT-4o-mini: 59.1 vs 65.5 with its own).
  - [GameVerse](https://arxiv.org/html/2603.06656)
- **Gemini Plays Pokémon (Gemini 2.5 report, anecdotal):** once context grew well past 100K tokens, the agent tended to repeat actions from its history rather than form new plans. [Gemini 2.5 report](https://arxiv.org/pdf/2507.06261)
- **TextQuests (25 Infocom games, full history kept, 500 steps):** leading models made minimal progress without hints and finished no game. [TextQuests](https://arxiv.org/abs/2507.23701v3)

### Inferences

**Likely to transfer (measured, in our action space, not yet tried by us)**
- **Retained reasoning across turns.** Evidence: OpenAI ARC-AGI-3 3x, MiniMax (Q3), and Qwen3.6 trained to use it (Q4).
- **Automatic plan abort on misprediction.** Evidence: Schema's verification ablation, 72.9 vs 52.4, with 58% of actions wasted after a mismatch. It must be the harness default, not opt-in: our opt-in checked plans fired in 1 of 50 game-runs.

**Plausible but unproven on an open model**
- **Executable world model plus backtest instead of prose notes.** Evidence: Schema 72.9 vs 58.8, but on Opus 4.8 only.
- **Discriminating-probe prompt.** No isolated ablation exists.
- **Failure reflection carried into the retry after GAME_OVER.** Evidence: GameVerse +11 to +16 on Qwen3-VL-32B, consistent with Franzen's game-over-diagnosis gain.

**Reported not to help**
- Wording and tone variants (AutumnBench Δ<0.1; LMGame-Bench prompt variance at or above 1 sd).
- Extra scaffolding machinery (forge's best run had it all off; Duck's hand-crafted tools hurt).
- Memory and reflection modules for thinking models (LMGame-Bench: Gemini-2.5-Pro and Claude-3.7 thinking flat or down).

**General reading.** The pattern matches our own null results: prompt text changes are inside the noise for capable thinking models. The measured wins change what information survives between turns, or add execution-checked feedback.

### Gaps
- No per-setting ablation of OpenAI's result (retained reasoning vs compaction) was found; the primary post was not fetchable (403).
- Tufa Labs' own Duck ablation numbers ("hand-crafted tools hurt") were not found online; only ARC Prize's paraphrase.
- I found no public Milestone 2 winner write-up with prompt ablations. ARC Prize had not published a Milestone 2 post that search could find.
- Schema's "discovery action" component has no isolated ablation, and the paper has no open-weight results (Qwen3.6-27B appears only in a reference table).
- TextAtari ([abstract](https://arxiv.org/abs/2506.04098)) compares zero-shot, few-shot CoT and reflection on Qwen2.5-7B, Gemma-7B and Llama3.1-8B, but the PDF was too large to fetch and the abstract gives no effect sizes.

## Q2. Hypothesis-driven exploration, rule ledgers, reflection, self-verification and "what changed" prompts: which have measured gains for thinking models, and which hurt?

### Takeaway
Feedback grounded in execution helps reasoning models measurably: verify against recorded transitions, abort on mismatch, retry after a failure with a reflection on it. Unaided self-reflection and "verify your answer" prompts mostly produce confirmatory tokens. Exploration and curiosity prompts give small gains of about 2-4 points, and only when the model is strong enough. For small untrained open models, injecting an exploration summary hurt.

### Cited Findings
- **Verification against observations (Schema, Opus 4.8, ARC-AGI-3):**
  - Removing plan-abort on mismatch cost 20.5 RHAE points (72.9 to 52.4).
  - Removing certification against all recorded transitions cost 10.6 (to 62.3).
  - Prose rules instead of an executable model cost 14.1 (to 58.8).
  - [Schema paper](https://arxiv.org/html/2609.39140)
- **Prompting interventions in "Agents Explore but Agents Ignore" (2026-04, gpt-oss-120b high reasoning, Terminal-Bench, 80 tasks, n=10 attempts each):**

  | Prompt (cumulative) | pass@1 |
  |---|---|
  | Base | 40.00 |
  | + exploration instruction | 41.38 |
  | + curiosity | 42.37 |
  | + step-wise reflection | 42.88 |
  | + investigate all files | 44.50 |

  - The exploration instruction averaged +2.57 pass@1 across benchmarks.
  - An oracle "reflect at the moment of discovery" raised interaction with the discovered information from 37.12 to 53.33 (pass@1 55.88 to 60.00).
  - Agents discovered the relevant information in 78.6-81.2% of runs but acted on it in only 37.1-50.3%.
  - [Agents Explore but Ignore](https://arxiv.org/html/2604.17609v1)
- **Same paper, other levers (gpt-oss-120b, Terminal-Bench with solution available):**
  - Reasoning effort mattered far more than prompts: pass@1 was 31.0 / 47.9 / 55.9 at low / medium / high.
  - Sampling temperature had a negligible effect, and retaining reasoning history had a minor one.
  - [Agents Explore but Ignore](https://arxiv.org/html/2604.17609v1)
- **Explore-then-Act (2026-05):** explore without a goal, summarize the findings, inject the summary into the task prompt.
  - Untrained small open models were hurt: Qwen3-4B success 23.4 to 21.2. In a 100-step exploration, the task delta was −0.7 to −2.2 for Qwen2.5-7B, Qwen3-4B and Llama3.1-8B, versus +2.0 for GPT-4.1 and +8.6 for Claude-Opus-4.5.
  - Only exploration-trained models gained (Qwen3-4B interleaved-GRPO 77.2 to 79.5).
  - Exploration-aware training cut repeated actions from 63.4% to 24.9%.
  - [Explore-then-Act](https://arxiv.org/html/2605.16143v1)
- **Reflection in reasoning models ("First Try Matters", 2025-10, 8 reasoning models, 5 math datasets):** reflections are "predominantly confirmatory and rarely alter the model's initial answer". Truncating them cut reasoning tokens 24.5% for at most a 2.9% accuracy drop. [First Try Matters](https://arxiv.org/abs/2510.08308)
- **Overthinking in agentic tasks (Cuadron et al., 2025, 4,018 SWE-bench Verified trajectories):**
  - Higher "overthinking" scores (relying on internal reasoning over environment feedback) correlate with lower resolve rates, and reasoning models overthink more.
  - Picking the less-overthinking solution of a pair improved performance by almost 30% and cut compute 43%.
  - The failure modes are "Analysis Paralysis, Rogue Actions, Premature Disengagement".
  - [Overthinking paper](https://huggingface.co/papers/2502.08235)
- **Reflection after failure, then retry (GameVerse, Qwen3-VL-32B):** 61.0 to 72.0 from failure reflections alone, 76.7 with tutorials added. Cross-model reflections did not help. [GameVerse](https://arxiv.org/html/2603.06656)
- **Belief updating (AutumnBench):** reasoning models kept relying on interaction-phase rules even after recognizing that test observations contradicted them. They used resets and no-ops as experiments far less than humans (under 7% vs about 25%). No prompt intervention was tested. [AutumnBench](https://arxiv.org/html/2510.19788v3)
- **Rule learning (IDEA/RULEARN [2024]):** an abduction-deduction-induction loop "significantly improves" LLM rule learning, but a large gap to humans remains in refining hypotheses and avoiding repeated actions. [IDEA](https://arxiv.org/pdf/2408.10455)
- **Vendor guidance for thinking models (opinion, not measured):** Anthropic recommends "Prefer general instructions over prescriptive steps... Claude's reasoning frequently exceeds what a human would prescribe". It also warns that carried-over verification instructions "can cause over-verification" on Claude Opus 5. Its suggested anti-overthinking text is "choose an approach and commit to it... Avoid revisiting decisions unless you encounter new information that directly contradicts your reasoning." [Anthropic prompting best practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices)
- **"What changed" prompts:** Reki's Milestone 1 entry requires a "what changed" field every turn, with no ablation published. [ARC Prize blog](https://arcprize.org/blog/arc-prize-2026-milestone-1). I found no measured study of this prompt.

### Inferences
- **Most transferable item: a harness-enforced abort on mismatch.** When a queued multi-action sequence produces a frame that differs from the expectation the model stated, stop the sequence and return control. This is execution feedback (Schema's −20.5 when removed), not self-reflection, and it targets the confusion regime where actions and tokens both balloon.
- **Exploration and curiosity prompts are worth roughly 1-4 points on strong models and can be negative on small ones.** Given our run-to-run noise (sd about 4 per pass), they cannot be resolved cheaply and are low priority.
- **Plain "reflect" or "verify" prompts are unlikely to help a thinking model.** The evidence says such reflection is confirmatory, and this matches Franzen's null on prescriptive verification hints. Reflection helps when tied to a concrete failure event plus the retry (GameVerse), which matches what Franzen found with game-over diagnosis.
- **AutumnBench is the best evidence for a testable prompt.** Models under-use RESET and no-op as experiments and stick to falsified rules. A prompt that names RESET-as-experiment, or "your rule X was contradicted at step N", is a candidate, but no paper has measured that intervention.

### Gaps
- No measured ablation of "enumerate goal hypotheses / design discriminating probes" prompts for thinking models in games was found. Schema's discovery actions are not separately ablated, and HExA (hypothesis-driven exploration in Interphyre) results were not retrieved.
- No measured study of "think about what changed" or diff-focused prompts was found.
- The overthinking paper's numbers come from the abstract and HF summary only; per-model tables were not retrieved.

## Q3. Context engineering for long-horizon agents: what to keep vs drop, instruction placement and recency. Any measured results on Qwen3-family or similar open models?

### Takeaway
Keeping the model's prior reasoning is the best-measured context lever: MiniMax M2 gained on five agent benchmarks, and OpenAI tripled its ARC-AGI-3 score. Dropping old tool observations (masking) is as good as LLM summarization at half the cost, including on Qwen3-Coder. Very long contexts (well past 100K tokens) make agents repeat history. Recap-style restatement only partly fixes multi-turn degradation.

### Cited Findings
- **Retained vs discarded prior-turn thinking (MiniMax M2, self-reported, Nov 2025), retained vs discarded:**

  | Benchmark | Retained | Discarded |
  |---|---|---|
  | SWE-Bench Verified | 69.4 | 67.2 |
  | Tau^2 | 87 | 64 |
  | BrowseComp | 44.0 | 31.4 |
  | GAIA | 75.7 | 67.9 |
  | xBench | 72.0 | 66.0 |

  MiniMax notes that the OpenAI Chat Completions convention does not pass reasoning back, so many integrations silently drop it. [MiniMax post](https://minimax.io/news/why-is-interleaved-thinking-important-for-m2); [MiniMax-M2 report](https://arxiv.org/pdf/2605.26494)
- **OpenAI ARC-AGI-3:** retaining reasoning plus compaction took 13.3% to 38.3% with about 6x fewer output tokens. The official harness discarded reasoning every action and truncated at 175K characters (secondary coverage). [OpenAI post](https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/); [agentpedia](https://agentpedia.codes/blog/gpt-5-6-sol-arc-agi-3-agent-harness-guide)
- **Contrary data point:** with gpt-oss-120b on Terminal-Bench, retaining reasoning history had only a "minor" effect on whether the agent acted on discovered information. [Agents Explore but Ignore](https://arxiv.org/html/2604.17609v1)
- **Observation masking vs LLM summarization ("The Complexity Trap", NeurIPS 2025, SWE-agent on SWE-bench Verified, 5 model configurations):**
  - Masking old observations matched or slightly beat summarization at about half the cost.
  - For Qwen3-Coder 480B, masking raised solve rate from 53.8% (raw agent) to 54.8%. The v3 text reports +2.6 points and 52% cheaper than the raw agent.
  - A hybrid cut cost another 7% vs masking and 11% vs summarization.
  - [Complexity Trap](https://arxiv.org/abs/2508.21433v2)
- **Anthropic context editing (internal agentic-search eval, self-reported):** clearing stale tool results gave +29% over baseline, and +39% when combined with a memory tool. In a 100-turn web search eval, token use fell 84%. [Anthropic context management](https://www.anthropic.com/news/context-management)
- **Long context and repetition:** Gemini 2.5 in Pokémon, "as the context grew significantly beyond 100k tokens, the agent showed a tendency toward favoring repeating actions from its vast history rather than synthesizing novel plans" (anecdotal). That harness summarized about every 100 actions. [Gemini 2.5 report](https://arxiv.org/pdf/2507.06261)
- **Multi-turn degradation (Laban et al., 2025):**
  - Underspecified multi-turn conversations lost about 39% on average across six tasks, mostly from unreliability (+112%) rather than aptitude (−16%).
  - RECAP and SNOWBALL (restating earlier shards) recovered roughly 15-20% but stayed below single-turn.
  - o3 and DeepSeek-R1 degraded like the non-reasoning models, and temperature 0 did not fix it.
  - [PromptHub summary](https://www.prompthub.us/blog/why-llms-fail-in-multi-turn-conversations-and-how-to-fix-it) (secondary; the paper's tables were not retrieved)
- **History screenshots:**
  - SimpAgent reports that history context is highly redundant. Compressing it cut FLOPs 27% with better navigation. [SimpAgent](https://arxiv.org/html/2507.03730v1)
  - A parallel-GUI benchmark found Claude's default of 10 retained screenshots near its best setting (search summary only). [Parallel GUI benchmark](https://arxiv.org/pdf/2607.22689)
  - BALROG [2024] found image input hurt most non-thinking models. [BALROG](https://arxiv.org/html/2411.13543v1)
- **Manus context-engineering lessons (experiential, no controlled numbers):**
  - Keep the prompt prefix stable and the context append-only, because KV-cache hit rate is "the single most important metric".
  - "Leave the wrong turns in the context."
  - Recite a todo list at the end to push goals into recent attention.
  - Don't get "few-shotted": repetitive action-observation history makes the agent fall into a rhythm, so add controlled variation.
  - Mask tools rather than removing them.
  - [Manus blog](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- **Persistent executable memory across compaction (Schema):** on MazeBench a rule learned around action 2,600 was reused after at least 20 compactions, about 25,000 actions later. The prose variant accumulated 6,133 lines of notes vs 2,012 lines of program. [Schema paper](https://arxiv.org/html/2609.39140)

### Inferences
- **Retained reasoning carries the strongest evidence of any context lever, but it costs context, so it is a trade-off on our stack.** It competes for KV pool and eviction budget, and our longhist lever showed extra resident context hurts prefix reuse. OpenAI's mechanism claim, about 6x fewer output tokens because the model stops re-deriving, is the reason it might pay for itself. Two things are needed to assess it:
  - Tokens per action with vs without retention, in a short offline pair.
  - Whether Qwen3.8-Flash-Next's template actually renders retained reasoning (see Q4).
- **Masking old images and observations, not whole turns, is plausible.** It would let more turns of reasoning and actions survive eviction. But changing earlier messages breaks prefix caching unless done only at eviction time; Manus's KV-cache warning applies.
- **Shorter effective context may beat 128K.** The Gemini 2.5 repetition anecdote and the "losers deliberate" pattern both point that way. This is a hypothesis, not measured on open models.
- **Recap prompts (restating the goal or current hypotheses at the end of the opener) are low expected value.** In Laban et al. they recovered only 15-20% of the loss, and we already pin rules and notes.

### Gaps
- I found no measured study of instruction placement (system prompt vs latest user turn) for reasoning models in agent loops. Manus's recitation and Laban's RECAP are the nearest, and neither isolates placement.
- I found no measured result for Qwen3-family thinking models on retained vs dropped reasoning in an interactive game. Qwen3.6's preserve_thinking is a training claim with no published delta.
- I found no clean ablation of the number of history images for VLM game agents.

## Q4. Qwen-specific guidance on prompting thinking models in multi-turn tool use

### Takeaway
Qwen's guidance changed between generations. Qwen3 (2025, incl. 2507 Thinking) says to strip thinking from history. Qwen3.6 says the model was additionally trained to use historical thinking traces, behind an opt-in `preserve_thinking` template flag that is off by default, and the SGLang cookbook recommends it for agents. Qwen3.6's recommended thinking-mode temperature is 1.0 for general tasks and 0.6 for precise coding.

### Cited Findings
- **Qwen3-235B-A22B-Thinking-2507 card:**
  - Multi-turn: "the historical model output should only include the final output part" (no thinking in history).
  - Sampling: Temperature=0.6, TopP=0.95, TopK=20, MinP=0.
  - presence_penalty of 0-2 reduces endless repetition but "may occasionally result in language mixing".
  - Output length 32,768 (81,920 for hardest problems).
  - [Qwen3-Thinking-2507 card](https://huggingface.co/Qwen/Qwen3-235B-A22B-Thinking-2507)
- **Qwen3.6-27B card:**
  - "Qwen3.6 has been additionally trained to preserve and leverage thinking traces from historical messages", enabled with `chat_template_kwargs: {"preserve_thinking": True}`.
  - Thinking-mode general tasks: temperature=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=0.0.
  - Precise coding (e.g., WebDev): temperature=0.6, otherwise the same.
  - Instruct mode: temperature 0.7, presence_penalty 1.5.
  - [Qwen3.6-27B card](https://huggingface.co/Qwen/Qwen3.6-27B)
- **SGLang Qwen3.6 cookbook:** "Enable this for agent scenarios where maintaining full reasoning context improves decision consistency", and "maintain at least 128K to preserve thinking capabilities." [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.6)
- **Default and failure mode:** preserve_thinking is off by default, so only the current turn's trace is kept. A third-party bug report says the template drops prior think blocks unless the flag is passed. [pi issue #3325](https://github.com/earendil-works/pi/issues/3325); [featherless listing](https://featherless.ai/models/apurvaga/Qwen3.6-35B-A3B-preserve-thinking)
- **Agentic tooling:** Qwen recommends Qwen-Agent and says to disable server-side reasoning and tool-call parsing when Qwen-Agent handles them. [Qwen3-Thinking-2507 card](https://huggingface.co/Qwen/Qwen3-235B-A22B-Thinking-2507)
- **Temperature, other evidence:** temperature had a negligible effect on agent interaction rates with gpt-oss-120b [Agents Explore but Ignore](https://arxiv.org/html/2604.17609v1). Temperature 0 did not fix multi-turn unreliability [PromptHub summary of Laban et al.](https://www.prompthub.us/blog/why-llms-fail-in-multi-turn-conversations-and-how-to-fix-it).

### Inferences
- **Our model sits on the trained-to-use-history side of a changed convention.** If Qwen3.8-Flash-Next inherits Qwen3.6's preserve-thinking training, our stack's default (prior reasoning dropped) is the configuration the vendor says to avoid for agents, and the one OpenAI's ARC-AGI-3 result says costs the most. This is the highest-prior untested context change.
  - It must be verified against the actual Qwen3.8 chat template and the serving engine's reasoning key name before any run (our memory notes an unresolved `reasoning_content` key issue).
- **Our temperature null is consistent with the outside evidence.** Our 1.0 hurt vs Franzen's 0.7, even though the Qwen3.6 card recommends 1.0 for general thinking. Our task resembles "precise" work, where Qwen recommends 0.6, and other evidence finds temperature weak for agents. A presence_penalty sweep is the one documented sampling knob left. Qwen warns of language mixing and a slight performance loss at high values.

### Gaps
- I could not find a Qwen3.8 or Qwen3.8-Flash-Next model card or chat-template documentation. Whether it supports `preserve_thinking`, and what it recommends for sampling, is unverified.
- Qwen publishes no measured delta for preserve_thinking on vs off.
- I found no Qwen guidance on where to put instructions (system prompt vs user turn) for multi-turn tool use.

## Q5. Few-shot exemplar trajectories and worked examples of probing an unknown game: do they help reasoning models in interactive settings?

### Takeaway
I found no controlled evidence that few-shot trajectories help reasoning models in interactive unknown-rules games. Two cases are mixed: a tutorial in the prompt helped o3 but hurt Claude-4-Sonnet on AutumnBench, and DeepSeek-R1's authors report few-shot degrades R1. Anthropic says multishot works with thinking, without data. Self-generated material helps more than material from another model. Cross-task induced workflow memory has older positive evidence on web tasks, but our seeded-lessons lever failed.

### Cited Findings
- **AutumnBench prompt_with_tutorial vs original:**

  | Model | Original | With tutorial |
  |---|---|---|
  | o3 | 0.177 | 0.221 |
  | Claude-4-Sonnet | 0.261 | 0.142 |
  | Gemini-2.5-Pro | 0.167 | 0.167 |

  8 environments; runs per cell not stated. [AutumnBench](https://arxiv.org/html/2510.19788v3)
- **DeepSeek-R1:** the paper reportedly states "Few-shot prompting consistently degrades its performance" and recommends zero-shot. [PromptHub summary](https://prompthub.us/blog/deepseek-r-1-model-overview-and-how-it-ranks-against-openais-o1) (secondary).
  - Counterpoint: an informal toy test found the effect depends on training (an RL model dropped 85% to 70%, another rose 78% to 82%). [tnn1t1s Substack](https://tnn1t1s.substack.com/p/few-shot-prompting-does-it-really)
- **Anthropic (vendor guidance, unmeasured):** "Multishot examples work with thinking. Worked examples in your prompt shape how Claude approaches similar problems in its own thinking blocks." [Anthropic prompting best practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices)
- **BALROG [2024]:** naive few-shot was infeasible because one NetHack demonstration can exceed 700,000 tokens. Few-shot was not evaluated. [BALROG](https://arxiv.org/html/2411.13543v1)
- **GameVerse:** tutorials plus own-failure reflections beat either alone by at least 3.6-4.7 points. Reflections written by another model did not help. [GameVerse](https://arxiv.org/html/2603.06656)
- **Manus (experiential):** repetitive in-context action-observation patterns cause the agent to imitate them ("don't get few-shotted"). [Manus blog](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- **Explore-then-Act:** injecting a summary of the agent's own exploration hurt untrained Qwen3-4B (23.4 to 21.2) but helped Claude-Opus-4.5 (+8.6 task delta). [Explore-then-Act](https://arxiv.org/html/2605.16143v1)

### Inferences
- **A hand-written worked example of "how to probe an unknown game" is a gamble.** It may anchor the model to the example's mechanics (Manus's few-shot rut; Claude's −0.12 with a tutorial on AutumnBench). The upside shown is model-dependent (o3 +0.04). With our noise floor it would need ≥4 passes to read, so it is low priority.
- **If tried, the evidence favors the model's own past successful probe sequences.** GameVerse's "self" reflections and our solved-level pins are examples. Generic hand-written or other-model exemplars score worse. This is close to levers we already tested (richmem, seednotes), which did not help, so expected value is low.

### Gaps
- I found no controlled study of few-shot trajectories for reasoning ("thinking") models in interactive games, ARC-AGI-3 included.
- I could not verify the DeepSeek-R1 few-shot quote from the primary paper in this session.
- Agent Workflow Memory and other cross-task "workflow induction" results were not re-retrieved here, so no numbers are given.
