# Model-side options for an open-model ARC-AGI-3 agent under Kaggle limits (stronger models, fine-tunes, post-training)

Scope: one RTX PRO 6000 Blackwell 96 GB, offline rerun, ~9 h for ~110 hidden games; current stack is Qwen3.8-Flash-Next (Intel W4A16 AutoRound + MTP draft) on SGLang, ~700 gen tok/s across 10 streams, ~47-51 per pass on the public 25. Research date 2026-10-06. Web sources are cited by URL. Internal or local sources (our repo, our memory notes, and forum dumps copied into `notebooks/milestone2/forum/`) are cited by local path and marked **[internal]**. Claims seen only in a search snippet, without the page being read, are marked **[snippet]**.

## Q1. Which open-weight models (2025-2026) are strongest for ARC-AGI / interactive agents, which fit 96 GB, and is there any head-to-head with Qwen3.8-Flash-Next?

### Takeaway
No open-weight model has a published ARC-AGI-3 score that beats Qwen3.8-Flash-Next, and every public 20+ Kaggle solution uses Flash-Next. Vendor benchmarks put Flash-Next ahead of every Qwen model that fits the card, including Qwen3.8-27B (and therefore its fine-tune Holo4-27B's base) and the older Qwen3.5-122B-A10B. Models stronger in general (GLM-5.3-Flash, MiMo-V2.6, DeepSeek V4.x) are 280B+ and do not fit at 4 bits. The fits-the-card alternatives are cheaper per token, not stronger: Ornith-1.5-35B-A3B, Holo4-35B-A3B and Holo4-27B are agentic fine-tunes whose value would have to come from throughput or agentic post-training. No one has published an ARC-AGI-3 measurement for any of them.

### Cited Findings
**ARC-AGI-3 scores (frontier and open)**
- As of March 2026, frontier AI systems scored below 1% on ARC-AGI-3, while humans solve 100% of the environments — [ARC-AGI-3 technical report, arXiv 2603.24621](https://arxiv.org/abs/2603.24621)
- llm-stats' ARC-AGI-3 leaderboard (last updated September 2026) tracks 5 models: GPT-6 Astra 0.999, Claude Opus 5 30.2%, GPT-5.6 Sol 7.8%. No Qwen model appears in its top entries — [llm-stats ARC-AGI-3](https://llm-stats.com/benchmarks/arc-agi-3) **[snippet]**
- A forum post says Astra went from 62.7% on the standard harness to 99.9% with the "Provider Adapter" harness — [Kaggle forum dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261002.txt>) **[internal; unverified third-party claim]**
- Open-weight results cited by a search aggregator: Tufa's Duck (Qwen 3.6 27B, ~1.6 mean score self-measured) and "Polyphony Agent" (Qwen 3.6 self-hosted, 19.8% on a *community* leaderboard) — [llm-stats ARC-AGI](https://llm-stats.com/benchmarks/arc-agi) **[snippet, unverified; community-leaderboard scores are not Kaggle scores]**

**What the Kaggle field actually runs**
- All three Milestone 2 prize winners (Daniel Franzen 27.9, Lord Han Solo 23.8, Lohit Siriki 22.5) run Tufa's Duck harness on TAAF and serve Qwen3.8-Flash-Next — [Kaggle discussion 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792) **[snippet]**; corroborated by [local copy of 744792](<D:/ARC AGI 3/notebooks/milestone2/forum/744792_comparing_m2_solutions_20261001.txt>) **[internal]**
- Milestone 1 (June 30, 2026): Tufa's Duck won on Qwen 3.6 27B FP8. 2nd (Reki) and 3rd (forge) used Gemma-4-31B as a vision-LLM policy — [ARC Prize Milestone 1 blog](https://arcprize.org/blog/arc-prize-2026-milestone-1)
- The model change from Qwen3.6 to Qwen3.8-27B to Flash-Next NVFP4 is the only step-up in our own lineage: LB 1.21 -> 1.94-2.18 -> 2.6-3.8, with the policy unchanged — [MODEL_SURVEY.md](<D:/ARC AGI 3/MODEL_SURVEY.md>) **[internal]**
- A competitor reports that "the gap in capability between 27B and flash next is quite large in my experiments" (2026-09-23) — [forum dump, topic 742835](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261001_c.txt>) **[internal]**

**Qwen3.8-Flash-Next vs other Qwen models (vendor numbers)**
- Flash-Next: released August 2026. 125B total, 6B activated, plus a 51B n-gram embedding and a 4B MTP. Hybrid Gated DeltaNet + Qwen Sparse Attention, 262K native context, license `qwen-community-1.0` — [HF model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- Flash-Next vs Qwen3.8-27B: DeepSWE 1.1 58.7 vs 42.2; SWE-bench Pro 62.5 vs 61.7; CoWorkBench (long-horizon office) 73.9 vs 70.7; JobBench 55.7 vs 33.4; Toolathlon 73.5 vs 67.1; IFBench 81.3 vs 79.5; GPQA-D 91.7 vs 89.2 — [HF model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- Qwen says Flash-Next-Base beats Qwen3.8-27B-Base on all 14 base benchmarks with ~1/9 the training FLOPs — [Qwen blog](https://qwen.ai/blog?id=qwen3.8-flash-next) **[snippet]**
- Artificial Analysis index (Sept 2026, our survey): MiMo-V2.6-Pro 46 (1.02T), GLM-5.3 45, Kimi K3 44, GLM-5.3-Flash 42 (320B, NVFP4 198 GB), Flash-Next 40 (NVFP4 82 GB, fits), DeepSeek V4.1 Flash 39 (552B), DeepSeek-V4-Flash-0731 34 (fits only at IQ1_S 84 GB). Nothing above 40 fits at a sane precision — [MODEL_SURVEY.md](<D:/ARC AGI 3/MODEL_SURVEY.md>) **[internal; AA numbers should be re-pulled before any decision]**
- Re-checked 2026-10-02: no Qwen 4; MiMo-V2.6-Flash-RL/-MOPD are the ~155 GB class; Flash-Next HF fine-tunes (Swift 1.5, abliterated, quants) are not ARC-trained — [memory: no-stronger-model-fits](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/no-stronger-model-fits.md>) **[internal]**

**Candidates seen in competitor configs (face-of-agi / richardcsaky "arena" runtime)**
- **Qwen3.5-122B-A10B NVFP4** (`nvidia/Qwen3.5-122B-A10B-NVFP4`): 48 layers (12 full attention, 36 Gated DeltaNet), 256 experts / 8 active, vision kept, **77.7 GiB** in 9 shards. That leaves ~14 GiB after weights, so the MTP head (4.7 GiB BF16) is not loaded. BF16 KV is pinned (24 KiB/token) because the FP8-KV path hit an XQA JIT link failure on their runtime — [candidate_profiles.py](<D:/ARC AGI 3/notebooks/milestone2/richardcsaky/runtime/src/arena/candidate_profiles.py>) **[internal copy of a public notebook]**
- **Ornith-1.5-35B-A3B NVFP4** (`ornith-ai/Ornith-1.5-35B-A3B-NVFP4`, MIT): Qwen3.6-35B-A3B shape (40 layers, 10 full attention, 30 GDN; 256 experts / 8 active), ~23.4 GB of shards, MTP depth 3 (acceptance 3.3/4 as for Qwen3.6), BF16 KV pinned. No public Kaggle mirror of the NVFP4 build as of 2026-09-26 — [candidate_profiles.py](<D:/ARC AGI 3/notebooks/milestone2/richardcsaky/runtime/src/arena/candidate_profiles.py>); [ornith manifest](<D:/ARC AGI 3/notebooks/milestone2/richardcsaky/runtime/src/arena/models/ornith15-35b-a3b-nvfp4.json>) **[internal]**
- **Holo4-27B NVFP4** (`Hcompany/Holo4-27B-NVFP4`, CC BY-NC 4.0): Qwen3.8-27B dense hybrid (64 layers: 48 GDN, 16 full attention), ~22.9 GB of shards, chat template byte-identical to Qwen3.8-27B. The config declares one MTP layer but the checkpoint has none, so it runs at MTP-0. Calibrated FP8 KV (32 KiB/token), Triton attention. Added to the arena on 2026-09-29 — [candidate_profiles.py](<D:/ARC AGI 3/notebooks/milestone2/richardcsaky/runtime/src/arena/candidate_profiles.py>); [holo4 manifest](<D:/ARC AGI 3/notebooks/milestone2/richardcsaky/runtime/src/arena/models/holo4-27b-nvfp4.json>) **[internal]**
- The same arena profile list also carries Qwen3.8-27B NVFP4/FP8, Qwen3.6-35B-A3B NVFP4, Nemotron 3 Super (120B / 12B active, ~80 GB, hung at 25 requests in v1), Nemotron 3.5 Lightning (30B / 3B active, ~21.6 GB), Tencent UI-Mate 9B/27B and MiniCPM5-2B. That marks it as a systematic model sweep; **no results for any candidate are published in the bundle** — [candidate_profiles.py](<D:/ARC AGI 3/notebooks/milestone2/richardcsaky/runtime/src/arena/candidate_profiles.py>) **[internal]**
- Lohit Siriki (M2 3rd): "Swift 1.5, a public fine-tune of the same model. No better per token and about 35% slower to decode on my setup." He also found that pruning a quarter of the experts gave more room and worse play — [Siriki WRITEUP](<D:/ARC AGI 3/notebooks/milestone2/sirikilohit/WRITEUP.md>) **[internal copy of public writeup]**
- Franzen (M2 1st) switched from RadixArk NVFP4 to Intel W4A16 AutoRound shortly before the deadline: "similar quality and throughput, while leaving more VRAM available for the KV cache" — [Franzen WRITEUP](<D:/ARC AGI 3/notebooks/milestone2/dfranzen/WRITEUP.md>) **[internal copy of public writeup]**

### Comparison table (fits-the-card candidates)
| model | params (active) | 4-bit weights on disk | license | MTP | agentic evidence | ARC-AGI-3 evidence |
|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next (ours) | 125B + 51B n-gram (6B) | NVFP4 ~82 GB; W4A16 used by Franzen | qwen-community-1.0 | yes (4B) | Toolathlon 73.5, JobBench 55.7, SWE-Pro 62.5 | all M2 winners; our ~47-51/pass public |
| Qwen3.5-122B-A10B | 122B (10B) | NVFP4 77.7 GiB | (Qwen; not checked) | head exists, unloadable (VRAM) | no numbers found | none published |
| Holo4-27B | 27B dense | NVFP4 ~22.9 GB | **CC BY-NC 4.0** | none in NVFP4 ckpt | OSWorld 85.2, OSWorld 2.0 61.7, AndroidWorld 85.1 | none published |
| Holo4-35B-A3B | 35B (3B) | (NVFP4 listed by vendor) | Apache 2.0 | (not checked) | OSWorld 80.8, OSWorld 2.0 30.9 | none |
| Ornith-1.5-35B-A3B | 35B (3B) | NVFP4 ~23.4 GB | MIT | yes, depth 3 | SWE-V 79, SWE-Pro 59.6, Terminal-Bench 2.1 67.8 | none |
| Qwen3.8-27B | 27B dense | NVFP4/FP8 | (Qwen) | yes | below Flash-Next on every listed agentic bench | our LB 1.94-2.18 vs Flash-Next 2.6-3.8 |

### Inferences
- Flash-Next stays the default. Each fits-the-card alternative trades reasoning quality for throughput (3B-active MoEs) or computer-use specialization (Holo4). The task is novel rule induction, not GUI operation, so neither fine-tune targets ARC-AGI-3's bottleneck. Siriki's finding that a public Flash-Next fine-tune (Swift 1.5) was no better per token is a direct precedent.
- Throughput (inference, not measured): Ornith/Holo4-35B at 3B active and ~23 GB of weights would leave ~65+ GB for KV and decode much faster than Flash-Next (6B active). That only pays if per-token quality is close, and our runs are token-bound (~2.8M tokens/run per [memory](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/MEMORY.md>)). Holo4-27B is dense with 27B active and no MTP, so expect aggregate decode well below Flash-Next. Qwen3.5-122B-A10B has 10B active, no MTP, BF16 KV and ~14 GiB of KV room: far fewer concurrent lanes and slower decode, with no benchmark showing it beats Flash-Next.
- Ornith's vendor numbers sit near Flash-Next on code-agent benches (SWE-Pro 59.6 vs 62.5; NL2Repo 46.2 vs 48.1; GPQA-D 89.2 vs 91.7). That makes it the only "cheaper and nearly as good" candidate worth a single paired offline run. Its license (MIT) is clean.
- Holo4-27B's CC BY-NC 4.0 license may conflict with ARC Prize's open-source requirement for prize eligibility. Holo4-35B-A3B (Apache 2.0) does not have that problem.

### Gaps
- No published ARC-AGI-1/2/3 or game-benchmark score was found for Holo4, Ornith, Qwen3.5-122B-A10B or Flash-Next. The face-of-agi arena sweep would be the only head-to-head, and its results are not in the public bundle.
- Qwen3.5-122B-A10B's own model-card benchmark numbers were not retrieved.
- The llm-stats ARC-AGI-3 and "Polyphony Agent 19.8%" figures were not verified against a primary source.
- Measured tok/s for Holo4/Ornith on RTX PRO 6000 SGLang/vLLM was not found.

## Q2. What are Holo4 (H Company) and Ornith, and what do they report (especially game / GUI / agentic tasks)?

### Takeaway
Holo4 (H Company, released 2026-09-28) is a computer-use VLM family: a 27B dense model on Qwen3.8-27B and a 35B-A3B MoE. It was trained with large-scale agentic SFT (127B tokens) plus two merged online-RL experts, and reports SOTA-class OSWorld/AndroidWorld numbers. Ornith-1.5-35B-A3B (ornith-ai / "Deep Reinforce", ~2026-08-20, MIT) is a self-improving GRPO fine-tune on a Qwen3.5/3.6-MoE base that reports strong coding-agent numbers. Neither reports ARC-AGI or game results.

### Cited Findings
**Holo4 (H Company)**
- Released September 28, 2026 in two sizes, 27B dense and 35B-A3B MoE. Open weights in BF16, FP8, NVFP4 and 4-bit GGUF; Holo4-27B is CC BY-NC 4.0 and Holo4-35B-A3B is Apache 2.0 — [Unite.AI](https://www.unite.ai/h-company-releases-holo4-open-weight-models-for-computer-use-agents/); [H Company newsroom](https://hcompany.ai/newsroom/holo4)
- Holo4-27B: built on Qwen3.8-27B; VLM for computer use; 262,144 context; vLLM and SGLang serving documented — [HF Hcompany/Holo4-27B](https://huggingface.co/Hcompany/Holo4-27B)
- Training: (1) SFT on **127B tokens**, "about three quarters are successful agentic trajectories from our Agentic Task Factory" (desktop 45%, web 14%, MCP/API 12%, mobile 3%, plus multimodal reasoning and text-only tool use). (2) "Two RL experts" trained with "asynchronous online reinforcement learning on long-horizon tasks", one for desktop/web and one for terminal/MCP/API. (3) Both merged back "with equal weight and no further training" — [H Company newsroom](https://hcompany.ai/newsroom/holo4)
- Benchmarks (27B / 35B-A3B): OSWorld 85.2% / 80.8%; OSWorld 2.0 61.7% / 30.9%; ALE-CLI 44.1% / 30.9%; AutomationBench 45.4% / 34.5%; AndroidWorld 85.1% / 77.6% — [H Company newsroom](https://hcompany.ai/newsroom/holo4)
- "Holo4 models improve significantly over their Qwen base", but no base-vs-Holo4 delta table is given. The sister model Holotron4 Nano (on Nemotron 3 Nano Omni) went from 21.0% to 76.3% on OSWorld — [H Company newsroom](https://hcompany.ai/newsroom/holo4)
- No comparison to Qwen3.8-Flash-Next and no game/ARC benchmark — [HF Hcompany/Holo4-27B](https://huggingface.co/Hcompany/Holo4-27B)

**Ornith-1.5-35B-A3B**
- 35B total / ~3B active MoE for coding, reasoning and agentic workloads, on the `qwen3_5_moe` architecture under an MIT license — [MindStudio deploy](https://www.mindstudio.ai/blog/ornith-1-5-35b-a3b-local-run); [HF ornith-ai GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) **[snippet]**
- Organization "Deep Reinforce", released August 20, 2026. Training is "a joint self-improvement loop that generates its own training tasks, builds scaffolds to solve them, and optimizes rollouts through reinforcement learning (GRPO)", rewarding scaffold and solution jointly — [MindStudio benchmarks](https://www.mindstudio.ai/blog/ornith-1-5-35b-a3b-benchmarks)
- Vendor-reported (Ornith 1.5 / Qwen3.6-35B / Qwen3.5-397B / Gemma-4-31B): SWE-bench Verified 79 / 73.4 / 76.4 / 52; Terminal-Bench 2.1 67.8 / 52.5 / 53.5 / 42.1; SWE-bench Pro 59.6 / 49.5 / — / 35.7; DeepSWE 22 / 0 / 1 / 0; GPQA-D 89.2 / 86 / 88.4 / —; MCP-Atlas 70.2 / 62.8 / 72.3 / 55; Toolathlon-Verified 48.7 / 41.7; NL2Repo 46.2 / 29.4 / 36.8 — [MindStudio benchmarks](https://www.mindstudio.ai/blog/ornith-1-5-35b-a3b-benchmarks)
- **Conflict:** MindStudio says it builds on "Qwen3.5 and Gemma4", while the face-of-agi profile describes it as "a GRPO-trained fine-tune with the Qwen3.6-35B-A3B shape" — [MindStudio](https://www.mindstudio.ai/blog/ornith-1-5-35b-a3b-benchmarks) vs [candidate_profiles.py](<D:/ARC AGI 3/notebooks/milestone2/richardcsaky/runtime/src/arena/candidate_profiles.py>) **[internal]**
- A third-party Medium headline claims it "beats Opus 4.8" — [Medium](https://medium.com/data-science-collective/ornith-1-5-35b-a3b-the-ai-agent-that-trains-itself-beats-opus-4-8-4ebb45b6b92b) **[snippet; promotional, unverified]**

### Inferences
- Holo4 is the clearest public evidence that agentic SFT plus online RL on long-horizon environments gives large gains on a Qwen3.8 base (Holotron's 21 -> 76 on OSWorld). The skills involved, though (GUI grounding, known-app workflows), are close to the opposite of ARC-AGI-3's "no rules, infer the goal". Any transfer to ARC-AGI-3 is untested.
- DeepSWE 1.1 58.7 (Flash-Next card) vs DeepSWE 22 (Ornith page) are likely different benchmark versions and are not comparable.

### Gaps
- No ARC-AGI, BALROG, game or puzzle results were found for either family. No HF model card for Ornith was read directly (benchmarks come via MindStudio).
- Holo4's RL compute, environment count and base-vs-Holo4 delta are not disclosed.

## Q3. Which RL / test-time-training / distillation recipes improved ARC or interactive-game performance for small models, at what compute? Could RL on the 25 public + community games work without overfitting?

### Takeaway
On static ARC (1/2), test-time training plus synthetic data is the proven small-model recipe: 4-8B models reach 24% on ARC-AGI-2 and ~53% on ARC-AGI-1 on Kaggle-class hardware. Training on one's own search traces (SOAR) also works. On interactive games, multi-turn RL (GRPO/PPO variants) reliably improves in-domain and unseen-*difficulty* play of the same game family. Cross-game transfer is weak or negative ("generalization tax"), which matters because ARC-AGI-3's hidden games are novel by design. On ARC-AGI-3 itself, no public recipe has shown a gain. One open repo does GRPO LoRA on Qwen3.8-27B in the Duck harness, results unknown. Two competitors report no gain from SFT (H200 scale) or from an RL pipeline on Flash-Next. Our own three SFT adapters and a TTT/OPSD gate all failed.

### Cited Findings
**Test-time training and synthetic data on static ARC**
- TTT (Akyürek et al., Nov 2024): an 8B LM with test-time fine-tuning reaches **53.0%** on the ARC-AGI-1 public validation set, and **61.9%** ensembled with program synthesis. Improvement over the fine-tuned baseline is up to ~6x — [arXiv 2411.07279](https://arxiv.org/abs/2411.07279)
- ARC Prize 2024 winners used TTT-based pipelines; the ARChitects took the top prize — [ARC Prize 2024 technical report](https://arxiv.org/pdf/2412.04604)
- ARC Prize 2025 (ARC-AGI-2): NVARC 24.03% (1st), building on the 2024 ARChitects TTT approach with "heavy use of synthetic data generation", ~$0.20/task. The ARChitects 16.53% used a 2D-aware masked-diffusion LM with recursive self-refinement. MindsAI 12.64% used a heavily engineered TTT pipeline (augmentation ensembles, tokenizer dropout) — [ARC Prize 2025 technical report, arXiv 2601.10904](https://arxiv.org/html/2601.10904v1)
- NVARC details: a 4B Qwen model alone scored 24% private. Their synthetic set started from 260k generated puzzle descriptions (combining ~3,000 elementary descriptions seeded from H-ARC/BARC and expanded with Claude/GPT-4o), filtered to ~100k by keeping puzzles where ≥8 of 20 independent code implementations agree. Inference was ≤12 h on four small GPUs. Training GPU-hours are not disclosed — [Trelis summary](https://trelis.substack.com/p/nvarc-2025-arc-prize-winners) **[secondary source; the exact base-model variant ("Qwen-4B" vs a Qwen-VL 4B) is ambiguous in the summary]**
- Paper awards 2025: TRM (7M params) 45% ARC-AGI-1 / 8% ARC-AGI-2 via deep supervised recursive refinement. SOAR fine-tunes an LLM "on its own search traces", improving open models on ARC-AGI-1 by "up to 52%". CompressARC (76K params, no pretraining) 20% / 4%, at ~20 min/puzzle on an RTX 4070 — [arXiv 2601.10904](https://arxiv.org/html/2601.10904v1)
- Refinement harnesses on frontier models: Gemini 3 Pro 31% ($0.81/task) -> 54% ($31/task) — [arXiv 2601.10904](https://arxiv.org/html/2601.10904v1)

**Multi-turn RL on games and interactive environments**
- SPIRAL: self-play RL on zero-sum text games. From Qwen3-4B-Base, training only on Kuhn Poker gave +8.6% math and +8.4% general reasoning, beating SFT on 25,000 expert trajectories; +2.0% average on DeepSeek-R1-Distill-Qwen-7B. Different games train different skills (TicTacToe -> spatial) — [arXiv 2506.24119](https://arxiv.org/abs/2506.24119); [GitHub](https://github.com/spiral-rl/spiral) **[snippet-level numbers]**
- RAGEN / StarPO: multi-turn RL for agents in Sokoban/FrozenLake-type environments. Documents the "echo trap" collapse in multi-turn RL and proposes stabilized variants — [RAGEN paper](https://ragen-ai.github.io/pdf/RAGEN.pdf)
- GEM (a gym for agentic LLMs) benchmarks PPO, GRPO and REINFORCE in single- and multi-turn settings. Its REINFORCE with Return Batch Normalization suits dense per-turn rewards better than GRPO — [arXiv 2510.01051](https://arxiv.org/pdf/2510.01051) **[snippet]**
- Turn-PPO argues that plain GRPO is limited for long-horizon multi-turn tasks and uses a turn-level MDP instead — [arXiv 2512.17008](https://arxiv.org/abs/2512.17008) **[snippet]**
- SPA (world-model/state pre-training before RL) raised Qwen2.5-1.5B-Instruct Sokoban success from 25.6% to 59.8% on unseen environments over vanilla RL — [arXiv 2510.15047](https://arxiv.org/html/2510.15047v2) **[snippet; attribution from search summary]**
- MARSHAL (multi-agent game RL) reports up to +28.7% on three held-out games — [MARSHAL preprint](https://nicsefc.ee.tsinghua.edu.cn/nics_file/pdf/669b204c-34e5-4359-b795-50c1045786b6.pdf) **[snippet]**
- CAST (2026-07-28) uses game solvers' state-value changes as turn-level advantages for RLVR (Sokoban, Minesweeper, Rush Hour). It beats all trained baselines in-domain and at unseen difficulty, with the best zero-shot average on ALFWorld/WebShop — [arXiv 2607.25308](https://arxiv.org/abs/2607.25308)
- "Paying Less Generalization Tax" (Meta et al., 2026-01-26) studies cross-domain RL generalization (Sokoban, SciWorld, ALFWorld). Held-out performance is better preserved by richer state (adding distractor features), higher planning complexity, and step-by-step thinking during RL. Heavy SFT warmup "undermines generalization to domains that are not included in the mid-training datamix" — [arXiv 2601.18217](https://arxiv.org/abs/2601.18217)
- A search summary states that easy-to-hard multi-turn RL "generalizes to higher task complexities within the same environment family" but "fails to transfer across games with fundamentally different dynamics" — search results for RAGEN/related work **[snippet; originating paper not confirmed]**

**On-policy self-distillation (Tufa's research line)**
- Tufa Labs (He, Sieber, Saponati; 2026-05-29): OPSD uses arbitrary world feedback as a learning signal. The initial student/self-teacher gap linearly predicts final improvement across context types and model families, so a configuration's outcome can be forecast without training. Code: Tufalabs/opsd-predictive-law — [arXiv 2605.30070](https://arxiv.org/abs/2605.30070)
- Related 2026 work reports OPSD side effects (reduced output diversity with sampled demonstrations) — [arXiv 2606.26091](https://arxiv.org/abs/2606.26091) **[title-level only]**

**Direct ARC-AGI-3 post-training attempts**
- U4AR/qwen38-arc3-rl: GRPO-style LoRA RL (clipped importance ratio against vLLM sampling logprobs; group-mean advantages per game/level) on Qwen3.8-27B BF16 in the Duck harness. Starts from Shockem's "Terse-Coder" LoRA (r=16) or trains r=32 from scratch. Reward = solved·(1 + α·max(0, 1 − tokens/T_ref)). Trains on a subset of the public 25 with the rest held out. 12 concurrent episodes per vLLM server; 2x H100 NVL; 32k context via CPU-offloaded checkpointing (~74 GB peak) — [GitHub U4AR/qwen38-arc3-rl](https://github.com/U4AR/qwen38-arc3-rl). Its `results/REPORT.md` returned 404, so **outcomes are unknown**.
- Competitor (2026-09-30): SFT on H200s with Qwen Max and Astra as teachers, on synthetic LS20/CD82 variants, "stall" points and periodic teacher moves, at several LRs, on both Flash-Next and Qwen3.8-27B. "No permutation of these has been able to make meaningful improvements… finetuning with Qwen Flash Next is very difficult because it's an MoE model" — [forum dump, topic 742835](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261001_c.txt>) **[internal]**
- Competitor (2026-09-24): "built and validated rl training pipeline of Qwen 3.8 Next Flash based [on] miles, but I did not gain any performance" — [same dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261001_c.txt>) **[internal]**
- Competitor (2026-09-28): one LoRA attempt gave "+2 on the public games", before Flash-Next NVFP4, which was "too big for that approach on my RTX 6000" — [forum dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261001_a.txt>) **[internal]**
- Another competitor: "RL is possible for the qwen 3.8 27b after high quantization (still need good compute) but on the flash next model its impossible" without NVIDIA-scale resources — [forum dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261001_a.txt>) **[internal; opinion]**
- Siriki (M2 3rd): a LoRA trial on Qwen3.8-27B on Kaggle TPU, trained on an open game pool, "scored badly" — [Siriki WRITEUP](<D:/ARC AGI 3/notebooks/milestone2/sirikilohit/WRITEUP.md>) **[internal copy]**
- Distillation caveat raised on the forum: OpenAI's Terms of Use (effective 2026-01-01) prohibit using output "to develop models that compete with OpenAI", which makes Astra-distilled weights risky for an open-source prize entry — [forum dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261001_c.txt>) **[internal; ToS not independently checked]**
- Our own results:
  - Three LoRA-SFT adapters on Qwen3.8-27B. Each cut held-out loss by ~15%, and none beat base. v1 went from 30.7 to 18.3 levels/pass and acted sooner (+9.4 pp dead actions); v3 scored 13.7 vs control 15.3.
  - TTT/OPSD killed at gate G0: handed a literal level solution, Qwen3.8-27B's moves improved only +4.3 pp on progress (CI includes 0), so the self-teacher gap is too small to distil.
  - Source: [memory: tufa-1881-points-to-post-training](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/tufa-1881-points-to-post-training.md>) **[internal]**
- Community-game metadata: 201 of 249 baseline lists disagree with the engine — [MEMORY.md index](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/MEMORY.md>) **[internal]**

**Compute reference points**
- Tufa's Orbit Wars (Kaggle, 1st of 4,729; 2026-07-18): a 200M-param transformer trained by self-play PPO for 15B steps. The final model took **~2,400 B200-hours** on four 8xB200 nodes with 8,192 parallel environments, at ~6.3M steps per GPU-hour — [Tufa Labs research](https://tufalabs.ai/research/orbit-wars/). (Not an LLM; it shows the team's RL-at-scale capability.)
- Holo4: 127B SFT tokens plus two RL experts; compute undisclosed — [H Company newsroom](https://hcompany.ai/newsroom/holo4)

### Inferences
- **TTT as published does not port directly.** ARC-1/2 TTT fine-tunes on a task's demonstration pairs, but ARC-AGI-3 gives no demonstrations, only the agent's own transitions. Our G0 result, that the model barely uses even a literal solution, suggests per-game test-time distillation on this model has little signal. A TTT variant would need a self-supervised target such as next-frame prediction / world-model loss on the game's own transitions, and would have to fit in the ~9 h / 110-game budget alongside inference. No public evidence shows that works.
- **RL on 25 public + community games: overfitting risk is high but bounded by design choices.**
  - Generalization is reliably in-family and unseen-difficulty, not cross-dynamics.
  - The hidden games are novel by construction. The reward should therefore target game-agnostic behaviours (exploration efficiency, hypothesis testing, not acting before evidence, token economy as in U4AR's reward), not game solutions.
  - Hold out by game, not by level.
  - Keep reasoning on during RL and avoid a heavy SFT warmup, per the generalization-tax paper.
  - Community games need engine-validated baselines before they are used as reward signal.
- **Practical feasibility on Flash-Next is the binding constraint.** It is an MoE with a 51B n-gram table, and two competitors report Flash-Next fine-tuning as very hard or gainless. RL on a 27B dense model is feasible on 2x H100 (U4AR) but starts from a weaker base (our LB 1.94-2.18 vs 2.6-3.8). The gain would have to exceed that gap first.
- The one public post-training success adjacent to this task (Holo4) used 127B tokens of curated agentic trajectories plus online RL. That is orders of magnitude beyond a weekly 6 h Kaggle quota and would need rented clusters, with the trained weights published before the deadline.

### Gaps
- U4AR's measured before/after levels and GPU-hours are unknown (REPORT.md 404).
- No paper reports RL or TTT gains on ARC-AGI-3 specifically for any open model.
- Exact compute for NVARC's training, MindsAI's TTT and SOAR was not retrieved.
- Whether ARC Prize rules cap external training compute is unknown; a forum user asked and no answer was found.

## Q4. What do ARC Prize 2025/2026 winner reports say about training data and methods, and what is known about how the top ARC-AGI-3 Kaggle teams (Tufa Labs, Yi-Chia Chen) trained or chose models?

### Takeaway
- **Public winners:** the public Milestone 2 winners did **no training**. They won on serving and memory engineering (FP8 KV, 4-bit weights, 128K context, scheduling) around stock Duck + Qwen3.8-Flash-Next.
- **Leaders:** the two teams far above them (Tufa ~52, Yi-Chia Chen ~48 vs Franzen-copy ~26-35) have published nothing about method. Tufa's public footprint (RL-framework forks, OPSD research, a 2,400 B200-h self-play RL win) strongly suggests post-training, but this is unconfirmed.
- **ARC Prize 2025 (static ARC):** winners trained small models with synthetic data plus TTT.

### Cited Findings
- M2 winners: Franzen 27.9% ($25K), Lord Han Solo 23.8%, Lohit Siriki 22.5%. All run Duck on TAAF with Qwen3.8-Flash-Next; Lord Han Solo published no writeup — [Kaggle discussion 744792](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792) **[snippet]**
- Franzen: "I rented approximately 150 GPU-hours on single RTX PRO 6000 instances… This was inference and testing compute; I did not train or fine-tune the models" — [Franzen WRITEUP](<D:/ARC AGI 3/notebooks/milestone2/dfranzen/WRITEUP.md>) **[internal copy of public writeup, github.com/da-fr/arc-agi-3-solution]**
- rellik13/Siriki went from 14.49 to 22.53 by changing only the KV dtype (BF16 to FP8) and the history trims, with prompts and model unchanged — [memory: milestone-2-solutions](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/milestone-2-solutions.md>) **[internal]**
- Leaderboard: Yi-Chia Chen posted 28.34% as a "new 1st place" — [ARC Prize on X](https://x.com/arcprize/status/2104590501915787290) **[snippet; date not retrieved]**. Yi-Chia is currently 2nd at 48.59 — [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard) **[snippet]**. Our 2026-10-02 pull showed Tufa 52.51 and Yi-Chia Chen 48.07, then ~20 teams at 31-35 (Franzen copies) — [memory: why-top-teams-score-19](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/why-top-teams-score-19.md>) **[internal]**
- Yi-Chia Chen is solo and went from 15.98 to 48.07 between 09-24 and 10-01. No method, model or writeup was found — [same memory note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/why-top-teams-score-19.md>) **[internal]**; no web source located.
- Forum view: Tufa and Yi-Chia "are unlikely to share their solutions right now, especially if claiming the prize would require them to disclose their training data, base model, or other core resources" — [forum dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261002.txt>) **[internal; opinion]**
- Tufa's Milestone 1 Duck: Qwen 3.6 27B FP8, the agent writes Python in a REPL, and "hand-crafted tools actually hurt the model; letting it improvise worked better" — [ARC Prize Milestone 1 blog](https://arcprize.org/blog/arc-prize-2026-milestone-1); 1.21% at M1 — [Tufa on X](https://x.com/tufalabs/status/2072336849465417747)
- Tufa's GitHub org forked RL post-training stacks (verl, slime, miles) plus vllm/sglang on 2026-09-09; `duck-harness` has had no commits since 2026-07-01 — [Tufalabs GitHub](https://github.com/Tufalabs); fork dates from our `gh api` check — [memory note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/tufa-1881-points-to-post-training.md>) **[internal]**
- Tufa's July writeup: "we expect this approach to scale with better small models and additional post-training". Tufa (topic 742801) will open-source only at the competition end (11-02), not for M2 — [memory note](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/tufa-1881-points-to-post-training.md>) **[internal]**
- Tufa research relevant to post-training: OPSD predictive law (2026-05-29) — [arXiv 2605.30070](https://arxiv.org/abs/2605.30070); Orbit Wars self-play PPO at ~2,400 B200-h (2026-07-18) — [Tufa Labs](https://tufalabs.ai/research/orbit-wars/)
- Prize rules as discussed on the forum: a fine-tuned model used in a notebook must be published before the deadline. Whether the dataset and training script must also be released was an open question — [forum dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261001_a.txt>) **[internal]**. The competition page says "All code and methods must be open sourced to be eligible for prizes" — [arcprize.org ARC-AGI-3 competition](https://arcprize.org/competitions/2026/arc-agi-3)
- Other teams named as training-based (09-24 forum reading): NVARC3 (synthetic data), Franzen = ARChitects (TTT background), Tong Hui Kang (won a Nemotron progress prize by fine-tuning) — [memory: why-top-teams-score-19](<C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/why-top-teams-score-19.md>) **[internal]**
- One forum participant plans to "give away whatever fine-tuned model I have mid-month" (October) — [forum dump](<D:/ARC AGI 3/notebooks/milestone2/forum/forum_20261002.txt>) **[internal]**
- ARC Prize 2025 (static ARC-AGI-2): every top Kaggle entry used TTT and/or synthetic data on small models (NVARC 4B + ~100k verified synthetic puzzles; MindsAI TTT; ARChitects masked diffusion). Paper winners stressed self-improvement on own traces (SOAR) and tiny recursive models (TRM). The report's core finding is that performance "remains fundamentally constrained by knowledge coverage" — [arXiv 2601.10904](https://arxiv.org/html/2601.10904v1)

### Inferences
- The ~2x gap between the leaders and the best public stack is not explained by any published model choice. If it is post-training, it was done on Flash-Next or a model that fits, and the weights must become public before the final deadline (forum reading of rules). Watch for newly published Kaggle Models / HF checkpoints from Tufa or Yi-Chia Chen as the earliest leak of method.
- Static-ARC winners' ingredients (synthetic task generation with verification consensus, plus adaptation) map most naturally onto ARC-AGI-3 as **procedurally generated training games with engine-verified rewards**. Nobody public has shown this works on the interactive benchmark.

### Gaps
- No primary source on Yi-Chia Chen's model, training or harness.
- No Tufa ARC-AGI-3 Milestone 2 writeup. The link between their RL forks/research and their 52.51 is circumstantial.
- The Kaggle discussion pages and the arcprize.org M2 announcement were not directly fetched (Kaggle is JS-rendered); M2 facts rely on a search snippet plus local forum dumps.
- The exact competition rules on external training compute and on releasing training data were not located.
