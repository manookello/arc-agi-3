# The harness and the model, as a fine-tune must see them (2026-10-07)

A fine-tune only helps if it trains on exactly what the model sees at play time, token for token. This file records
that: what Franzen's harness sends, what the model is, and what that means for training. Every number has a
source. Where a fact is still open, the line says so, and §4 lists the probe that settles it.

## 1. The harness (Franzen's Milestone 2 stack plus our levers)

**Lineage.**
- Tufa's Duck agent, in the TAAF bundle, with Franzen's harness patch.
- Our levers: solvedmem (solved-level memory), truthfix (sandbox bug fixes) and schedidx (the scheduler).
- Served by SGLang Pennyroyal v2.5.3.
- Source: `kaggle_submission_franzen/`, `notebooks/milestone2/dfranzen/`.

**Serving (Franzen's launcher, cell 7, `CFG`).**
- 10 concurrent requests, context `(116+12+8)*1024` = 136K tokens, 12K output cap, FP8 KV cache.
- MTP speculative decoding: 3 steps, with albucino's INT4 draft.
- `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, `--ple-offload-embedding`, which keeps the n-gram
  table in host RAM.
- Sampling is the checkpoint's `generation_config.json`: temperature 1.0, top_p 0.95, top_k 20. The requests send no
  sampling kwargs.
- Every request sends `chat_template_kwargs = {"preserve_thinking": true}` and `tool_choice = "auto"`.

**One request**, measured on `su15` p0 of `franzen_solvedmem_truth_sched_rerun_v2` (34 requests, 68 log events):

| part | content |
|---|---|
| system | ~5K tokens: the game overview, color legend, the runtime variables, the segmentation format, how to act |
| tools | exactly one, `python`: "Run one ephemeral Python snippet against preloaded ASCII game state…". Globals: `current_frame`, `previous_frame`, `history`, `transitions`, `last_transition`, `valid_actions`, `last_action_call_result`, `frame_diff`, and `action(actions)` |
| user (each turn) | text (state, step, level, valid actions, instructions) plus **one 640x640 board image** (400 image tokens) |
| assistant | `reasoning_content` (kept in history: median 1.7K chars, max 26K) plus `tool_calls` (python code). Content is empty in 1,042 of 1,080 |
| tool | JSON `{tool, returncode, stdout}`; `action(...)` prints `[action] MOUSE(row=28, col=34) -> effect` |

- Prompt tokens: median 44K, max 115K. Completion: median 1.0K, max 8.9K.
- Messages per request: median 44, max 92. Images per request: median 20, max 47 (about 8K image tokens at the
  median).
- Every completion in the sample ended in `tool_calls`.
- The model **acts from inside the python tool**: `action([...])` executes real moves, so a "move" is code, not a
  separate tool.

**The context lifecycle.**
- A game is one long conversation. When the prompt nears the budget, the trimmer evicts the oldest turns.
- An eviction re-prefills ~85K tokens, and handover happens only at evictions.
- solvedmem pins each cleared level's facts and its "Rule for level N" at the end of the system prompt, and only at
  evictions.
- schedidx decides which waiting game gets a freed stream.

**What it costs.**
- A game gets ~175K tokens in the rerun regime, about 6 turns and ~20K tokens per cleared level (median, CV 0.42).
- The run is decode-bound at ~700 tok/s across 10 streams.

## 2. The model

**Qwen3.8-Flash-Next** (`model_type: qwen4_exp`, `Qwen4ExpForConditionalGeneration`), served as
`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`.

| | value (config.json of the Intel checkpoint) |
|---|---|
| layers | 48, repeating [3x Gated DeltaNet linear attention, 1x full attention with a QSA sparse indexer] |
| hidden | 2,560 with hyper-connections (`hc_count` streams, gated residual mixers) |
| full attention | 24 heads, 2 KV heads, head_dim 256, plus the indexer (token budget, compress ratio) |
| linear attention | 16 key heads, 48 value heads, dim 128, conv kernel 4 |
| MoE | 512 experts, 10 per token, expert FFN 640, plus a shared expert (640) with a sigmoid gate |
| n-gram (PLE) | 20M-row hashed bi/tri-gram table injected at layer 2, 51B parameters (~95 GiB BF16) |
| MTP | 1 extra full-attention layer (the 4B speculative head) |
| vision | 27-layer ViT, hidden 1,152, patch 16, merge 2 |
| vocab / context | 248,320 / 262,144 |

**Parameter budget.**
- Routed experts are 48 x 512 x 3 x 2,560 x 640 = ~121B of the 125B.
- Everything else is ~4.5B: attention, DeltaNet, shared experts, routers, embeddings, lm_head, vision.

**What the Intel W4A16 checkpoint quantizes.**
- **Only the routed experts are INT4** (auto_round, group 128).
- Excluded and still BF16: `lm_head, embed_tokens, visual, linear_attn, self_attn, hyper_connection, mlp.gate,
  shared_expert, in_proj_a, in_proj_b, ple, mtp, indexer`.
- 17 shards, 181 GB: shard 16 is the 102 GB n-gram table, and the rest is ~74 GB that sits on the GPU.

**Chat template** (`chat_template.jinja`, 8.95 kB):
- ChatML: `<|im_start|>role … <|im_end|>`. Tools are listed as JSON inside `<tools>` in the system turn.
- A tool call is `<tool_call>\n<function=python>\n<parameter=code>\n…\n</parameter>\n</function>\n</tool_call>`.
- A tool result is rendered as a **user** turn `<tool_response>\n…\n</tool_response>`.
- Reasoning is `<think>\n…\n</think>\n\n`, kept for every past turn because `preserve_thinking` is true.
- `reasoning_effort` defaults to `xhigh`.
- An image is `<|vision_start|><|image_pad|><|vision_end|>`.
- The generation prompt is `<|im_start|>assistant\n<think>\n`.

**In transformers.**
- Support is in **transformers ≥ 5.19.0** (`models/qwen4_exp/`).
- It is absent from 5.12.1, which is what Franzen's SGLang wheelhouse ships.
- Training-relevant facts from `modeling_qwen4_exp.py`:
  - `supports_gradient_checkpointing = True`. Decoder layers are `GradientCheckpointingLayer`.
  - `_no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]`. The n-gram table is kept off the GPU by
    design, and its lookup runs on the table's device, so it can stay in host RAM during training.
  - DeltaNet uses fla kernels (`chunk_gated_delta_rule`) when present, with a pure-torch chunked fallback.
    causal-conv1d is the same.
  - Attention is SDPA only (`_supports_flash_attn = False`). The QSA indexer builds a token-selection mask over the
    whole sequence, which is the long-context memory risk for training.
  - Experts are **fused 3D parameters** (`gate_up_proj [E, 2I, H]`, `down_proj [E, H, I]`) behind
    `@use_experts_implementation`.
  - `logits_to_keep` limits the 248K-wide logits to the positions trained on. Full-sequence logits at 32K tokens
    would be ~32 GB.
  - `_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`: transformers drops the MTP layer.

## 3. What this means for a fine-tune

1. **Train the parts that are still BF16.**
   - LoRA on `self_attn`, `linear_attn` and `shared_expert`: ~4.5B parameters live, all full precision.
   - The INT4 experts stay frozen; gradients only pass through them.
   - The adapter **merges into BF16 tensors with no re-quantization**. The merged checkpoint is Intel's shards with
     the non-expert tensors replaced, and SGLang serves it unchanged.
   - This removes the AutoRound step from `STAGE1_PLAN.md` §6.
2. **Render training text with the model's own template from logged requests. SETTLED 2026-10-07.**
   - `kaggle_train_probe/render.py` reproduces SGLang's `usage.prompt_tokens` **exactly on 192 of 192** logged
     requests across 5 games (su15 34, s5i5 38, sp80 39, lf52 40, wa30 41; up to 115K tokens, 1-47 images).
   - It needs only jinja2 and tokenizers.
   - Two server-side steps had to be copied:
     - Tool-call `arguments` are parsed from JSON strings to dicts.
     - The tool list is SGLang's `Tool.model_dump()`: `{"type", "function": {"description", "name",
       "parameters", "strict": false}, "defer_loading": null}`, in that order. Without it, every request comes out
       11 tokens short.
   - Each image is one `<|image_pad|>` in the text, expanded to 400 tokens for a 640x640 board.
3. **Images are part of every turn.** Training must run the frozen vision tower, or drop old images the way the
   trimmer does. The student must see what it sees in play.
4. **Long context is the memory bill.**
   - The median prompt is 44K. Train on the last N turns re-rendered under a budget (start at 16K), and check that the
     gain holds at full length.
   - The indexer mask and the 248K vocab are the two tensors to watch.
5. **The memory sum on one RTX PRO 6000 (96 GB).**
   - Weights ~74 GB, including ~9 GB of BF16 non-experts.
   - LoRA r=16 with AdamW is under 1 GB.
   - Checkpointed activations at 16K tokens: 48 x 16K x 2,560 x 2 B x `hc_count` = ~4 GB x `hc_count`.
   - That leaves ~15-20 GB of headroom, so it may fit at 8-16K. The n-gram table needs ~100 GB of host RAM, which
     SGLang already uses on the same machine.

## 4. Open, and settled by the training probe (`kaggle_train_probe/`)

| question | why it decides the plan |
|---|---|
| Does transformers 5.19 load the Intel INT4 experts as INT4 (fused, or per-expert QuantLinear), or does it dequantize them to ~240 GB? | dequantized means no training on Kaggle |
| Does the HF forward match SGLang's log-probs on a real harness request? | training on a wrong forward teaches nothing |
| Does backward run through the INT4 experts, and at what peak memory and seconds per step at 8K / 16K / 32K? | it sizes the whole training budget |
| ~~Does the template's token count equal SGLang's `prompt_tokens`?~~ | **settled offline: 192/192 exact** (§3.2) |
| Does a merged adapter load and serve in SGLang? | the path to the scored notebook |
