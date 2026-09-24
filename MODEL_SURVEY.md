# Base-model survey (PLAN.md E4) — 2026-09-24

**Question.** Is there an open-weight model stronger than what we serve that fits the scored rerun: one
RTX Pro 6000 (96 GB), offline (Kaggle Models/datasets only), servable on a vLLM we can install without
internet, with KV headroom for ~28 concurrent games? A base-model change is the only lever that has ever
produced a step up in this lineage (Qwen3.6 1.21 → Qwen3.8-27B 1.94–2.18 → Flash-Next NVFP4 2.6–3.8,
policy unchanged), and every other lever has now been measured and closed (serving, observation, triage,
AVO, SFT ×3, TTT at G0).

**Answer: no.** The model we already serve is the strongest open model that fits at a sane precision.

## The field

Artificial Analysis Intelligence Index (v4.3, September 2026) as the common yardstick. No ARC-AGI-3 scores
exist for open-weight models; the public Kaggle board is itself the evidence that Qwen3.8 is the working
choice — every top public notebook runs it.

| model | params (active) | modality | AA index | 4-bit size | fits 96 GB? |
|---|---|---|---|---|---|
| MiMo-V2.6-Pro (09-21) | 1.02T (42B) | omni | **46** | ~510 GB | no |
| GLM-5.3 | — | — | 45 | — | no |
| Kimi K3 | 2.78T | — | 44 | — | no |
| **GLM-5.3-Flash** (08-26) | 320B (18B) | text+image | **42** | NVFP4 **198 GB**, IQ4_XS 158 GB (both on Kaggle) | no |
| MiMo-V2.6-Flash (09-21) | 309B (15B) | omni | not listed; "within a few points of Pro" on agent evals | ~155 GB | no |
| **Qwen3.8-Flash-Next — ours** | 125B + 51B n-gram (6B) | text+image+video | **40** | **NVFP4 82 GB** | **yes (production)** |
| DeepSeek V4.1 Flash (09-10) | 552B (8–16B) | text | 39 | ~276 GB | no |
| DeepSeek-V4-Flash-0731 | 284B (13B) | text (vision is a separate Exp model) | 34 | native 167 GB; **IQ1_S 84 GB** on Kaggle | only at ~1.6 bits, via a custom SGLang runtime |
| Mistral Small 4 | 119B (6.5B) | text+image | 11–27 | ~60 GB | yes, far weaker |
| Gemma-4-31B | 31B | text+image | — | fits | yes; competitors measured it *worse* than Qwen3.8 |

## Reading it

- **The frontier moved to 300B+ MoEs.** Everything that beats Flash-Next's 40 is ≥ 300B total. At 4 bits
  that is 150–200 GB against a 96 GB card; the only way in is ~2-bit quantization or CPU expert offload.
- **The gain on offer is small anyway.** The best candidate that could conceivably be squeezed in,
  GLM-5.3-Flash, is +2 index points. Quantizing a model from 4 to ~2 bits costs more than that on hard
  reasoning, and it would arrive with a new serving stack (hybrid KDA/sparse attention needs a very new
  vLLM, which we would have to extract offline — the NVFP4 arm showed that costs a week) and no KV headroom
  for 28 lanes. `kaggle_submission_corvid_nvfp4` already runs exactly this trade at the edge of the card.
- **DeepSeek-V4-Flash is the one frontier-class model that physically fits** (IQ1_S, 84 GB), and it is
  worse than ours at full precision (34 vs 40), text-only, and at 1.6 bits. Not a candidate.
- **Smaller models that fit easily are much weaker** (Mistral Small 4) or already measured worse
  (Gemma-4-31B, per competitors; see run archive "Do not spend on these").

## Decision

E4 closes: **keep Qwen3.8-Flash-Next NVFP4.** Re-check when (a) a ≤ 150B model scores above 40, or (b) a
Kaggle-hosted 4-bit checkpoint of a 300B-class model appears with a proven offline serving recipe that
leaves KV for ~28 lanes. Either would be one pre-registered run against the stock NVFP4 control (38 levels).

Sources: Artificial Analysis model pages (Qwen3.8-Flash-Next, DeepSeek V4 Flash, V4.1 Flash, Mistral Small
4, MiMo-V2.6-Pro); release coverage for GLM-5.3-Flash, DeepSeek-V4-Flash-0731, MiMo-V2.6; Kaggle Models
listings and `kaggle models instances list` sizes for the mirrors named above.
