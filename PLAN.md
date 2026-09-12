# ARC-AGI-3 — strategy to Milestone #2 (2026-09-30)

Supersedes the 2026-07-29 measurement-first plan, which was written when LB was 1.15 and is
stale in both its numbers and its central claim. Current state: our best LB draw **2.99**,
board top **11.04** (Tufa Labs), podium line **~8.2**. 18 days.

---

## 1. State the target as engineering, not as a score

Per-game score is `min(115, (baseline/actions)^2 * 100)` per completed level, weighted by level
index, capped at `100*k(k+1)/(L(L+1))` (`run_offline_test.py:33-56`). Our cap efficiency is
**81.8%**, i.e. the levels we finish, we finish at ~1.1x baseline pace. **Pace is already
solved. Every remaining point is depth.**

With `L = 183/25 = 7.32` mean levels per public game, and the community-measured
`LB ~ offline x 0.30` (section 2):

| levels/game | levels total | offline mean | implied LB |
|---|---|---|---|
| **1.40 (v4 today)** | **35** | **6.73** | ~2.0 |
| 2.00 | 50 | 9.9 | ~3.0 |
| 2.50 | 63 | 14.4 | ~4.3 |
| 3.43 | **86** | 24.6 | **~7.4** |
| 4.00 | 100 | 32.8 | ~9.9 |

**The target is 86 levels on the public 25, up from 35.** That is 2.45x the levels for 3.7x
the score — the quadratic does the rest. Every proposal gets judged against "how many levels
does this add", never against "does this feel better".

---

## 2. The measurement situation changed, and it is now favourable

Two corrections to standing doctrine, both established 2026-09-12 (see
`data/run_archive/README.md`):

**Offline mean is not anti-correlated with the leaderboard.** Nine self-reported
(public-25 mean -> LB) pairs from discussion 732854 give **r = +0.89**, ratio ~0.30. The old
`r = -0.617` was computed across our own arms, all of which sat inside the noise band on both
axes; correlating noise with noise returns an arbitrary sign. Offline mean is *uninformative
within noise and informative across large differences* — and we are now chasing a 3.7x, which
is squarely in the informative regime.

**We can afford replication.** 23.74 h now, +30 h on 09-19, +30 h on 09-26 = **83.7 GPU-h**.
A 25-game run costs ~2.43 GPU-h. That is **~34 runs**. The project's long-standing complaint
that every arm was underpowered was partly a budgeting illusion: arms were run at n=1 when n=3
was affordable.

### Gate on levels, not on score

`baseline3x_v23` ran one config three times: **33 / 30 / 29 levels**, sd 2.08 = **6.8%
relative**. Tufa report public-25 *mean score* at 1.6002 +/- 0.4475 = **28% relative**. Score is
levels pushed through a variance-amplifying quadratic. So:

* **primary gate: levels completed**, n=2 minimum. SE ~5% relative -> resolves ~12-15% effects.
* **secondary (mechanism): novel actions** = `actions x (1 - dead_rate)`. v4 2,273 vs v5 1,823.
  This is the currency; raw action count is not (`nvfp4_v5` got +23% actions and -43% levels).
* **report** mean score; never gate on it at n=1.
* **never gate on the leaderboard.** +/-0.6 noise, 1 draw/day. Tufa's own best submission scored
  1.30, 1.21 and 0.77. It is an outcome, not an instrument.

### Doctrine

1. One variable per arm, or a designed factorial — never four at once (`nvfp4_v5`, `l5l6_run`).
2. Pre-register: mechanism, predicted direction, predicted effect size, gate, kill criterion.
3. **Minimum effect rule:** do not fund an intervention whose mechanism predicts < ~15% on
   levels. It is unresolvable and historically has been noise.
4. Every arm carries a *mechanism check* independent of outcome (`context_budget.py`,
   `vllm_throughput.py`, `gate_from_events.py`). If the mechanism did not fire, the score is
   not evidence — that is the one thing `nvfp4_v5` got right.

---

## 3. What is closed. Do not reopen without new evidence.

* **Serving / throughput / buying actions.** Seven arms: batching, output-cap, context-window,
  mtp-spec, reasoning-effort, serving-v31, and `nvfp4_v5` (+63% tokens, +23% actions, **-43%
  levels**). Action quantity is not the binding resource.
* **Hand-crafted observation tools.** motion-channel delivered and verified, every gate worse.
  Tufa say the same from the inside: *"hand-crafting specific tools for the model did not help,
  as it seems to hinder the creative abilities of the model."*
* **Non-LLM search.** Our explorer measures **0.151**; `nihilisticneuralnet`'s BFS solver
  advertises **0.46** in its own title. The metric charges `(baseline/actions)^2`, so search
  cannot buy score.
* **NVFP4 serving fit.** 81.8 GiB of weights on a 94.43 GiB card leave 105,202 tokens of KV:
  the model can have 32K context *or* serviceable concurrency, never both.

---

## 4. The intervention queue

Ranked by (predicted levels gain) x (confidence in mechanism) / cost.

### E1 — Budget context with the server's real token count  *(free at runtime)*

`_estimate_tokens` (`tool_agent.py:462-467`) is `len(json.dumps(payload)) // 3`, which pays JSON
escaping and the **base64 image data URI** on every user turn. Measured bias **1.58x (v4)** and
**1.63x (v5)** — the same ratio at two context sizes, so it is multiplicative. The harness
therefore delivers ~62% of the window it intends. vLLM returns exact `prompt_tokens` in `usage`
on every response; `_chat_completion` captures it (`:1333`) and `_accumulate_usage_tokens`
parses it (`:994-1020`) **for metering only**.

Fix: calibrate the estimator against observed `usage.prompt_tokens` with a running ratio.
**Predicted:** surviving history 8 -> ~13 assistant turns at identical token cost.
From the v4/v5 slope (3 -> 8 turns moved 20 -> 35 levels), +60% history -> **+20-30% levels**.
**Mechanism check:** `context_budget.py` surviving turns. **Kill:** turns do not rise.

### E2 — Prefix caching on, context and lanes untouched

Isolates the one thing `nvfp4_v5` confounded. v4 ran `Prefix cache hit rate: 0.0%` with
prefill:decode **14.3** and **45.5% idle turns**. Caching a stable per-game prefix cuts prefill,
which drains the queue, which stops the 60 s turn box expiring before the model answers —
*without touching memory*. **Predicted:** idle-turn rate 45.5% -> ~32%, **+10-20% levels**.
**Mechanism check:** `vllm_throughput.py` prefix-cache hit %. **Kill:** hit rate stays ~0.

### E1 x E2 as a 2x2 factorial — 4 runs, ~10 GPU-h

Both are "free" levers in different subsystems (analyzer vs server), so run them as a designed
2x2 rather than sequentially: main effects at n=2 each, plus the interaction, for the same cost
as four one-at-a-time arms and far more information.

### E3 — Keep the world model across level transitions

`tool_agent.py:1113-1126` wipes six of seven knowledge keys on level change; only
`cross_level_notes` survives. Depth is exactly where the score lives, and consecutive levels
reuse mechanics. **Predicted:** concentrated on games already at k>=1, which is where the
quadratic pays. Run at n=3 on the E1/E2 winner. **Mechanism check:** knowledge block non-empty
across a level boundary in `prompts/*.log`.

### E4 — Base model survey

The **only** lever that has ever produced a step change in this lineage: Qwen3.6-27B-FP8 (1.21)
-> Qwen3.8-27B-FP8 (1.94-2.18) -> Qwen3.8-Flash-Next-NVFP4 (2.18-2.70), with policy byte-identical
throughout. Tufa agree: *"the main driver of improvement came from better base models and
introducing multi-modality."* Survey Kaggle Models for anything stronger that fits 96 GB with
enough KV headroom for 28 lanes at 32K. Free to survey; one run to test.

### E5 — Compaction (stretch, only if E1-E3 land)

Summarise evicted history instead of dropping it. This is ARC Prize's own "Provider Adapter"
class (*"preserves reasoning state and compacts longer conversations so the model can reuse
prior work"*) and the axis of OpenAI's 13.3% -> 38.3%. `history-compaction` failed here once,
but as digest-pinning, not summarisation. Bigger build; do not start it before E1-E3 report.

---

## 5. Schedule

| days | work | GPU |
|---|---|---|
| 1 | Build E1 + E2. Re-baseline v4 config at n=2 to fix the comparison point. | ~5 h |
| 2-4 | E1 x E2 factorial, 4 runs | ~10 h |
| 5-7 | E3 at n=3 on the winner | ~7 h |
| 5-12 | E4 survey (free) + one run if a candidate exists | ~3 h |
| 8-14 | Stack the winners, n=3 confirmation | ~7 h |
| 14-18 | Hold the best config; submit daily | 0 |

~32 h of 83.7 h. The surplus is deliberate: it buys replication, and it leaves room for the one
arm we cannot foresee.

**Submission policy.** The displayed leaderboard score is a *max over draws* and we get one
draw per day — 18 left. With +/-0.6 noise on a true mean, holding the best config and submitting
daily is worth roughly +0.8 on the displayed number versus a single draw. Every team above us
has done this (Tufa: 130 submissions). Submit the current best every day from day 1; never
spend a draw on an unvalidated arm.

---

## 6. Honest assessment

Stacking E1-E3 plausibly moves levels 35 -> 50-60, i.e. offline 10-15, i.e. **LB 3.3-4.5**.
That is roughly rank 30-50 and a decisive beat of our own 2.99 — but it is not the podium.

Reaching 86 levels needs a capability step-change, and in this lineage that has only ever come
from the base model (E4) or from a harness redesign nobody has published — OverfitOracle, at
5.0+ offline: *"a very different approach in the harness + model... We completely redesigned
it."* **P(LB >= 8 by Sep 30) is low — call it under 15%** — and it rests almost entirely on E4
finding a materially better model.

Stating that up front is the point. The plan maximises expected score under the real
constraints rather than optimising for the headline number, and every step leaves a measured,
archived result whether or not it wins. If E4 lands, E1-E3 multiply it rather than being wasted.
