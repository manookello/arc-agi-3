# ARC-AGI-3 — measurement-first plan (2026-07-29)

Current LB: **1.15** (sub 55065523, kernel v5). Public top ~1.86. Tufa reference: 1.64.

## The problem we actually have

We cannot tell whether a change helped. Evidence, from a paired per-game test over the four
25-game offline runs on disk (align by `game_id`, games as the paired unit, bootstrap 90% CI —
same design as Tufa's `inference/tools/significance.py`):

| comparison | offline verdict | LB ground truth |
|---|---|---|
| 1.05 hud -> 0.83 ACTION7 | P(better)=0.98, +1.50/game | 0.83 — known regression |
| 1.05 hud -> 1.05 revert (near-identical) | P(better)=0.99, +1.02/game | no LB change |
| 1.05 revert -> 1.15 batch-cap | P(better)=0.12, -0.88/game | 1.15 — best result |

Wrong three times out of three at the 0.90 bar. Per-game score delta `sd = 3.73`, so one 25x1 run
resolves only ~±1.2 in mean per-game score. Tufa's own single-run noise is ±0.4475. Our whole LB
history (1.00 -> 1.05 -> 0.83 -> 1.15) spans 0.32 — under one standard deviation.

**Root cause of the disagreement**: our offline run is *token*-bound, the LB is *action*-bound.
23 of 25 games in the v5 run ended at 64-67k generated tokens, not at a game outcome. Any change
that shifts tokens-per-action is scored backwards offline. The batch cap raised tokens/action
426 -> 604, so the same token ceiling bought 101 actions/game instead of 153.

Tufa does not have this problem because they give each game room: **their Kaggle default is 16
games / 16 concurrent / 75 min per game**; their research config is 45 min/game, `n_passes: 20`,
concurrency 32 on 2x B200. We run 25 games concurrently in ~2.2h — ~5 min effective each.

## Phase 0 — paired harness (done, free)

`scratchpad/paired.py` already computes this. Productionise it into the repo as
`tools/paired_compare.py`:
- inputs: two `benchmark.json` files
- primary metric **`levels_completed`** (sd 0.73), secondary `final_score` (sd 3.73), tertiary
  **level-ups per 100 actions** (immune to the token box)
- output: mean delta, `P(true_delta > 0)`, bootstrap 90% CI, win/loss/tie
- gate: ship only at `P >= 0.90` on levels_completed

Do not gate on `final_score` alone — the quadratic plus level weighting gives it 5x the relative
variance, which is most of why we keep reading noise as signal.

## Phase 1 — make the offline benchmark measure the right regime (highest value)

Change the offline Save&Run from **25 games x 1 pass, ~5 min each** to **~12 games x 1 pass with
enough per-game budget that games end on a game outcome, not the token wall.** Same wallclock,
same total tokens; each game gets ~2x. Success criterion: the "died at ~66k tokens" signature
disappears from the finish notes.

Verification that this worked: re-run the ACTION7 config under the new shape. If the harness is
valid it must now report ACTION7 as a **regression**. That is a cheap, decisive calibration test
against known ground truth — we already know the answer, so it tests the instrument, not the
change. **Do not trust the new harness until it passes this.**

Note on allocation: reshuffling games->passes inside one run buys nothing statistically
(25x1 gives SE = 0.283*sigma_w, 12x2 gives 0.289*sigma_w — a wash). Precision only comes from
pooling across runs. So spend the budget on *validity* (per-game headroom) first, then on
repeats.

## Phase 2 — accept the real cost of an A/B

With sd_delta = 3.73 and G=25, one paired run gives SE = 0.75. Detecting a +0.5/game effect at
P>=0.90 needs ~4 paired runs (4 baseline + 4 candidate, ~20-24 GPU-h). That is roughly what Tufa
spends (12h Slurm jobs, 20 seeds).

Practical consequence: **stop using the leaderboard as an experiment.** It is ±0.45 noise and
rate-limited. Submit only changes that already cleared the offline gate.

Also port Tufa's `SIMULATE_COMPETITION_ARCADE=true COMPETITION_CLONE_RUNS=110 N_PASSES=1` to catch
submission-Arcade bugs locally instead of via a Kaggle rerun.

## Phase 3 — only then, solver changes

Queued behind a working measurement rig, best-first:

1. **No-op / precondition probe.** The one behavioural discriminator between the 11 zero-level
   games and the 14 scoring ones: 14% of actions do nothing vs 3%, uniform across every action
   type, persistent across the run (17%/13%/11% by thirds vs 2%/5%/2%). ka59's transcript names
   the mechanism at turn 59 of 75: *"clicking on a green square makes it the active one for
   movement"* — a selection/mode precondition it found far too late. Detect a run of no-ops, stop
   issuing actions, force an explicit hunt for the gate. Costs tokens (abundant on the LB) to save
   actions (scarce).
2. **Cut-loss is unproven** — fired on only 2 of 25 games, both at the flat 150 floor (submission
   mode hides baselines). Either tune the constant or drop it; do not assume it contributed to 1.15.
3. **Plan/execution mismatch** — comment names one direction, emitted `action([...])` another.
   6/297 planned-move calls in zero games vs 1/221 in scoring, concentrated in sk48 (4/41). Real
   but small; cheap to fix.

## Ruled out — do not spend time here

Measured across zero-level vs scoring games, all null or backwards:
- overthinking: 611 vs 599 tokens/action
- inspection turns: 25% vs 22% silent — and the two *most* inspection-heavy games (tu93 66%,
  lp85 63%) both scored, so heavy inspection is a winning trait
- tokens/turn: 831 vs 998 — zero games think *less*
- multimodal: confirmed live, model reasons from the image every turn; config matches Tufa's
- ACTION7: executed 0 times, revert holds
- think-to-act ratio >= 0.70: **inverted** post-batch-cap (zero games 0.74, scoring 0.60). Dead
  heuristic.

Note the 11 zero-level games are also objectively harder: mean level-1 human baseline 45 vs 27.
And 4 of them (tr87 1.20x, dc22 1.39x, g50t 1.53x, ft09 1.70x of baseline) simply ran out of
budget — on the LB, which has no time box, they may already do better than the offline log shows.

## Order of work

1. Productionise `paired_compare.py` (free, hours)
2. Reshape the offline benchmark for per-game headroom (1 Kaggle run)
3. Calibrate against ACTION7 ground truth (1 Kaggle run) — gate on this passing
4. Baseline the current v5 config under the new shape (1-2 runs)
5. Implement the no-op/precondition probe, A/B it through the gate
6. Submit only on P >= 0.90
