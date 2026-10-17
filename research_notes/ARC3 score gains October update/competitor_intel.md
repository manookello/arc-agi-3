# What ARC-AGI-3 competitors have revealed about score gains (update, 2026-10-01 to 2026-10-13)

Method note. Everything here was pulled on 2026-10-13, read-only:
- **Leaderboard:** the full public CSV (4,246 teams) came through `kaggle competitions leaderboard -d` at 14:46 UTC.
- **Score history since 2026-10-04:** from the ARC Daily Digest's board API (30-minute snapshots).
- **Forum threads, writeups and notebook listings:** Kaggle's anonymous internal API (`GetTopicListByForumId`, `GetForumTopicById`, `WriteUpsService/GetWriteUpBySlug`, `KernelsService/ListKernels`).
- **Notebook sources:** `kaggle kernels pull`, diffed cell by cell against our pinned copy of Franzen's M2 notebook (`notebooks/milestone2/dfranzen/`).
- **X posts:** read through the fxtwitter JSON mirror.

The earlier baseline is `research_notes/Reaching 70 on ARC3 public games/kaggle_community_knowledge.md` (as of 10-06). This file covers only what is new or changed since then.

Two caveats run through every number below:
- **Single LB draws are weak evidence.** Hundreds of one-shot copies of Franzen's notebook drew mean 25.77, sd 3.93 ([forum 745062](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745062)).
- **A notebook's "best score" is the maximum over every submission of that version.** It is biased upward.

## Q1. Current public leaderboard (top 20) and who moved since 2026-10-01

### Takeaway
The top two pulled far away in the past week. Yi-Chia Chen climbed 48.59 → 67.49 in five daily steps (10-08 to 10-12), and Tufa Labs answered with one jump, 56.52 → 68.91 (10-13). Third place is 45.00, so the gap from #2 to #3 is now 22 points, against 7 on 10-04.

Ranks 3-9 (40-45) are new. They are 4-5 copy-sd above the Franzen-copy mean, which is unlikely to be luck alone. The gold cutoff rose from 33.19 to 37.07 in nine days.

### Cited Findings
**Snapshot 2026-10-13 14:46 UTC** (4,246 teams). Columns: score / submissions / members. History comes from the Digest's board trail, which starts 10-04 18:30 UTC. Sources: [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard) (CLI CSV) and [Digest board API](https://arc.markbarney.net/api/kaggle/arc-prize-2026-arc-agi-3/board).

| # | Team | Score | Subs | Members | Trajectory since 10-04 (date of jump) |
|---|---|---|---|---|---|
| 1 | Tufa Labs | 68.91 | 161 | dlorah, driessmit1, infinitecreativity, jeroencottaar, pressman1, stefano1283 | 55.89 → 56.52 (10-09) → **68.91 (10-13 07:10)** |
| 2 | Yi-Chia Chen (threerabbits) | 67.49 | 30 | solo | 48.59 → 55.77 (10-08) → 59.17 (10-09) → 62.96 (10-10) → **67.49 (10-12)** |
| 3 | mtg | 45.00 | 68 | michaeltgao (solo) | 37.54 → 38.33 (10-05) → 44.32 (10-09) → 45.00 (10-10) |
| 4 | NVARC3 | 43.94 | 36 | cpmpml, darraghdog, eladsarafian, galkaplun, sorokin, yeyinzhu | 37.51 (10-06) → 40.97 (10-09) → 43.94 (10-13) |
| 5 | the last dance 🕺 | 43.64 | 80 | dwellement0baser, fses91, gklambauer, lukasaichberger | 32.82 → 39.30 (10-05) → 42.55 (10-11) → 43.64 (10-12) |
| 6 | Majkel1337 | 42.66 | **16** | solo | 29.61 → 32.97 → 34.59 → 42.66 (10-07) |
| 7 | Son & Mark & Ronen | 41.97 | 77 | markbarney, scizical, sonphamorg | 28.94 → … → 39.24 (10-11) → 41.97 (10-12) |
| 8 | ARC Slayers | 41.19 | 116 | dzjiann, **keithtyser**, mitubant, ngyzly | appeared 10-10 at 31.22 → 41.19 (10-12) |
| 9 | Vineeth Sai Varikuntla | 40.09 | 61 | solo | 28.97 → 34.34 (10-12) → 40.09 (10-13) |
| 10 | 復活の混テキスト | 39.53 | 83 | 8 members incl. tanakaai24 | 30.51 → 38.15 (10-08) → 39.53 (10-12) |
| 11 | dreach.ai (formerly "gng") | 39.11 | 36 | denialguo, jaydenszeto123, snoopydoo | 36.78 → 39.11 (10-06) |
| 12 | 大阪公立大学生AIチーム (formerly "AFF AI CLUB"; Affectify, authors of the D' scheduler) | 38.98 | 42 | shiiin9, taiiiiiichi, ydi102143 | 31.54 → 33.92 (10-09) → 38.98 (10-11) |
| 13 | Nhan Duc Nguyen | 38.84 | 17 | solo | 34.74 → 38.84 (10-09) |
| 14 | artificialagencylab.com (formerly face-of-agi; Csaky) | 38.62 | 51 | cmechevalier, richardcsaky | 37.94 → 38.62 (10-08) |
| 15 | fshindo | 38.20 | 13 | solo | 31.46 → 38.20 (10-10) |
| 16 | SparseTech | 37.98 | 37 | 3 members | 29.33 → 37.98 (10-09) |
| 17 | Md Boktiar Mahbub Murad | 37.12 | 73 | solo | 25.02 → 36.89 (10-11) → 37.12 |
| 18 | _hans | 37.07 | 10 | solo | 28.70 → 37.07 (10-08) |
| 19 | Lord Han Solo | 36.98 | 91 | solo | 36.61 → 36.98 (10-11) |
| 20 | AI_hwlee | 36.54 | 15 | solo | 34.12 → 36.54 (10-08) |
| 26 | Daniel Franzen | 35.86 | 93 | solo | 27.89 → 31.97 (10-11) → 35.86 (10-12) |

- **Distribution** ([CLI CSV](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)): 2 teams ≥ 60, 3 ≥ 45, 9 ≥ 40, 30 ≥ 35, 149 ≥ 32, 462 ≥ 30, 858 ≥ 28.
- **Provisional medal cutoffs** ([Digest board API](https://arc.markbarney.net/api/kaggle/arc-prize-2026-arc-agi-3/board)):
  - 10-04: gold 33.19, silver 29.37, bronze 27.28.
  - 10-13: gold 37.07, silver 31.53, bronze 30.18.
- **ARC Prize on X (10-09):** "New ARC Prize 2026 - ARC-AGI-3 High Score — 59.17% by Yi-Chia Chen — They have taken the lead over @tufalabs". — [x.com/arcprize](https://x.com/arcprize/status/2108577347192676612)
- **Tufa Labs on X (10-09):** "This is just a temporary setback. We remain dedicated to crushing all our competitors with overwhelming resources and compute." The Digest calls it banter. — [x.com/tufalabs](https://x.com/tufalabs/status/2108463895128269084); [Digest 10-10 evening](https://arc.markbarney.net/news/2026-10-10-evening-arc-3)
- **Digest edition summaries:**
  - Tufa "reclaimed first place… 56.52 to 68.91 (overnight)". — [Digest 10-13 morning](https://arc.markbarney.net/news/2026-10-13-morning-arc-3)
  - keithtyser rose 32.74 → 37.22 (10-10) before joining ARC Slayers. ARC Slayers then went 218th → 7th, +9.97 to 41.19 (10-12). — [Digest 10-10 evening](https://arc.markbarney.net/news/2026-10-10-evening-arc-3); [Digest news index](https://arc.markbarney.net/news)
- **Keith Tyser quote:** the Digest's 10-10 special edition quotes him: "I think I've finally found the secret sauce, and it seems to work for both ARC 2 and 3." He gives no method. I could not find the primary post; a web search returned nothing. — [ARC Daily Digest](https://arc.markbarney.net/news)
- **No disclosures:** the Digest gives no method for any gain by Yi-Chia Chen, mtg, NVARC3, the last dance, Son & Mark & Ronen or ARC Slayers. — [Digest news index](https://arc.markbarney.net/news)
- **Other people's resubmissions of Franzen's version 1** are credited to his notebook page. The page shows 31.47 and later 34.30, while his own LB row stayed 27.89 until 10-11. — [forum 746010](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/746010); [Franzen notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution)

### Inferences
- **The top two are not noise.** Yi-Chia's 19-point rise came in five steps on consecutive submission days (+7.2, +3.4, +3.8, +4.5). Tufa's came as one +12.4 jump. Draw noise of sd ~4 cannot produce either. Successive improved models or configurations explain both better than lucky draws.
- **Ranks 3-9 (40-45) are probably real mean shifts, but their size is unknown.** A rough check, assuming the copy distribution holds (normal, sd 3.93):
  - P(one Franzen-copy draw ≥ 40) ≈ 0.02%.
  - For a config with mean ~29.4 (the level of the better Franzen forks, per our memory), P(one draw ≥ 40) ≈ 0.35%.
  - Over 50-100 submissions, P(team-best ≥ 40) ≈ 15-30%. So high-submission teams in the 40-42 band could be partly luck.
  - Majkel1337 reached 42.66 in 16 submissions, which is harder to explain by luck.
  - The gold band (36-38) is reachable by best-of-many draws of a ~29-mean config.
  - Shehab Anwer argues the noise scales with the score ([forum 745062](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745062)). If so, sd at 40 is larger than 3.93, which weakens all of these bounds.
- **On the public LB at ~0.55-0.6× of public-25 score, Tufa and Yi-Chia's 67-69 is very far ahead.** Implied public-25 performance is beyond 100 by that ratio, so the ratio does not hold at their depth. Their hidden-set capability is qualitatively beyond the public Franzen stack (our best 4-pass is 52.86 on the public 25).

### Gaps
- No primary source for any method behind the 10-07 to 10-13 jumps (see Q3).
- The Digest trail starts 10-04 18:30 UTC. Moves on 10-01 to 10-03 come only from the earlier note (Tufa 55.89 and Yi-Chia 48.59 were already in place by 10-04).
- Some trail "from" values reflect team merges or renames (gng → dreach.ai, face-of-agi → artificialagencylab.com, AFF AI CLUB → 大阪公立大学生AIチーム, keithtyser → ARC Slayers). Treat per-team deltas as approximate.

## Q2. Public notebooks scoring ≥ 28: what changed relative to Franzen's M2 notebook, and do authors credit prompt, harness or luck?

### Takeaway
Every public notebook at ≥ 28 is Franzen's M2 notebook, either byte-identical in its scored path or with a small add-on. The top of the Code tab (33.22, 32.38) is held by **unchanged copies**. The only named algorithmic change with any evidence is the **D' slot-priority formula**, from the Affectify / Osaka team, now #12 on the LB. Its draws (29.15-31.54 across five notebooks) sit inside the copy distribution. Its authors say plainly that one submission cannot show the size of the gain.

Several careful authors (Arin, Shehab Anwer, AlekseiProvorov, prvsiyan) explicitly attribute score differences to draw variance. **Nobody has published a notebook-level gain above noise since Franzen's.**

### Cited Findings
**Pure or near-pure copies at the top of the Code tab** (Kaggle `bestPublicScore`, pulled 10-13 via [KernelsService](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/code)). Franzen's own page shows 34.30.
- [jingshuifu/arc3-m2-solution](https://www.kaggle.com/code/jingshuifu/arc3-m2-solution) **33.22**: the diff against Franzen is +9/−4 lines, all in Save & Run demo settings (n_passes, 10-min demo cap).
  - Its v2 only adds `ARC3_PRIORITY_TAIL_LOOKUP='1'` ("enable empirical 80k tail table") and scored **28.00**. — [jingshuifu/arc3-m2-solution-v2](https://www.kaggle.com/code/jingshuifu/arc3-m2-solution-v2)
- [greenalgeria/arc-agi-3-milestone-green-02](https://www.kaggle.com/code/greenalgeria/arc-agi-3-milestone-green-02) **32.38**: markdown removed and demo settings changed. Scored path identical.
- Other copies: [zhangyues0000 fork](https://www.kaggle.com/code/zhangyues0000/arc-agi-3-m2-franzen-fork) 31.76 (11,007 lines, the same count as Franzen's); [jinhaozhu2](https://www.kaggle.com/code/jinhaozhu2/arc-agi-3-milestone-2-solution) 31.40 (+7 lines); [sigeward](https://www.kaggle.com/code/sigeward/arc-agi-3-milestone-2-solution) 31.27.
- **"An unchanged copy of the open notebook scored 31.73"** (AlekseiProvorov's own handbook notebook, whose scored cells are Franzen's). — [leoprovorov handbook](https://www.kaggle.com/code/leoprovorov/fable-astra-play-arc-3-handbook-harness)

**Identical-code redraws reported since 10-01**
- Arin: the same immutable version drew **27.80, then 21.01**. "The 6.79-point leaderboard difference is real, but n = 2 is not a variance estimate." — [skarin audit](https://www.kaggle.com/code/skarin/arc-agi-3-27-80-lb-100-trajectory-audit)
- prvsiyan: Franzen v1 unchanged drew **27.83**. — [prvsiyan notebook](https://www.kaggle.com/code/prvsiyan/arc-agi-3-stock-taaf-action7-shadow)
- shiiin9: an unchanged resubmission drew **27.62**. — [Affectify D'](https://www.kaggle.com/code/shiiin9/affectify-arc-31-54-in-a-single-sub)
- xz: "tried the notebook 4 times and it scored consistently 27-28". — [forum 746010](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/746010)
- mikelou1 (10-11, now #30 at 35.42): his resubmissions vary "usually ±1 only". He gives no n. — [forum 748193](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748193)
- Shehab Anwer (10-10):
  - Eight draws of his Flash-Next Duck variants: mean 3.07, sd 0.35 (CV 11%), against 15% for the copies. "the noise seems to scale with the score".
  - Over 5 versions, save-run score vs LB: Pearson r = −0.32.
  - LB on 10-10: rank 100 = 32.1, rank 300 = 30.3, rank 500 = 29.0.

  — [forum 745062](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745062)

**D' slot priority (Affectify, Osaka Metropolitan University team; the one named scheduler change)**
- Change 1, the formula: priority = A·M·C + B·φ.
  - A = (1 + 0.5(ℓ−1))·norm(N)·(300/(300+a))^2.5
  - M = clip((30,000/p)^0.4, 0.25, 4), where p = mean tokens per cleared level
  - C = 0.1·max(0.1, 1−a/115) + 0.9·max(0.1, 1−t/T), with T = 225,000·clip(p/30,000, 0.5, 2)^0.5
  - B = 16/14/10/0 for ≥3/2/1/0 levels remaining
  - φ = Franzen's tail fade, 1 → 0 over the last 40% of the run
- Change 2: "Unstarted games no longer jump the queue." They are priced by the same formula.
- Evidence and attribution, quoted: "31.54 (one submission)… One submission of D' is not enough to say by how much it is better." Also: "How we arrived at this formula and its coefficients is something we are keeping to ourselves for now." — [shiiin9/affectify-arc-31-54-in-a-single-sub](https://www.kaggle.com/code/shiiin9/affectify-arc-31-54-in-a-single-sub)
- Their own simulation estimate, as quoted in a port: "+1.5 over unchanged dfranzen". The embedded module's comments say D' was found by simulation on their run data (`data/datarun/refine-fine`, 10-03). — [amatlas/dfranzen-fork-d-prime](https://www.kaggle.com/code/amatlas/dfranzen-fork-d-prime) (30.82)
- Other D' ports (best per notebook):
  - [yukailiu](https://www.kaggle.com/code/yukailiu/arc-agi-3-champion-solution) 30.80.
  - [ouyangruize](https://www.kaggle.com/code/ouyangruize/arc-agi-3-milestone-2-solution) 30.74 ("D' baseline (Version 2)… our 2026-10-12 submission"). It adds an animation-aware no-op guard, not yet scored.
  - [lwq255 dprime guarded](https://www.kaggle.com/code/lwq255/arc3-dprime-guarded) 29.15.
- The same team's earlier "Duck plus ours" scheduler was "a lottery on top of the Duck harness" (5.75). — [shiiin9 notebook](https://www.kaggle.com/code/shiiin9/affectify-arc-31-54-in-a-single-sub)

**Other add-ons in ≥ 28 notebooks.** Each is one draw, and the scored version is often not the current one.
| Notebook (best) | Change vs Franzen | Author's own attribution |
|---|---|---|
| [heliosli](https://www.kaggle.com/code/heliosli/try-merging-it-you-might-get-lucky-and-win-gold) 32.60 | V3: "observation-based transition checks, short discriminating probes, measured fatal-frame edge strips, bounded read-only animation history". V2's model-written scratch memory was removed. | The title itself: "Try merging it—you might get lucky" |
| [sujanmajhisuzan "Apex Transcendent Agent v29"](https://www.kaggle.com/code/sujanmajhisuzan/arc-agi-3-m2-top-submission) 31.93 | +2,811 lines: DF-WM world-model simulator (`SimFrame`, BFS `search`, `act_checked`), "Apex Deep-Level Persistence Priority" scheduler, retry/timeouts, guards | No ablation; marketing title |
| [vladimiryakunin DF-WM](https://www.kaggle.com/code/vladimiryakunin/df-wm) 29.30 | Executable world-model simulator plus persistent functions | No ablation |
| [ashwanidhukra win-v2](https://www.kaggle.com/code/ashwanidhukra/arc-agi3-win-v2) 29.13 | "PRO-LONG-style programmatic memory": a JSONL action log plus `search_memory()`, and an edge-triggered hint after K=15 inert actions ("Do not repeat the same plan. Try a different probe.") | Hypotheses; no A/B |
| [kozykappa audited](https://www.kaggle.com/code/kozykappa/arc-agi-3-flashnext-duck-audited-submission) 28.39 | A recovery prompt only after ≥65k tokens and ≥45 actions on one level (at most twice, 85k cooldown), plus a fatal-step text diff | "These are hypotheses to test, not proven leaderboard gains" |
| [bang1850 Sovereign Agent](https://www.kaggle.com/code/bang1850/arc-prize-2026-sovereign-agent) 29.08 | D' priority plus "hyper-resilience" in the customization cell | None |
| [desihnurseha kinetic v8](https://www.kaggle.com/code/desihnurseha/kinetic-learning-by-playing-v8) 29.68 | A "heuristic experience engine (catalog of 19 game mechanics)", i.e. public-game priors | None |

**AlekseiProvorov's "Fable layer" (the most rigorous new harness study; 10-07)**
- Mechanisms, all computed by the harness and never written by the model:
  - indicator notes (small far-from-action patch changes) after 15k tokens on a level;
  - a pinned level log (per-key effects, UNDO count, step budget, five protocol lines) after 30k tokens, refreshed every 40k and restored to the head after trims;
  - a step-budget alert.

  The system prompt is untouched.
- **Measured:**
  - A model-written journal that *replaced* history cleared **23 levels against 46** for the unchanged harness on the same 15 hard games. It also caused "27 pauses longer than 4 minutes, 30% of all game minutes" because a history replace counted as an eviction and released the server seat.
  - Lost indicator marks vs tokens on sk48 L1: ρ = 0.93 (n = 10 copies, observational).
- Rules he draws: "Add facts, not advice"; "Never remove history"; "Touch only levels that drag on."
- Scores: F001 drew 25.98 and F002 18.95 (single draws). The page does not say which layer settings each used.

— [handbook notebook](https://www.kaggle.com/code/leoprovorov/fable-astra-play-arc-3-handbook-harness); [F001](https://www.kaggle.com/code/leoprovorov/f001-fable-layer-notebook); [F002](https://www.kaggle.com/code/leoprovorov/f002-fable-layer-notebook)

**Token elasticity (same handbook, using 13 points printed by the Sovereign Agent notebook on the public 25)**
- Below ~60-70k generated tokens per game, "one more percent of tokens buys 1.5 to 1.7 percent more score". Near the real budget (~181k tokens/game, his estimate: 626 tok/s × 31,800 s ÷ 110) the elasticity is 0.27 and 0.24.
- His conclusion: "A harness change that adds text to every request pays for itself only if it beats the flat part of this curve." — [handbook notebook](https://www.kaggle.com/code/leoprovorov/fable-astra-play-arc-3-handbook-harness)

**Arin's audit of Franzen's own v3 4-pass artifact (100 trajectories, one 8h11m job, 17.50M tokens)**
- Mean 46.49; 417/732 levels; 33/100 full wins but only 23/100 perfect scores.
- "50.88 points from incomplete levels and 2.63 from action inefficiency."
- Six weak games: 27/196 levels, zero wins in 24 trajectories, ~3.12M tokens. "sk48 never clears level 1; bp35 and lf52 each stop after one completed level in every replicate."
- Per-game swings: m0r0 0 → 100 and tn36 3.57 → 100 across replicates, while replicate means span only 1.87.

— [skarin audit](https://www.kaggle.com/code/skarin/arc-agi-3-27-80-lb-100-trajectory-audit)

**Environment changes since 10-01 that affect forks**
- On 10-01 the default Kaggle image moved to Python 3.13 (Ubuntu 24.04). Pennyroyal/SGLang wheelhouses are cp312.
- The question of which image a scored run uses has had no official answer as of 10-13. A community reply says scored runs use the version's pinned image, which is unverified. One team reports "Pin to original environment" still gave Python 3.13.15 interactively. — [forum 745654](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745654)
- kozykappa's notebook works around this by using a Python 3.12 interpreter only for the SGLang server env. — [kozykappa notebook](https://www.kaggle.com/code/kozykappa/arc-agi-3-flashnext-duck-audited-submission)
- Queues and stalls:
  - Long queues of 6-17 h on 10-05 to 10-08. — [forum 745951](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745951)
  - Submissions stuck "Notebook Running" ~3 days from 10-10, blocking new submissions. — [forum 748173](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748173)
  - Runs that ended after 2-4 h on 10-01 and 10-02, tied to a Kaggle outage. — [forum 744995](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744995)
- Lord Han Solo's M2 notebook (404 from 10-02 per our records) is listed again, at 23.84. — [lordhansolo notebook](https://www.kaggle.com/code/lordhansolo/built-on-tufa-labs-duck-harness-milestone-2)

### Inferences
- The public Code tab holds no recipe that explains the 40-69 band. Everything public is Franzen plus small changes, scoring inside his copy distribution. The 36-45 teams are not publishing. I checked about 20 top-team accounts (tanakaai24, majkel1337, michaeltgao, vineethsaivs, niyanng, ffsscf, keithtyser, markbarney, sonphamorg, threerabbits, jeroencottaar, cpmpml, richardcsaky, lordhansolo, mbmmurad and others); none has a public notebook run after 10-01 ([kaggle kernels list](https://www.kaggle.com/code)).
- **D' is the one shared idea with the same mechanism as our winning lever:** allocation by expected score per token, which our schedidx also does. Its pooled public draws (~30.6 over 5 notebooks, best-of and selection-biased) cannot be separated from copies (pure copies drew 31-33 in the same window). It is a candidate for a replay test, not an adoption. The Affectify team's own LB climb to 38.98 does not isolate D', because their later changes are private.
- **Executable world models / simulators** (DF-WM, Apex, heliosli V3) keep appearing in public forks with no ablation. This matches the earlier evidence (Makarov, Franzen's disabled world model) that they do not pay with this model.

### Gaps
- `bestPublicScore` cannot be tied to a specific version of a notebook with several versions (heliosli, sujanmajhisuzan, ashwanidhukra). The diffs above are of the *current* version.
- No public notebook reports a multi-pass public-25 comparison of D' against Franzen.

## Q3. Have Tufa Labs, Yi-Chia Chen or other top-10 teams published anything? Post-training vs prompting vs harness?

### Takeaway
No top-10 team has published a method since 10-01, and NVARC3 explicitly refuses until the end. The circumstantial evidence for **post-training plus serving work at the top two** got stronger:
- **Yi-Chia Chen (now confirmed as the Kaggle user threerabbits)** built agentic-RL infrastructure for a 120B MoE: GRPO with attention-only LoRA on frozen 4-bit MoE weights, on-policy distillation, and DFlash speculative decoding. On 08-28 to 08-30 she pushed Qwen3.8-Flash-Next (QSA / GDN + MTP) SGLang kernel fixes, benchmarked on B200.
- **Tufa** forked a full RL post-training stack on 09-09 and publicly invokes "overwhelming resources and compute".

None of this is a confirmed statement of method.

### Cited Findings
**Yi-Chia Chen**
- **Identity:** in her AIMO3 write-up, the Kaggle author "Yi-Chia Chen" is addressed as @threerabbits. She links Agent-Factory-3 (github.com/ycchen-tw), the HF blog (huggingface.co/blog/ycchen), and the CrystalMath dataset. Her Kaggle profile lists the same AIMO notebooks. This resolves the earlier open question about whether HF `ycchen` is the Kaggle competitor. — [AIMO3 forum 699126](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/699126); [kaggle.com/threerabbits](https://www.kaggle.com/threerabbits)
- **Agent-Factory-3 (05-12):** "a single-node agentic RL framework for GPT-OSS". It integrates "MXFP4 MoE backward, attention LoRA, Pipeline RL, DDIS / staleness filtering, MoE routing replay, DFlash rollout acceleration…" and runs on 4×H100.
  - She states a goal of "training configurations with lower GPU requirements, such as single H100 or RTX 6000 Pro-class setups".
  - Result: agentic RLVR on CrystalMath raised the held-out average from 55.0 to 66.1.

  — [forum 699126](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/699126)
- **Same thread, on technique:**
  - "I only trained attention-side LoRA while keeping the MXFP4 MoE weights frozen… I did not need to handle re-quantization after training."
  - DFlash gave ">30% end-to-end speedup" in RL rollouts and was used in her final submission.
  - Compute came from "National Taiwan University and Waseda University" plus "a few thousand USD of my own budget".

  — [forum 699126](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/699126)
- **AIMO Proof Pilot write-up (06-28):** OLMo 3.1 32B → tokenizer transplant → attention sink → SFT → "offline full-vocab soft distillation" → "agentic on-policy distillation (OPD)" → GPTQ W4A8 plus a DFlash draft on a single GPU. The same model plays "prover, verifier, refiner, and selector". — [forum 715176](https://www.kaggle.com/competitions/ai-mathematical-olympiad-proof-pilot/discussion/715176)
- **Flash-Next serving work, 08-30** (her fork of SGLang):
  - Branch `fix/qsa-compact-page-tail`: an uninitialized partial-page tail in the QSA (Qwen sparse attention) paged sparse-decode scratch let "a NaN byte pattern… poison the whole row's output". The fix zero-fills the tail. It is on the trtllm-gen path; a separate upstream commit of 08-28 routes "exact SM120 to FlashInfer sparse decode".
  - Branch `perf/gdn-sparse-track-scatter`: bounds the CTA count of the GDN/Mamba state commit after MTP verify: "At the Qwen3-Next / Qwen3.8 GDN shape that launch is ~221k CTAs… all-invalid 116.80 → 13.75 us (8.50x)" "On B200".

  — [ycchen-tw/sglang fix/qsa-compact-page-tail](https://github.com/ycchen-tw/sglang/commits/fix/qsa-compact-page-tail); [ycchen-tw/sglang perf/gdn-sparse-track-scatter](https://github.com/ycchen-tw/sglang/commits/perf/gdn-sparse-track-scatter)
- **Disclosure:** none. On 09-29 she said "Given the complexity of the process, I've decided not to open-source my solution for the second milestone". On 10-01 she wrote "I regret it so much 🫠". Tong Hui Kang guessed "a significantly better finetuned model". Tong is speculating, not reporting. — [forum 744545](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744545)
- **Others' speculation (10-12):** Tanaka Ai24 (a top-10 team member) says she "might have access to most computing resources, definitely more than NVARC (maybe even more than Tufa)". This is speculation. — [forum 748359](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748359)
- **Rumor, not evidence:** Scott Le Grand reports that Opus 5.5 asserted unprompted that "Yi-Chia Chen's approach is based on distilling into a smaller model" and "NVARC3… has a private model trained to solve arc-agi-3", then "retracted it 100%" when challenged. — [forum 748359](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748359)

**Tufa Labs**
- No research post since 07-18 (Orbit Wars RL) and no ARC post since the 07-01 Duck write-up. — [tufalabs.ai/research](https://tufalabs.ai/research/)
- GitHub: RL post-training and serving forks (miles, slime, verl, vllm, sglang, transformers, transformer-engine, flash-attention, flashinfer) date to 09-03 / 09-09; miles was last updated 09-23. The only October activity is an unrelated NeurIPS repo (`context-answer-metamodels`, 10-11). `duck-harness` has had no commits since 07-01. — [GitHub Tufalabs repositories](https://github.com/orgs/Tufalabs/repositories)
- X (10-09): "overwhelming resources and compute" (see Q1). Earlier stance: no M2 release; "We still plan to release our final solution when the competition ends." — [x.com/tufalabs](https://x.com/tufalabs/status/2108463895128269084); [forum 742801](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801)

**Other top-10 teams**
- NVARC3: CPMP (10-06): "I can't disclose anything about what we do before end of competition." CPMP (10-10, on teams that skipped M2): "I know one who did is not regretting having not shared for 2nd milestone prize..." — [forum 746010](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/746010); [forum 744545](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744545)
- ARC Slayers (keithtyser): "secret sauce… works for both ARC 2 and 3" (Digest quote; no method; see Q1). keithtyser's blog has an Oct 3 post, "Three Simulation Competitions and Three PPO Mistakes", whose body I could not read; and a Jul 28 post, "My 192 GB Blackwell AI Workstation". — [keithtyser.com](https://keithtyser.com/)
- Mark Barney / Son Pham (Son & Mark & Ronen, #7) run the ARC Daily Digest, which reports no method for their own team. — [forum 748591](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748591); [Digest](https://arc.markbarney.net/news)
- artificialagencylab.com (Csaky): the site lists only the M1/M2 8th places ("final score of 20"); nothing since. — [artificialagencylab.com](https://artificialagencylab.com/)
- **Lord Han Solo's write-up (posted 10-01, edited 10-11; new to us; he is now #19 at 36.98):**
  - "The key observation was that the score follows the number of turns each game gets. Most of my work therefore went into serving more tokens per game within the fixed time budget."
  - Throughput steps: (1) "more KV room per game" (compact checkpoint, FP8 KV, memory off the GPU); (2) "prefix caching that survives the tool gap" (recurrent-state patches); (3) a longer context, so fewer truncations and fewer cold prefills; (4) higher concurrency, with yield seconds scaled up to match; (5) "no idle engine between turns" (game state kept in memory, not on disk); (6) SM120 small-batch GEMM kernels, a small gain.
  - Harness changes, which he says he "cannot confirm… improved the score": `save_module` with regression tests replayed against frozen observations; a richer action feedback; animation frames with blink/tween/path classification; a queryable `game_overs` list plus a per-action `plan`; a strategy audit on stalled levels; history bounded by tokens rather than turns.
  - Lesson: "Read low-variance metrics first. Turns per game and generated tokens per turn show whether a change moved the machine. The score alone mostly shows the dice."

  — [Lord Han Solo write-up](https://www.kaggle.com/writeups/lordhansolo/arc-agi-3-milestone-2)
- **Trainability of Flash-Next (10-12/13, new):**
  - 上原 歩夢: SFT and RL on Flash-Next were "unstable" because of the MoE. "QLoRA 4-bit + FSDP2 + PLE CPU Offload… can help you finetune Qwen3.8-Flash-Next in 2*96G GPU". Training 3.8-27B "works well although scores grows slowly".
  - AAAAAtjc: "I can, but I did not gain any performance".

  — [forum 748593](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748593)

### Inferences
- **The best explanation for Yi-Chia's staircase (+19 in 5 days)** is iterative model training (RL, on-policy distillation, or SFT). Her whole public toolkit does exactly that on a frozen-quantized MoE (attention-only LoRA), which avoids the quantized-MoE training wall others hit. Her August Flash-Next SGLang patches, benchmarked on B200, show she runs this model at datacenter scale, which is what RL rollouts need.
- **Her speculative decoding is a second candidate lever (inference).** She used DFlash on GPT-OSS in AIMO3 and reports >30% speedups. A DFlash-style draft for Flash-Next would raise tokens per game. We could not verify whether a Flash-Next DFlash draft exists. Our own measurements say the last 5-10% of tokens buys ~0.2-0.5 score, so a throughput lever alone would not explain +19.
- **Tufa's single +12.4 jump** fits a new checkpoint plus harness release more than a tuning step. Its timing, four days after being overtaken, fits a team with models in the pipeline.
- **A fine-grained hint:** the QSA fix concerns a NaN-poisoning bug in Flash-Next sparse decode. It is on the trtllm-gen path, not SM120's FlashInfer route. Whether Pennyroyal (our serving fork) has an analogous uninitialized-tail issue is unknown and worth a five-minute check, nothing more.

### Gaps
- No primary statement from Tufa, Yi-Chia Chen, mtg, NVARC3, the last dance, Majkel1337, ARC Slayers or Son & Mark & Ronen about model, training or harness since 10-01.
- The HF Agent-Factory-3 blog and keithtyser's 10-03 PPO post were not read in full.
- Whether a public DFlash draft for Qwen3.8-Flash-Next exists was not checked.

## Q4. Forum threads on prompt engineering for ARC-AGI-3 agents: what worked or failed, with numbers

### Takeaway
Few new prompt experiments were posted after 10-01; the forum has gone quiet as teams stop sharing. The new evidence repeats one pattern: **advice and replaced or condensed history hurt; corrections of misleading text help the model use what it is given, but no score effect is visible; facts are added only on stuck levels.**

The strongest new number is a matched comparison: a model-written journal that replaced history cleared 23 vs 46 levels on 15 hard games. The pre-10-01 numbers (rellik13, gedouluhui, Makarov) remain the best-quantified results; the earlier note has them.

### Cited Findings
**New since 10-01**
- **Lexicon view (Shehab Anwer, 10-06 to 10-09):** an object/sprite "legend + placements" board view.
  - Accuracy: world size recovered on 93% of screens; fragmentation 31% → 16%; 96% of names map to one designer sprite; 3.4× shorter than ASCII.
  - **v1 usage: "the model read the view in 0 of 1,130 tool calls"**, because the prompt says three times that a frame exposes "only" five fields.
  - v2 corrected those lines and added a "when to look" line plus a new-board cue. Usage rose to 22% of calls (sheetu base) and 12% (dfranzen base).
  - Results: Franzen base + lexicon drew **24.95** (one draw). A matched 10-game, 25-min save run gave 42 vs 40 levels, 94.3% vs 94.2% cache hits, and 602 vs 616 tok/s. "no score effect is visible."
  - Diagnosis: on cleared levels the agent used a median 0.71× human moves, "Yet 62% of all its moves went into the one level per run it never understood."

  — [forum 746295](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/746295)
- **Fable layer (AlekseiProvorov, 10-07):**
  - Journal replacing history: **23 vs 46 levels**, same 15 hard games.
  - His design rules: "Add facts, not advice", "Never remove history", and intervene only after 15k/30k tokens on a level.
  - The layer's own LB draws were 25.98 and 18.95 (n = 1 each).

  — [handbook](https://www.kaggle.com/code/leoprovorov/fable-astra-play-arc-3-handbook-harness)
- **Recovery prompts gated by tokens on a level** (kozykappa: ≥65k tokens and ≥45 actions, at most twice) and **no-progress hints** (ashwanidhukra: after 15 inert actions, one turn only). Both are framed as untested; best draws 28.39 and 29.13. — [kozykappa](https://www.kaggle.com/code/kozykappa/arc-agi-3-flashnext-duck-audited-submission); [ashwanidhukra](https://www.kaggle.com/code/ashwanidhukra/arc-agi3-win-v2)
- **rellik13's Kaggle write-up (10-04, edited 10-05)** restates the M2 lessons with the progression table: Flash-Next 3.81; SGLang 6.42; context 7.14; solved-level memory 9.96 (+2.8); Wang's harness 13.40; transcript-driven fixes 14.49; FP8 KV + longer history 22.53.
  - "Adding text to every prompt dropped the score from 6.42 to 4.16; a level-start advice block later dropped it from 13.40 to 9.98."
  - Also failed: per-action "what changed" notes, fresh-context restarts, temperature 1.0, an assumptions ledger ("the agent never used it"), higher-res images, Swift 1.5, and a 27B LoRA.

  — [rellik13 Kaggle write-up](https://www.kaggle.com/writeups/sirikilohit/arc-prize-2026-arc-agi-3-3-milestone-2)
- **Lord Han Solo:** a "strategy audit" prompt on stalled levels ("separate observed facts from assumptions and run one discriminating experiment"). He cannot confirm it helped. — [Lord Han Solo write-up](https://www.kaggle.com/writeups/lordhansolo/arc-agi-3-milestone-2)
- **Engine facts relevant to prompts (10-11):** fses91 (the last dance) says "You can assume, that the grid is always 64x64 and actions should stay the same" for hidden games. — [forum 748277](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/748277)

**Pre-10-01 threads that remain the reference** (summarized in the earlier note, re-verified as unchanged since):
- [743723 Makarov](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723) (consensus, a discipline block, hi-res images and an executable world model all ≤ baseline).
- [743060 gedouluhui](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743060) (the true scoring rule in the prompt: +28% on hidden, 1.12 → 1.43; T = 0.3 and an archetype playbook hurt).
- [742477](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742477) (ACTION7 renamed UNDO).

### Inferences
- **The practical rule across all sources:** text must be **evidence** (computed facts about this game), injected **only on long-stalled levels**, and must **never displace history or break the prefix cache.** Generic advice is net-negative at ~180k tokens per game, where the token elasticity is ~0.25.
- **Correcting misleading prompt lines matters more than adding tools.** The lexicon jump from 0/1,130 to 12-22% use came purely from removing "only five fields" wording. That is the same mechanism as rellik13's UNDO, "Level restarted" and timer-bar fixes.

### Gaps
- No new forum thread since 10-01 reports a multi-run, equal-token prompt ablation on the Franzen stack.
- The top teams have said nothing about prompting.

## Q5. ARC Prize Foundation posts (Sept-Oct 2026) on what top ARC-AGI-3 approaches do

### Takeaway
The Foundation has published no Milestone-2 results post and no analysis of Kaggle approaches. Its blog's only post since July is the GPT-6 Astra analysis (09-03). Its October output is X posts: the 10-09 high-score announcement, a Research Summit keynote, and Mike Knoop's 10-12 remark that "the model swallows the harness… Same thing happening with ARC-AGI-3".

Academic harness papers released in this window (Schema, Memento 3) report ~100 RHAE on the public 25 with **frontier** models, using executable-program world models checked by exact replay. That design has not worked with Qwen3.8-Flash-Next on Kaggle.

### Cited Findings
- **arcprize.org blog:** the newest post is 09.03.26, "OpenAI's GPT-6 Astra on ARC-AGI-3". Before it: 07.06.26 "ARC-AGI-3 Milestone Prize #1". There is no Milestone 2 post. — [arcprize.org/blog](https://arcprize.org/blog)
- **ARC Prize X, 10-09:** the 59.17% high-score post (Q1). **Same day:** "Announcing ARC Prize Research Summit 2026 Keynote Speaker — Stephen Wolfram". Greg Kamradt: "Very excited to have Stephen join us at ARC Prize Summit in 2 weeks". — [x.com/arcprize](https://x.com/arcprize/status/2108577347192676612); [x.com/GregKamradt](https://x.com/GregKamradt/status/2108576380397162576)
- **Mike Knoop (ARC Prize co-founder), 10-12:** "Same thing happening with ARC-AGI-3", quoting Pedro Domingos: "That didn't take long: the model swallows the harness." Domingos links arXiv 2609.35738 (Harness Learning). Knoop does not say whether he means Kaggle teams or frontier labs. — [x.com/mikeknoop](https://x.com/mikeknoop/status/2109493530465059261)
- **Harness Learning (arXiv 2609.35738, 09-28; Zanette et al.):** a proposer model is RL-trained to revise a solver's harness from execution feedback. It covers reasoning and multi-hop QA only, with no ARC results. — [arXiv 2609.35738](https://arxiv.org/abs/2609.35738)
- **Schema (arXiv 2609.39140, 09-30; code released 10-06):** "a persistent program workspace" plus interfaces to check programs against interaction history, plan within them, and execute with step-by-step verification. ARC-AGI-3 RHAE goes from 58.7% to 99.2% "with the same base model". The base model is not named in the abstract; the July thread names Opus 4.8 + Fable 5 and GPT-5.6 Sol. The abstract gives no ablation numbers. — [arXiv 2609.39140](https://arxiv.org/abs/2609.39140); [x.com/guanningzeng](https://x.com/guanningzeng/status/2109719501587570957)
- **Memento 3 (arXiv 2610.11794, 10-08; Zhao, Yu, He, Fang, Tutunov, Bou-Ammar, Luo, Wang):** a frozen LLM keeps a natural-language rulebook, compiles it into executable code for prediction and planning, and accepts updates only if the code reproduces observed transitions.
  - Reported: it "clears every level of all 25 public games", mean RHAE 100.0, at 44% of the human action count.
  - A secondary source says the model is a frozen Claude Opus 5, from UCL and Huawei Noah's Ark. Public set only.

  — [arXiv 2610.11794](https://arxiv.org/abs/2610.11794); [x.com/OCEANVIN10](https://x.com/OCEANVIN10/status/2108936146071777498)
- **Kaggle-side counter-evidence:** with Qwen-class models, executable world models were "largely ignored", and simulators rarely beat a "nothing changes" predictor (Makarov, 09-26). Franzen got his largest gain in that area by disabling the structured world model (M2 write-up). — [forum 743723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723); [Franzen write-up](https://www.kaggle.com/writeups/dfranzen/arc-agi-3-milestone-2)

### Inferences
- Knoop's remark is the only Foundation-side hint about where gains come from. It points at models that internalize harness behavior through training, which fits the Q3 picture of the top two. It is ambiguous whether he meant Kaggle teams.
- The frontier papers show the ceiling is reachable with replay-verified program world models, but only with frontier models. On our stack that family has failed repeatedly, so these papers are not a source of Kaggle-transferable gains without a model change.

### Gaps
- No Foundation write-up of Milestone 2 winners or of the top teams' approaches. The exact Research Summit date was not confirmed (Greg: "in 2 weeks" from 10-09, so about 10-23).
- The Schema and Memento 3 ablation tables were not read; only the abstracts.
