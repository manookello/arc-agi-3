# Internal evidence: lever history, where the remaining points are, and prompt text that misleads the model

Scope: only local files. The shipping candidate is arm `solvedmem-truth-sched-notes`, which scores 52.86 per pass and clears 111.8 levels per pass over 4 passes. Scripts and raw outputs are in audit_outputs/ next to this note (copied from the session scratchpad) (`SP` below) and nothing in the repo was edited.
`SP` = file:///D:/ARC%20AGI%203/research_notes/ARC3%20score%20gains%20October%20update/audit_outputs/

Request-log sample used for (C) and (D): 11 game logs.
- Six come from the shipping run: cn04 p2, m0r0 p0, r11l p2, re86 p1, s5i5 p0, sp80 p1.
- Two come from lean-eval: cn04, m0r0.
- Three come from baseline-eval: dc22, ls20, s5i5.

After deduplicating messages repeated across requests, the sample holds 1,673 unique assistant replies, 994 unique user openers and 1,650 tool results. They cover 8 distinct games. All counts below refer to this sample unless stated otherwise.

---

## (A) Every lever tried on the Franzen stack, and what it measured

### Takeaway
Only allocation levers have produced a measured gain. These are `schedidx`, plus `notes` riding on it. The other levers are a mix:
- Information, memory and tool levers were neutral.
- Text nudges were neutral.
- Context, sampling and history levers were negative.

The leaderboard (LB) has never separated any of our arms from Franzen's copy: all draws fall between 25.7 and 31.9.

### Cited Findings
- **Baseline (byte-identical Franzen M2 copy).** It drew LB 27.94 (10-01). Its 120-minute eval gave 109 levels / 50.76. In the rerun-faithful 4-pass profile (`franzen_own_v3_4pass`) it gave 104.2 levels and 46.49 score per pass (passes 45.80 / 45.59 / 47.46 / 47.12). — [CLAUDE.md](file:///D:/ARC%20AGI%203/CLAUDE.md); [depth_variance.out](SP/depth_variance.out)
- **solvedmem** (rellik13's solved-level memory). Offline it was neutral: 111 and 108 against 109. It drew LB 30.17, then 26.87. — [CLAUDE.md](file:///D:/ARC%20AGI%203/CLAUDE.md); [MEMORY.md](file:///C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/MEMORY.md)
- **solvedmem-compact** (eviction compaction). SHELVED 10-03. It lost 6 levels to the control (eval 102 levels / 45.57) and tokens per action rose 9%. — [CLAUDE.md](file:///D:/ARC%20AGI%203/CLAUDE.md); [depth_variance.out](SP/depth_variance.out)
- **truthfix** (fresh-namespace note on NameError; animation proxies made JSON-serializable). Neutral: 104.5 levels / 47.15 against Franzen's 104.2. It drew LB 28.86. — [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) lines 1046-1115
- **schedidx** (stream gate ranks games by expected score per token). Its v1 result was KEEP: 53.84 and 113 levels per pass against 47.15 / 104.5. The next two draws were lower:
  - v2 gave 50.54 / 49.86.
  - The assay run, which is a schedidx draw, gave 47.35 / 48.80.
  - Pooled, schedidx is ~51.0 and 108 levels, i.e. +4.3 points.
  - LB draws: 25.70 / 28.19 / 28.43, against a mean of 29.40 for the other Franzen-era draws.
  - Sources: [CLAUDE.md](file:///D:/ARC%20AGI%203/CLAUDE.md); [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) line 1172; [MEMORY.md](file:///C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/MEMORY.md)
- **assay** (simulator-gated move-by-move plans). NOT ADOPTED. It fired in only 3 of 50 game-runs, because HUD cells that change every move break the 90% assay. — [CLAUDE.md](file:///D:/ARC%20AGI%203/CLAUDE.md)
- **longhist** (window 128K to 144K). DROP: 91 levels per pass against 104.5. Prefix reuse fell from 93% to 72%; passes scored 40.57 / 41.35. — [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) line 807; [depth_variance.out](SP/depth_variance.out)
- **brief + checkplan** (adaptive-thinking nudge plus checked plans). DROP: 92 / 104 levels (98 mean) against 104.5, and 42.77 against 47.15.
  - Neither mechanism engaged: the nudge did not shorten thinking (2,288 vs 2,077 tokens per turn), and checked plans were used in 1 of 50 game-runs.
  - Its 92-level pass nevertheless drew our best LB, 31.87.
  - Sources: [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) lines 761-769; [MEMORY.md](file:///C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/MEMORY.md)
- **notes** (Csaky's cross-game "General lesson" lines). NOT ESTABLISHED: 108.4 levels / 51.08 against 104.2 / 46.49, which is +2.0 at equal tokens. It drew LB 30.04. — [CLAUDE.md](file:///D:/ARC%20AGI%203/CLAUDE.md); [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) line 163
- **sched+notes** (the shipping candidate). KEEP: 52.86 / 111.8, our best 4-pass run (passes 54.24 / 56.14 / 51.09 / 49.98). Its gain is all allocation (+0.8 at equal tokens). It drew LB 28.43. — [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) lines 214-233; [depth_variance.out](SP/depth_variance.out)
- **rawhist + richmem** (raw reply text kept in history; whole rules pinned). DROP: 50.36 / 106.8, i.e. -4.0 levels at equal tokens. Prefix reuse rose 0.56 pp and no rules were cut. — [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) lines 297-319
- **seednotes** (12 seed lessons from earlier runs). NOT ESTABLISHED: 51.10 / 106.8, i.e. -3.8 levels at equal tokens. It fired in 100 of 100 starts, but level 1 got no cheaper (x1.08 tokens). — [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) lines 448-465
- **Scheduler table refit** on 14 newer passes. NOT ADOPTED: it lost 0.5-1.5 in every replay world. — [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) line 351
- **temp10** (sampling temperature 1.0 instead of 0.7). DROP: 47.63 / 102.5, i.e. -4.2 levels at equal tokens. MTP accept length fell from 2.69 to 2.48. temp05 was built but shelved. — [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) lines 555-595
- **lean** (drops the 10 repeated reminder lines from later openers). NO GAIN in the 2-hour eval: 49.19 / 107, against 50.76 / 50.25 / 48.52 (109 / 111 / 108) for weaker configs.
  - The lever fired: 1,500 lean openers, and the reminder share of context fell from 13-15% to 1.1-1.9%.
  - Compliance did not slip: python error rate was 8% and 15% against 19% and 13%.
  - Source: [README](file:///D:/ARC%20AGI%203/data/run_archive/README.md) lines 691-717
- **Closed without GPU.**
  - forward_yield: the last 5-10% of tokens buy ~0.2-0.5 score, so throughput and overbooking levers are closed.
  - Stretch length adds nothing at equal tokens on a level.
  - Winners vs losers: losses are mostly not near misses, and early AUC (0.67-0.70) sits below the 0.72 break-even.
  - Sources: [CLAUDE.md](file:///D:/ARC%20AGI%203/CLAUDE.md); [MEMORY.md](file:///C:/Users/OKELLO/.claude/projects/D--ARC-AGI-3/memory/MEMORY.md)
- **Franzen's own list of non-gains:**
  - "Shorter prompts, different tones, and removing some reinsertion did not produce a consistently better result."
  - His gains came from fixing text that let "a previous game over or level completion ... read like a fresh event", from detailed game-over guidance, and from level-transfer text.
  - Source: [WRITEUP.md](file:///D:/ARC%20AGI%203/notebooks/milestone2/dfranzen/WRITEUP.md) §4 "Significant prompt changes", §6

### Inferences
- Noise exceeds most of these deltas: sd is ~4.3 per pass, and the se of a 4-pass difference is ~2.5. The only effect larger than ~2 se is schedidx's allocation gain, and even that shrank from +6.7 to about +4 as more draws came in.
- Every text, memory or info lever was either neutral or negative. That is consistent with the memory post-mortem: "info/tool levers can't change a level's cost; only allocation worked".
- A prompt fix should therefore target text that causes a wrong belief on a reachable level, not general compliance.

### Gaps
- Not every lever has a pooled multi-draw estimate. The LB draws (one per arm) cannot resolve arms that differ by less than ~8 points.

---

## (B) Where the remaining points are

### Takeaway
Of the 47.1 points lost per pass in the shipping arm, 44.2 (94%) are levels never reached and only 2.9 come from being slower than baseline on levels that were reached.

The losses split into two groups:
- **Floor games:** bp35, sk48, lf52 and wa30 cost ~15.7 points per pass. Each extra early level there is worth only ~0.1-0.2 per pass.
- **Lottery games:** the realistic headroom is about 8 games with one "wall" level, such as s5i5 level 2, tn36 level 2 and g50t level 1. Lifting every below-median run to the median adds +2.6 points per pass in the shipping arm. Lifting every run to the best observed depth adds +11.6 per pass.

### Cited Findings
Shipping arm, 4 passes ([depth_variance.out](SP/depth_variance.out), [loss_split.py](SP/loss_split.py), source [benchmark.json](file:///D:/ARC%20AGI%203/data/run_traces/franzen_solvedmem_truth_sched_notes_rerun4_v1/benchmark.json)):
- The score formula re-implemented from `run_offline_test.game_score` reproduces `final_score` for all 900 rerun-profile game-runs (0 mismatches).
- **Points lost per pass:** 44.20 from levels never reached and 2.93 from slower-than-baseline levels. The slow-play loss is concentrated in sc25 (0.97), ls20 (0.36), cd82 (0.33) and tn36 (0.28).
- **Floor games** (scores per game; each loses ~3.9 points per pass):

  | game | depth per run | mean score | tokens per run | tokens on the never-cleared level |
  |---|---|---|---|---|
  | bp35 | 0 / 1 / 1 / 1 of 9 | 1.08 | 0.06M | 38% |
  | sk48 | 0 / 0 / 1 / 1 of 8 | 1.39 | 0.07M | 75% |
  | lf52 | 1 in every run, of 10 | 1.82 | 0.05M | 69% |
  | wa30 | 1 in every run, of 9 | 2.22 | 0.06M | 63% |

  The arm-wide mean is ~0.18M tokens per run.
- **Pooled floor evidence (36 rerun-profile passes, 900 game-runs):**
  - bp35 never passed level 3 (0:6, 1:28, 2:2).
  - sk48 had 0 levels in 24 of 36 runs, and its best was 2.
  - lf52 stopped at level 1 in 29 of 36 runs, and its best was 2.
  - wa30 stopped at level 1 in 28 of 36 runs, and its best was 5.
- **Lottery games in the shipping arm** (depth per run; gain per pass if every run reached the best observed depth):

  | game | depths | gain to best |
  |---|---|---|
  | cn04 | 1 / 2 / 4 / 5 of 6 | +1.48 |
  | g50t | 1 / 1 / 2 / 5 of 7 | +1.43 |
  | ka59 | 1 / 3 / 4 / 6 of 7 | +1.26 |
  | s5i5 | 1 / 1 / 6 / 6 of 8 | +1.13 |
  | cd82 | 3 / 5 / 6 / 6 | +1.08 |
  | tn36 | 1 / 6 / 7 / 7 | +1.08 |
  | sp80 | 1 / 3 / 3 / 4 | +0.95 |
  | sc25 | 0 / 6 / 6 / 6 | +0.88 |

  - Summed over all games: +2.61 per pass if runs below the median reach the median, and +11.62 per pass at the best observed depth.
- **Pooled 36-pass family** (it includes the weaker longhist, plan and temp10 arms):
  - Gain to the median is +6.92 per pass, and gain to the best observed depth is +24.64.
  - Games with depth range ≥3 or sd ≥1 hold 87% of the median gain.
  - Largest gains to the median: m0r0 0.92, sc25 0.80, vc33 0.78, cd82 0.73, cn04 0.67, ka59 0.63.
- **Walls in the pooled family:**

  | game | stuck | gets through |
  |---|---|---|
  | s5i5 | at depth 1 in 13 of 36 | reaches 6 in 10 of 36 |
  | tn36 | 0-1 levels in 23 of 36 | full 7 in 5 of 36 |
  | g50t | 0 levels in 16 of 36 | reaches 7 once |
  | sp80 | 1 level in 20 of 36 | reaches 4 in 11 of 36 |
  | vc33 | 3 levels in 9 of 36 | full 7 in 27 of 36 |
  | cn04 | 1 level in 11 of 36 | 4 levels in 12 of 36 |

- **Value of one wall:**
  - s5i5 (8 levels): depth 6 is worth 58.3 against 2.8 at depth 1, i.e. ~2.2 points per pass per run converted.
  - tn36 (7 levels): depth 7 is worth 100 against 3.6, i.e. ~3.9 points per pass.
  - By the same formula, level 2 of floor game bp35 adds only 2/45 of the weight, about +0.18 per pass.
- **Already saturated** (at or near 100 in every shipping run): ar25, lp85, m0r0, r11l, sb26, tr87 and vc33. tu93 always reaches 8 of 9.

### Inferences
- The score is a depth problem on about 8 lottery games, not an efficiency problem. A prompt fix pays only if it converts a wall level: s5i5 level 2, tn36 level 2, g50t level 1, sp80 level 2, cn04 level 2/5, ka59 and vc33 level 4.
- Under schedidx the floor games already receive the fewest tokens (~0.05-0.07M per run). Their remaining value is small per level, because early levels carry low weight.
- The pooled +6.9 overstates what is reachable. It includes crash runs from weaker arms; m0r0, for example, has depths 0:3 and 2:4 that come mostly from non-shipping arms.

### Gaps
- Four passes per game cannot say whether a wall is "skill-limited" or "luck-limited". Per-level token-to-clear curves for the wall levels (`level_costs.py`) were not rerun here.

---

## (C) Prompt text that is stale, ambiguous, contradictory or wrong (ranked)

### Takeaway
Franzen's own fixes hold:
- **History semantics:** 0 confusions.
- **Repeated "NO actions" openers:** no stale-event reading.
- **Level-up reminders:** benign.

The remaining problems sit in text that describes the environment incorrectly or too narrowly, ranked below by estimated harm. The biggest is the claim that deaths always raise `game_over`. In lives- and respawn-style games the level resets silently, and the model then argues itself out of the correct "I died" explanation.

### Cited Findings (ranked)

**C1. Deaths and resets are described as always raising `game_over`; in several games they do not. Highest harm.**
- **Prompt text** ([system_prompt.txt](file:///D:/ARC%20AGI%203/data/run_traces/_prompts_sched_notes/system_prompt.txt) line 94):
  > "Flag semantics: `game_over` = this attempt FAILED (death or a limit ran out) — the level auto-resets to its initial state ... Deaths come either from the action itself (e.g., a hazard cell) or from a step/time budget depleting"
- **Line 93:**
  > "If an action result reports `game_over` ... stop acting immediately and re-ground"
- **Model reasoning:**
  - m0r0 p0, shipping, level 2:
    > "block2 ... moved DOWN into the hazard cell (8,9) → DEATH (flash) → level restarted ... but no game_over flag was reported?! Hmm, the result says game_over False, state NOT_FINISHED"
  - m0r0 lean, level 2, where the model rejects the correct explanation:
    > "Interesting: game_over was False! And the state is NOT_FINISHED. So the drops didn't die from a hazard... but the board reset to the initial drop positions?! ... Maybe the drops didn't reset. Maybe they were BLOCKED and my whole trajectory was wrong from the beginning."
  - ls20 baseline, level 2:
    > "the bar emptying DID cause a game over/reset — but the result said game_over False and state NOT_FINISHED ... maybe the reset happened on the NEXT action?"

    followed by
    > "That's a teleport: 5 rows down and 15 cols right."
  - sp80 p1, level 1:
    > "Hmm, but no death occurred (no game_over). The board reset to the initial state after SPACE animation"
- **The model eventually pins the truth itself.** m0r0's level-2 rule reads:
  > "red checkerboard tiles that are lethal (entering one kills the block and respawns the level, without any game_over flag)"

  Source: [cn04/m0r0 pinned blocks](SP/audit_out/_reqlogs__m0r0-492f87ba_p0_system_last.txt)
- **Frequency:**
  - 15 of 1,673 replies match a "death/reset but no game_over" pattern, across 5 of 11 logs.
  - At least 4 are verified multi-turn confusion episodes, in 3 of 8 distinct games (m0r0 ×2, ls20, sp80).
  - Not one of the 994 sampled openers carried Franzen's GAME OVER text.
  - In the shipping run only 24 of 100 game-runs contain any automatic RESET. m0r0, cn04, re86, s5i5 and su15 have none.
  - So the detailed game-over guidance rarely fires, and silent in-game resets go unannounced.
  - Sources: [audit3_out.txt](SP/audit3_out.txt), [audit2_out.txt](SP/audit2_out.txt), [pins2.py output](SP/pins2.py)

**C2. "No-op" and "board area" (the opener) clash with `board_changed` (the system prompt). Medium harm.**
- **Prompt text:** the system prompt (line 41) says:
  > "`board_changed` is true when ANY cell differs, including cells within 4 cells of the edge ... `gameplay_changed` ignores those edge cells"

  Openers say instead:
  > "Note: a batched sequence was stopped by the no-op guard: action 'UP' ... executed but produced no change inside the board area"

  and
  > "Per-action trace: ... UP -> NO-OP (executed, no change inside the board area)"

  Here "board area" means the interior, i.e. `gameplay_changed`, not `board_changed`.
- **Model reasoning** (m0r0 p0, level 5):
  > "maybe the left block's press DID open the orange door, and the door then... no, board_changed=false means literally nothing changed. Hmm! Unless the no-op detection ignores HUD... 'board_changed = ANY cell differs'. A no-op means nothing changed."

  and
  > "Confusing: the action reported NO-OP for the mouse click at (43,11), but the ascii changed (the W bar cells changed → the budget bar advanced)"
- **Contradiction within a single opener** (4 of 994 openers, dc22 and ls20 baseline):
  > "...animated over 2 frames and left the board area unchanged, but it was not a no-op: 76 cells changed and changed back..."

  in the same message as
  > "...stopped by the no-op guard: action 'DOWN' ... produced no change inside the board area."
- **Frequency:** guard notes appear in 52 of 994 openers. Messages that conflate no-op with `board_changed` number 5. "Guard dispute" replies number 27; most are legitimate re-checks.
- Sources: [merged_lines.txt](SP/merged_lines.txt), [audit2_out.txt](SP/audit2_out.txt), [audit3_out.txt](SP/audit3_out.txt)

**C3. The ASCII prohibition conflicts with what the board API can do. Medium harm, through tokens and errors.**
- **Prompt text:**
  - Line 23: "Use `current_frame.ascii` only to read a small, specific region; do not scan the whole board with it."
  - Line 73: "never use it to scan or summarize the whole board"
  - Every opener: "never print full boards"
- **The API gap:** segmentation nodes expose only `boundary` ("clockwise outer-perimeter corner points"). They carry no cell list and no bbox (line 18).
- **Model reasoning** (m0r0 p0, level 1):
  > "I can reconstruct the maze from ascii rows... but the instruction says don't scan the whole board with ascii. However for maze solving I need the wall layout. I can reconstruct the black region from the node's boundary polygon ... I don't have pixel lists, only boundary. Hmm."

  A later reply:
  > "Scanning the whole board in Python is fine (not printing)."
- **Frequency:**
  - 258 of 1,673 replies (15%) run a full `ascii.split` / `range(64)` scan in code anyway.
  - 301 (18%) parse `['boundary']`, and 38 rebuild a bbox from it.
  - About 60 replies discuss coordinate off-by-ones from hand-made crops, for example cn04 level 5:
    > "With the crop starting at col 46, the string index 1 = col 47"

    and ls20:
    > "my map printing was off by one row"
  - No row/col swaps were found.
- Sources: [audit3_out.txt](SP/audit3_out.txt), [audit_out *_excerpts.txt](SP/audit_out/)

**C4. The tool description contradicts function retention. Low-medium harm.**
- **Prompt text:**
  - [tools.json](file:///D:/ARC%20AGI%203/data/run_traces/_prompts_sched_notes/tools.json): "Run one ephemeral Python snippet ... The snippet is ephemeral and is not saved across tool calls."
  - System prompt line 74: "Python variables reset between tool calls."
  - System prompt line 108: "Eligible functions you define are retained automatically ... throughout this game."
- **Evidence:**
  - 182 tool errors in 1,650 calls (11%). 50 are NameErrors: 27 for plain variables defined in an earlier call, 8 for functions defined earlier but not retained, and 15 never defined (e.g., `open`, `deque`).
  - 301 of 720 retention notices (42%) are rejections, e.g. "Your function crop was not retained: unavailable dependencies: a."
  - tools.json also lists no `frame_diff`, `last_animation_frames` or `last_animation_timeline`.
- Sources: [audit2_out.txt](SP/audit2_out.txt), [summary.json](SP/audit_out/summary.json)

**C5. Pinned memory text is truncated mid-sentence and duplicated. Low-medium harm.** See (D) for the counts.
- **Prompt text example** (the cn04 p2 pin):
  > "...slide until the tips exactly cover the prong cells (overlap-with-body poses only grayed the ti"
- **Lessons duplicated in the live system prompt:**
  - m0r0 p0 shows "Board objects that respawn (fuel, switches, markers) make the state non-monotone..." and, as the next bullet, "\"objects that respawn (fuel, switches) mean the board state is not monotone...\"".
  - The extracted prompt carries two "payload" lessons and two "hatched ghost" lessons.
- Sources: [system_prompt_after_eviction.txt](file:///D:/ARC%20AGI%203/data/run_traces/_prompts_sched_notes/system_prompt_after_eviction.txt); [m0r0 pin](SP/audit_out/_reqlogs__m0r0-492f87ba_p0_system_last.txt)

**C6. The opener's step counter is off by one from `current_frame.step`. Low harm.**
- The first opener says "Current state: step 1, level 1." In s5i5 p0 the model's first call printed `current_frame.shape, .level, .step` as "(64, 64) 1 0".
- **Model reasoning** (s5i5 p0, level 2):
  > "level 2 began at step 23 per current_frame.step=23 earlier, i.e., 0-indexed?"
- **Frequency:** 4 replies match and ~2 are genuine. Source: [audit3_out.txt](SP/audit3_out.txt)

**C7. Every level-up opener also reports the level-transition animation. No harm observed.**
- All 51 of 51 level-up openers carry text like:
  > "The last executed action (`RIGHT`) animated over 2 frames. 39 cells changed and changed back around rows 0-63, cols 13-50. `last_animation_timeline` shows them."
- In every sampled next reply, the model ignores the note and writes the rule, then inspects the new board. Source: [audit2_out.txt](SP/audit2_out.txt)

**C8. Cosmetic errors in the system prompt.**
- "Game entities are usually be rendered"
- "Sometime they might also be 1x1 tokens.- Some games are logic or layout puzzles" (two bullets merged by a missing newline)
- "DON'T DO THIS!"
- Source: [system_prompt.txt](file:///D:/ARC%20AGI%203/data/run_traces/_prompts_sched_notes/system_prompt.txt) lines 56-59

**Checked and found NOT to be problems** (Franzen's fixes hold):
- **History and `previous_frame` semantics:** 0 confused replies, and 0 code instances of `frame_diff(history[-1].frame, current_frame)`.
- **"Executed NO actions" reminders:** 363 of 994 openers. None carried a diff image. 4 next-replies used "old/already" language, and none was confused.
- **"Reminder: ... completed the level"** (58 openers): reactions are normal.
- **`WIN`** (40 replies): used as a word for level completion, which is benign.
- **game_over read as a win:** 2 weak matches, neither a real misreading.
- **Diff image** (61 replies mention it): no misreads beyond rough pixel-to-cell estimates, e.g. "the diff image is 640x640 for 64x64, so each cell is 10px".
- **`gameplay_changed`, `board_changed`, `no_op`:** they do appear in action results (46, 45 and 95 tool results respectively). They are not hidden, despite `ARC3_REPORT_GAMEPLAY_CHANGED` defaulting to Off in [CONFIGURATION.md](file:///D:/ARC%20AGI%203/notebooks/milestone2/dfranzen/CONFIGURATION.md) line 49.

### Inferences
- **C1 is the closest analogue to Franzen's game-over fix.** It is a factual error in the prompt, and the model spends turns defending a wrong world model because of it.
  - Suggested text: "Some games restart the level, respawn you or take a life WITHOUT `game_over` (state stays NOT_FINISHED). If the board returns to the level's starting layout, treat that as a death."
  - Better, the harness could detect a return to the level's initial frame, which it already stores, and say so in the opener.
- **C2:** rename the guard wording to "no change in the play area (the 4-cell edge band, e.g. a timer, may still change)". Also stop emitting the "not a no-op" and guard notes in one opener.
- **C3:** reword the rule to "scanning `.ascii` in code is fine; never PRINT it", and add `bbox` and `cells` to nodes, or a `crop(r0,r1,c0,c1)` helper that labels coordinates. This removes a re-derivation that ~18% of replies perform.
- **C4:** align tools.json with retention: "functions are kept across calls; variables are not".
- **How much this is worth:** occurrences cluster on lottery games (m0r0, ls20, sp80, cn04, s5i5). Even so, a fix that removes a confusion episode still has to convert a wall level to move the score. Expect at most a ~1-2 point effect, which is below the ~2.5 se of a 4-pass comparison.

### Gaps
- The sample covers 8 of 25 games, and only one log comes from the floor games' family. No bp35, sk48, lf52, wa30, tn36 or g50t logs were available locally, so C1's rate on the whole run cannot be stated.
- Because no GAME OVER opener appeared in the sample, Franzen's game-over text itself could not be audited.
- The regex census undercounts subtle misunderstandings. The counts are lower bounds, and only the quoted episodes were read in full.

---

## (D) Do pinned rules and cross-game lessons contain wrong or over-general claims?

### Takeaway
Yes, in two ways:
1. **Mechanical truncation and duplication are pervasive.** 40% of pinned rules and 41% of lessons are cut mid-sentence, and 29 lesson pairs are near-duplicates.
2. **Rules can contradict each other across levels.** One clear documented case (cn04) shows a level-1 rule ("no body overlap") misleading level 4.

Most carry-over references the model makes are correct reuse.

### Cited Findings
Shipping run, `artifacts/*_solved_levels.json` and `lessons.jsonl` ([pins.py](SP/pins.py), [pins2.py](SP/pins2.py)):
- **Rules:**
  - 398 rules, median 578 characters, hard-capped at 600 (max exactly 600).
  - 159 of 398 (40%) end mid-sentence and 167 sit at ≥598 characters. Example ending: "...then DOWN×6 to drop the reflectio".
  - 272 of 398 (68%) contain absolute words (always / never / only / must / every / all).
  - 7 of 303 rules at level 2 or later record a correction of an earlier belief.
- **Lessons:**
  - 491 non-empty lessons, capped at 240 characters; 203 (41%) end mid-sentence.
  - 29 near-duplicate pairs (Jaccard ≥0.5), all within the same game-run, e.g. ar25 p1 has two "toggle button switches control" lessons.
  - 32 start with markdown or quote artifacts ("** When a program's moves revert...").
  - 1 names a colour or coordinate despite the ask.
- **Contradicting rules in one game (cn04 p2 pin):**
  - Level 1: "the plug's red tips must land exactly on the socket's red prong cells with the plug's body not overlapping the socket body".
  - Level 4: "Crucially, pieces MAY interpenetrate (overlaps are allowed ...), so a strict 'no body overlap' search wrongly proved the loop impossible".
  - Level 5: "a fully mated but overlapping assembly did NOT win; removing the last overlap did".
  - The pin presents all three as kept facts, under the footer "Reuse these where the new level has the same controls; verify with one probe before relying on them."
  - Source: [cn04 pin](SP/audit_out/_reqlogs__cn04-2fe56bfb_p2_system_last.txt)
- **Carry-over in reasoning:**
  - 147 of 1,673 replies (8.8%) reference an earlier level's rule or mechanic. In the 40+ excerpts read, reuse was mostly correct.
  - m0r0 level 3: "in level 1, the crash completed the level. In level 2, the crash completed it. So in level 3, a crash should complete it too". This was correct, and m0r0 cleared 6 of 6.
  - cn04 level 2 shows the level-1 rule failing to transfer: "In level 1, the win came when the tips covered the prongs with no body overlap... but here there's no body overlap either ... The level did NOT complete."
  - Source: [audit2_out.txt](SP/audit2_out.txt)
- **Lessons in the pin:** the after-eviction prompt shows 12 lessons from other games. Several are about mechanics absent from the current game, e.g. pursuer and chaser lessons pinned into cn04 (a plug/socket game). The block ends "Treat these as hypotheses to test on this game, not as facts about it." — [cn04 pin](SP/audit_out/_reqlogs__cn04-2fe56bfb_p2_system_last.txt)

### Inferences
- The truncation is a harness artifact. Cut rules like the cn04 one drop the qualifier ("overlap-with-body poses only grayed the ti...") that would have prevented the over-general reading.
  - richmem removed the cut, but it shipped together with rawhist and that pair DROPped, so the effect of uncut rules alone is unmeasured.
  - A cheap test: dedupe lessons, end at a sentence boundary, and mark each rule's level ("held on level 1; contradicted on level 4").
- Seeding and pinning cross-game lessons has not produced a measured gain (seednotes -3.8 levels at equal tokens; notes +2.0, not established). So lesson text is more likely noise than help, and the duplicates add tokens without information.

### Gaps
- No direct count exists of turns where a pinned *lesson*, as opposed to the model's own rule, was followed and proved wrong. The regex sample could not separate "lesson cited" from "lesson written".
- The cn04 contradiction is one documented case. A systematic per-level "rule k vs. rule k+1" contradiction scan was not done.
