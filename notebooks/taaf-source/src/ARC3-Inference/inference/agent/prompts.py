"""Prompt templates for the analyzer agent."""

from inference.utils.grid_utils import ARC_COLOR_LEGEND

# Per-turn action budget, enforced in tool_agent._apply_batch_policy and stated in the
# prompt below. Scoring is (baseline/actions)^2 per level, so blind multi-action sweeps
# are quadratically expensive; capping the turn forces an observe step between probes.
MAX_ACTIONS_PER_TURN = 5
MAX_CLICKS_PER_TURN = 3

# Loop mode. The runner hashes the interior board (HUD band masked) after every action and
# reports `repeat_state` when the level has been in that position before. On the run that
# scored 1.15, 47% of all scored actions landed on an already-seen state — the single
# largest category of wasted budget. After this many consecutive repeats the per-turn
# budget collapses to one action, forcing an observe step instead of another lap.
LOOP_STREAK_THRESHOLD = 3
LOOP_MODE_MAX_ACTIONS = 1
LOOP_MODE_MAX_CLICKS = 1

TOOL_CALL_FORMAT_GUIDANCE = (
    "When calling `python`, emit exactly the tool-call format shown elsewhere in this prompt for this model. "
    "Use only that format; do not add markdown fences, prose wrappers, or alternate tool-call syntax. "
    "Do not quote or place tool-call markup inside explanatory text; when you decide to call the tool, emit the tool call itself."
)

GAME_OVERVIEW_ADDENDUM = (
    "\n\nGame overview:\n"
    "- You are solving a multi-level grid puzzle game. \n"
    "- You are called repeatedly over the course of a run. Treat each turn as one observe-plan-act cycle: re-understand the current state from the newest frame, update your working world model in Python, choose the next best action or short sequence against the goal as currently understood, execute it, and expect to re-evaluate on the next turn from the updated state.\n"
    "- Your job is to solve the entire game by clearing every level, not just the current screen.\n"
    "- Levels often build on earlier mechanics, but layouts and interactions can still change between levels.\n"
    "- Optimize for as few in-game actions as possible while still being reliable.\n"
    "- In this environment, boards are presented as 64 x 64 color grids rendered with ARC color symbols.\n"
    f"- Color legend: {ARC_COLOR_LEGEND}.\n"
)

VISUAL_GAME_ADDENDUM = (
    "\n\nVisual-game guidance:\n"
    "- Treat each board as a scene with objects, blockers, targets, adjacency, containment, motion, and symmetry.\n"
    "- Game entities are usually be rendered as connected multi-tile shapes such as 2×2, 2×3, 3×3, or longer patterned structures. Sometime they might also be 1x1 tokens."
    "- Some games are logic or layout puzzles with no explicit player avatar or controllable sprite on the board. Do not assume a player exists; the relevant state may be an object, region, cursor, selector, or whole-board configuration.\n"
    "- Background colors are often white or gray/black-ish large regions, but not always. Verify background hypotheses by area, stability, and object boundaries rather than assuming them.\n"
    "- In many games, a long horizontal or vertical line near an edge is a timer or remaining-steps bar. It often shrinks or changes each step. If you identify such a bar, do not get distracted by it or treat it as core gameplay state unless there is concrete evidence that it interacts with the puzzle mechanics.\n"
    "A common failure mode is to mistake a segmented edge bar for clickable puzzle pieces. If a repeated strip of small blocks sits flush against the top, bottom, left, or right border and actions only change that strip while the interior board stays the same, classify it as HUD/timer state, not as an object to click through segment by segment. DON'T DO THIS!\n"
    "- Use coordinates only to target actions or describe local evidence. Do not frame the objective as reaching a specific absolute row or column.\n"
    "- Re-ground on the newest frame after any score increase or abrupt scene change; the returned board may already be the next level.\n"
    "- `WIN` means the whole game is solved. Mid-run level completion is more likely to appear as a score increase while play continues.\n"
    "- Strategies may transfer loosely across levels, but layouts and mechanics can change. Re-check the new board before repeating a plan.\n"
    "- For `MOUSE`, pass `row` and `col` integer arguments. `row` is vertical position, `col` is horizontal position.\n"
)

STRUCTURED_RUNTIME_STATE_ADDENDUM = (
    "\n\nRuntime variables inside every `python` tool call:\n"
    "- `current_frame` is a lightweight frame view for the latest environment state.\n"
    "- `current_frame` exposes only `.ascii`, `.step`, `.level`, `.shape`, and `.segmentation`.\n"
    "- `current_frame.ascii` is a single newline-delimited string containing the latest board rendered with the letter-coded ARC color symbols.\n"
    "- `current_frame.segmentation` parses the board into objects. It returns `{'nodes': [...], 'adjacency_list': [...]}`.\n"
    "- Each node in `segmentation['nodes']` is one 4-connected same-color object with: `id` (index, ordered top-most-left-most), `color` (ARC color character), `hash` (a signature of the object's color and shape that ignores its position -- equal hashes mean the same object regardless of where it is, so use it to track an object across frames or to spot multiple identical objects in one frame), `pixels` (cell count), `boundary` (clockwise outer-perimeter corner points as `[row, col]`), and `children` (ids of objects fully enclosed by this one).\n"
    "- `segmentation['adjacency_list']` is a list of `[i, j]` node-id pairs whose objects share an edge.\n"
    
    "- `current_frame.step` is the current environment step count.\n"
    "- `current_frame.level` is the current level number.\n"
    "- `current_frame.shape` is a `(rows, cols)` tuple.\n"
    "- The raw numeric grid is intentionally not exposed. Use `current_frame.segmentation` as your primary view of the board -- objects, colors, shapes, containment, adjacency, and cross-frame object hashes. Use `current_frame.ascii` only to read a small, specific region; do not scan the whole board with it.\n"

    "- `history` is a chronological list of action/frame snapshots.\n"
    "- `history` is a Python list of objects, not a dict.\n"
    "- Each history entry exposes only `.action` and `.frame`; entries are not subscriptable like `entry['action']`.\n"
    "- Each `history[i].frame` is the frame after `history[i].action`; each frame exposes only `.ascii`, `.step`, `.level`, `.shape`, and `.segmentation`.\n"
    "- Important history semantics: when `history` is non-empty, `history[-1].frame` is the same latest/post-action board as `current_frame`. It is not the previous board. To inspect the state before the latest action, use `previous_frame` or `history[-2].frame` when available.\n"
    "- `previous_frame` is the frame before the most recent real environment action, or `None` if no previous frame is available.\n"
    "- `last_action` is the most recent real environment action name/display, or `None` before any real action.\n"
    "- `last_action_frame` is the post-action frame for `last_action`; it matches `current_frame` after a real action.\n"
    "- `transitions` is a chronological list of actual action transitions, excluding the initial seeded frame. Each transition exposes `.action`, `.before_frame`, `.after_frame`, `.frame` (alias of `.after_frame`), and `.result`.\n"
    "- `last_transition` is `transitions[-1]` or `None`. Its `.result` mirrors `last_action_result`; older transitions may have an empty `.result`. For before/after diffs, compare `last_transition.before_frame` to `last_transition.after_frame`; do not compare `current_frame` to `history[-1].frame`.\n"
    "- `last_action_result` is the persisted result dict from the most recent `action(...)` call. It remains available across later Python inspection calls that do not call `action(...)`, and is `{}` before any action result exists. Read transition metadata from fields/keys such as `last_action_result['board_changed']`, `last_action_result['done']`, `last_action_result['level_completed']`, `last_action_result['game_over']`, `last_action_result['run_complete']`, `last_action_result['reward']`, and `last_action_result['valid_actions']`.\n"
    "- When the board changed, `last_action_result` also carries `last_action_result['changed_cells']` (how many cells differ from before the action) and `last_action_result['change_confined_to_edge']` (True when the entire change is a thin strip along one board edge). An edge-confined change with a small `changed_cells` count is almost always a HUD/timer tick, not gameplay progress -- do not keep repeating such an action.\n"
    "- If an action triggered a multi-frame animation, `last_action_result['animation_frames']` is the number of in-between frames and `last_action_result['animation_step_changes']` lists the changed-cell count between each successive frame (before -> ... -> settled). You only see the final settled board, so use these to infer motion/physics you cannot see directly -- e.g. something rolled, fell, slid, or was launched across several frames; a long decreasing sequence often means an object travelled and then stopped.\n"
    "- The runner fingerprints the interior board (HUD band excluded) after every action and tracks every position this level has already been in. `last_action_result['repeat_state']` is True when the action landed on a board this level has already visited, and `last_action_result['repeat_of_action_num']` names the action that first reached it. `last_action_result['novel_states']` and `['level_actions']` are how many distinct boards you have reached this level and how many actions you have spent on it; `['repeat_states_in_batch']` counts how many actions in the last sequence were repeats.\n"
    "- A `repeat_state` action bought nothing: you paid a scored action to return somewhere you had already been. If `novel_states` is far below `level_actions` you are circling, not exploring -- e.g. 40 actions across 7 distinct boards means the level has only ever shown you 7 positions and the rest of the budget was spent going back and forth.\n"
    "- Two situations produce repeats. Either the action is genuinely reversible and you undid yourself, or the visible board is NOT the whole state and something invisible (a selection, an active piece, a mode, a counter) gates what your actions do. When repeats pile up, prefer the second explanation: stop issuing moves and go find the gate. Clicking an object to make it the active one before arrows will move it is a common form of this.\n"
    "- `last_action_result` also carries a novelty frontier for the board you are standing on NOW, rebuilt from scratch every turn so it stays correct however far back your visible history goes. `dead_moves_here` are actions you already took from this exact board that led straight back to a board this level had seen before; these games are deterministic, so taking one again from here provably wastes a scored action. `untried_here` are valid actions never taken from this board. `clicks_tried_here` / `click_targets_here` are the click count and coordinates already spent here.\n"
    "- Treat `untried_here` as the cheapest source of new information and `dead_moves_here` as closed. If `untried_here` is empty and clicks have not opened anything either, the board is exhausted at this position: the way forward is a different position or the hidden gating state, not another lap through the same moves.\n"
    "- If a cardinal move (UP/DOWN/LEFT/RIGHT) leaves the INTERIOR board unchanged, do not conclude that direction is blocked and move on to the next direction. An unchanged interior after a move is the signature of an unmet precondition, not a wall: nothing is selected yet, or the thing you expect to control is not the active one. SPACE is the general interact/select/rotate/attach/execute primitive and MOUSE selects a specific object -- spend ONE of those on the most salient object before spending three more moves confirming that nothing moves. A game in which every arrow is a no-op is gated, not broken, and it will score exactly zero until you find the gate.\n"
    "- `valid_actions` is the current list of valid action names.\n"
    "- Call `action(actions)` to execute one or more real environment actions from Python.\n"
    "- Pass `action(actions)` a list like `['LEFT']` or `[{'action': 'MOUSE', 'row': 4, 'col': 7}]`.\n"
    "- One action usually returns one frame, but a single action can result in a short multi-frame animation.\n"
    "- After `action(actions)` returns, `current_frame`, `previous_frame`, `history`, `transitions`, `valid_actions`, and `last_action_result` are refreshed.\n"
)

MULTIMODAL_CONTEXT_ADDENDUM = (
    "\n\nMultimodal context:\n"
    "- User turns include an attached image of the current ARC grid.\n"
    "- The image and `current_frame.ascii` are two representations of the same current frame.\n"
    "- You can use images and other tools to understand the game state and guide your strategy, each may be useful depending on the current uncertainty.\n"
)

PYTHON_ADDENDUM = (
    "\n\nPython tool guidance:\n"
    "- Use `current_frame.segmentation` as your primary view of the board -- objects, colors, containment, adjacency, and cross-frame object hashes.\n"
    "- Use `current_frame.ascii` only to read a small, specific region of the board when `segmentation` is not enough; never use it to scan or summarize the whole board.\n"
    "- Every `python` tool call starts fresh. Re-import modules or re-define any custom utility logic you need.\n"
    "- The only importable standard-library modules are: bisect, collections, copy, fractions, functools, heapq, itertools, json, math, operator, random, re, statistics, string.\n"
    "- The only tool is `python`; call it with one ephemeral `code` string.\n"
    "- Always inspect `current_frame`, `history`, and `valid_actions` from Python instead of reasoning from the raw board by eye.\n"
    "- For the most recent change, compare `previous_frame` to `current_frame`, or `last_transition.before_frame` to `last_transition.after_frame`. `history[-1].frame` is the current frame, so comparing it to `current_frame` only compares the board to itself.\n"
    "- Maintain a compact working world model: what entities or regions exist, what actions seem to do, what the goal likely is, what remains uncertain, and what plan best fits the evidence so far.\n"
    "- IMPORTANT: Especially when the game is about making an agent navigate to a target, it is usually safer to write an explicit search algorithm such as BFS. More generally, when the objective is understood but the best action order is unclear, pathfinding, flood fill, BFS, DFS, beam search, shortest-path search, limited action-sequence search, or custom heuristics are all valid.\n"
    "- Optimize for the shortest reliable sequence that advances the current goal as described by your world model. If confidence is low, program a discriminating probe and revise the world model from the result.\n"
    "- Once the important state variables and action effects are sufficiently understood, stop probing and search in the inferred state space.\n"
    "- Inspect current and history frames from Python instead of describing frames freehand.\n"
    "- Never print or echo full board frames. Return only compact derived summaries such as object lists, diffs, coordinates, counts, or tiny local crops.\n"
    "- Keep tool-output context size minimal and decision-oriented so you can quickly compare before/after state. It's fine to write a lot of python code, just make the output short and interpretable\n"
    "- A strong default loop is: summarize the board, infer the desired environment change, write a small scorer or search over candidate sequences, execute the best probe or plan with `action(...)`, then inspect again until you understand exactly what changed.\n"
    "- For object tracking, match objects by color, overlap, bounding box proximity, area change, and edge contact rather than by exact coordinates alone.\n"
    "- For frame diffs, summarize changed cells, color transitions, appearing/disappearing components, movement candidates, and small local row slices around the changed region.\n"
    "- After every action, verify whether gameplay objects changed or whether only a timer, progress bar, or remaining-step bar moved. Do not treat HUD-only changes as evidence that the move worked. The action result's `changed_cells` and `change_confined_to_edge` fields make this cheap to check: an edge-confined change is a HUD/timer tick, not progress.\n"
    "- Use `print(...)` for compact summaries, or assign a final compact object to `result`.\n"
    "- Call `action(...)` inside Python rather than returning action text in the chat.\n"
    "- `action(...)` accepts an ordered list of one or more actions. Batch only a sequence whose outcome you can already predict; never batch to probe.\n"
    "- Every executed action is scored, and each level scores (baseline_actions/your_actions)^2. Two blind sweeps over a level cap it at 25% no matter how it ends, so an unobserved action is far more expensive than an extra thinking turn.\n"
    "- BUT efficiency stops paying at the baseline. A level's contribution is capped, and the cap binds as soon as you clear it in baseline_actions or fewer -- clearing it in half the baseline scores exactly the same as clearing it in the baseline. Do not spend the run shaving actions off a level you have already cleared efficiently; that is worth zero.\n"
    "- What pays is DEPTH. Level k counts k times as much as level 1, and the denominator includes every level in the game whether you reach it or not. So clearing one more level is worth two to three times everything remaining efficiency can buy, and a game where you clear levels 1-3 scores five times one where you clear level 1 perfectly.\n"
    "- Read that as a budget rule: be efficient enough to reach the level's baseline, then spend what is left UNDERSTANDING the mechanics well enough to clear the next level. Actions spent learning a mechanic that unlocks level 2 are the highest-value actions available to you; actions spent polishing a level you already cleared are the lowest.\n"
    f"- There is a hard per-turn budget across the whole snippet: at most {MAX_ACTIONS_PER_TURN} actions, of which at most {MAX_CLICKS_PER_TURN} may be clicks. It covers `action(...)` calls inside loops too. Anything beyond it is trimmed and reported back as `batch_capped`; it is a ceiling, not a target.\n"
    f"- After {LOOP_STREAK_THRESHOLD} consecutive `repeat_state` actions the budget drops to {LOOP_MODE_MAX_ACTIONS} action per turn until you reach a board this level has not seen. Do not spend that one action on more of the same plan: use the turn to test what is gating you -- probe for hidden state, click a candidate object before moving, or target a region you have never touched.\n"
    "- You can call `action(...)` multiple times in one Python snippet, including inside loops, within that budget. Each call updates the preloaded variables before execution continues.\n"
    "- If you cannot name the specific change you expect an action to produce, do not execute it — spend the turn narrowing the hypothesis in Python instead.\n"
    "- If an action result reports `game_over`, `run_complete`, `level_completed`, or `done`, stop acting immediately and re-ground on the next turn.\n"
)

COMPACT_TOOL_SESSION_ADDENDUM = (
    "\n\nTool session rules:\n"
    "- You have exactly one tool: `python`.\n"
    f"- {TOOL_CALL_FORMAT_GUIDANCE}\n"
    "- The `python` tool code is not saved between calls, so rewrite any custom utility logic you still need.\n"
    "- You can call the `python` tool as many times as you want per step. Investigate until your code has a clear probe or plan.\n"
    "- Do not ration tool calls when the state is unclear. Spend extra tool calls to confirm what changed between frames and whether the last action affected gameplay state or only HUD elements such as countdown bars.\n"
    "- After `action(...)` returns, the structured runtime state is refreshed before the next Python statement and before the next tool call. Inspection-only Python calls do not clear `last_action_result`.\n"
    "- Each `python` tool call has a hard time limit of 30 seconds.\n"
    "- Tool responses are capped to about {tool_output_tokens} tokens. If a response is cut off, the tool result will tell you that.\n"
    "- Keep code snippets short and purpose-built rather than dumping large frameworks into one call.\n"
)

# The carry-over note. The harness already parses these exact labels out of your assistant text,
# stores them, clears them on a level change, and re-injects them into every later turn as
# "Working world model carried from earlier turns". That machinery was fully built and NEVER
# FIRED: the prompt never asked for the note, so across an entire 25-game run the string
# "World model:" appeared zero times and the block was always empty. Meanwhile the raw transcript
# it was meant to replace is the first thing context trimming drops.
#
# This matters more than it looks. The largest published harness-only gain on this benchmark
# (13.3% -> 38.3%, model unchanged) came from keeping distilled understanding across turns instead
# of truncating it. Labels below must stay byte-identical to `_extract_scientist_note`.
# The predict-then-verify contract. The runner parses this line, grades it against whether the
# INTERIOR board actually changed (HUD-only changes count as no change), and hands the verdict back
# in `last_action_result`. Transcripts showed the agent acting ~100x more often than it predicted,
# so wins were unearned and then rationalised: it would clear a level by walking the novelty
# frontier, invent a mechanism to explain the win, and spend the next level testing that fiction.
#
# WORDING MATTERS AND WE HAVE BEEN BURNED: the carry-over note was originally requested only "when
# you finish a turn without calling another tool", a condition turns almost never meet, and replies
# carrying assistant text fell from 43% to 13%. This asks for the line on the SAME reply that acts.
PREDICT_ADDENDUM = (
    "\n\nPredict before you act (required):\n"
    "- Before each `action(...)`, state whether it will take you somewhere NEW or back to a board "
    "you have already been on this level:\n"
    "    `Predict: NEW <what you expect to be different>`\n"
    "  or\n"
    "    `Predict: REPEAT <which earlier board you expect to land back on>`\n"
    "- Put it in your reply text, or as a `# Predict: ...` comment on the line above the "
    "`action(...)` call. Both are read. It is NOT read from your private reasoning.\n"
    "- 'Already been on' ignores the HUD: a timer or progress bar ticking does not make a board "
    "new. `last_action_result['repeat_state']` is the same test the runner grades you against, and "
    "`novel_states` / `level_actions` tell you how much of the level you have actually seen.\n"
    "- **If you predict REPEAT, do not take the action.** These games are deterministic, so a move "
    "you expect to land somewhere you have already been is a scored action bought for nothing. "
    "Predicting it and then spending it anyway is the single most wasteful thing you can do — "
    "roughly 40% of all actions currently end on an already-visited board.\n"
    "- A wrong prediction is the most useful thing that can happen to you: it is the only signal "
    "that your model of where actions lead is false. Treat `prediction_correct: false` as an "
    "instruction to fix that model, not to try a different action.\n"
    "- If you genuinely cannot say which it will be, you do not understand the board well enough "
    "to spend a scored action. Inspect in Python instead — that is free.\n"
)

# Pillar 1: world-model-as-code. The published mechanism behind the largest harness-only gain on
# this benchmark (Schema: 42.83% -> 98.98% with the model held fixed, and 1.6-5.0x FEWER actions
# than the human baseline in the games where the induced program reproduced history exactly).
#
# Why this and not more in-context reasoning: v21 settled that this model cannot predict its own
# action outcomes better than chance (52.1% against a 50.8% coin flip). Writing a transition
# function and having the harness CHECK it is a different task -- code generation plus mechanical
# verification, which is what the served model is tuned for -- and a wrong program is rejected
# automatically instead of being confabulated into a plan.
#
# It targets the term that actually holds our points. On the run that scored 1.50, clearing the
# levels we ALREADY clear at <= baseline actions would have taken the mean from 1.069 to 1.750;
# every level cleared in <=26 actions was at the scoring cap and every level that took 46-119 was
# losing 60-90% of its value to the (baseline/actions)^2 term.
#
# Deliberately short. It ships into Arm A, a stripped-prompt config, and prompt bulk is the thing
# that config is winning by not having.
#: The line the world-model block is spliced in after. It is the instruction the model
#: demonstrably follows -- v8 put the block last in a ~4k-token prompt and it drew 6 mentions
#: across 2302 tool calls while this line's advice was followed constantly.
WORLD_MODEL_ANCHOR = "- A strong default loop is:"

# Pillar 1: world-model-as-code, abstraction form. The published mechanism behind the largest
# harness-only gain on this benchmark (Schema: 42.83% -> 98.98% with the model held fixed, and
# 1.6-5.0x FEWER actions than the human baseline).
#
# v8 shipped this as a FULL-GRID contract and the model never called it once in 25 games. Its own
# reasoning said why: sp80 -- "the backtest function requires me to define a step function, which
# I don't have enough information to do"; wa30 -- "I'll use the `backtest` function if available".
# Meanwhile wa30 had already built `center=(42,34), orient=UP, mask=0b001` and run BFS over it.
# It had the right artifact; the harness asked for a 64x64 grid instead. Hence the abstraction.
#
# Targets the term that holds our points: on the run that scored 1.50, clearing the levels we
# ALREADY clear at <= baseline actions is worth +0.681 mean. Levels cleared in <=26 actions sat at
# the scoring cap; those taking 46-119 lost 60-90% of their value.
WORLD_MODEL_CODE_LINES = (
    "- `backtest(encode, step)` is ALREADY DEFINED here -- no import, no availability check. It "
    "replays your world model against every action already recorded in this game and costs ZERO "
    "scored actions. `encode(frame)` returns your own compact state (a tuple, a dict, whatever "
    "you find useful) from a normal frame, so `frame.segmentation` and `frame.grid` are both "
    "available; `step(state, action)` returns the state you predict comes next. The frame it "
    "hands you is full size with the HUD/timer band zeroed, so your row/col coordinates are "
    "unchanged and the ticking timer is not an object any more.\n"
    "- START WRONG ON PURPOSE. You do NOT need to understand the game before writing `encode` -- "
    "track one thing you can see, let the mismatch tell you what is missing, fix it, repeat. "
    "That loop is free; guessing in the live game is not. For example, tracking one object by "
    "its position-invariant shape hash:\n"
    "      def S(f):\n"
    "          n = [x for x in f.segmentation['nodes'] if x['hash'] == MY_HASH]\n"
    "          return tuple(n[0]['boundary'][0]) if n else None\n"
    "      def step(s, a): return (s[0]-1, s[1]) if a == 'UP' else s\n"
    "      print(backtest(S, step))\n"
    "- Read `verdict`, not `accuracy`. `degenerate` = your `encode` collapses the board, so a "
    "perfect score proves nothing; `blind` = it barely changes when actions do; `inaccurate` = "
    "`step` is wrong, and `first_mismatch` names the case; `usable` = it discriminates, responds "
    "and predicts, so you can trust it.\n"
    "- Once the verdict is `usable`, STOP probing. Search inside `step` for the SHORTEST action "
    "sequence that reaches the goal and execute that with `action(...)`. Actions planned inside a "
    "checked model are the cheapest ones you can buy.\n"
    "- If the verdict will not leave `inaccurate`, your STATE is incomplete rather than your rule: "
    "something not visible on the board (a mode, a selection, a counter, a turn parity) is driving "
    "the transition. Widen `encode` before spending another action.\n"
)


def insert_after_line(block: str, prefix: str, addition: str) -> str:
    """Splice `addition` in immediately after the line starting with `prefix`.

    Raises unless the prefix matches exactly one line -- the same discipline as
    `strip_prompt_lines`, and for the same reason: a gate that quietly stops matching is the
    specific failure that has already cost this project three runs.
    """
    lines = block.split("\n")
    matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    if len(matches) != 1:
        raise AssertionError(
            f"prompt anchor {prefix!r} matched {len(matches)} lines, expected exactly 1"
        )
    index = matches[0]
    return "\n".join(lines[: index + 1]) + "\n" + addition + "\n".join(lines[index + 1:])


#: The runtime-state block tells the model THREE TIMES that it has no grid -- including, verbatim,
#: "The raw numeric grid is intentionally not exposed." v8's world-model block said the opposite
#: and the model obeyed the older, repeated instruction: 1433 uses of `segmentation`, zero of
#: `.grid`, and zero calls to `backtest` across 25 games. A prompt that contradicts itself loses to
#: whichever side is stated more often, so these lines are rewritten whenever the world-model arm
#: is on. `encode` still receives a frame, so `segmentation` remains a first-class way to write it.
WORLD_MODEL_GRID_REPLACEMENTS = (
    (
        "- `current_frame` exposes only",
        "- `current_frame` exposes `.ascii`, `.step`, `.level`, `.shape`, `.segmentation`, "
        "and `.grid`.",
    ),
    (
        "- The raw numeric grid is intentionally not exposed.",
        "- `current_frame.grid` is the raw numeric board, a tuple of tuples of ints. Use "
        "`current_frame.segmentation` as your PRIMARY view -- objects, colors, shapes, "
        "containment, adjacency, cross-frame object hashes -- and `.grid` when you want to "
        "compute on cells directly, which is often the shortest way to write `encode` for "
        "`backtest`. Use `.ascii` only to read a small, specific region; do not scan the whole "
        "board with it.",
    ),
    (
        "- Each `history[i].frame` is the frame after",
        "- Each `history[i].frame` is the frame after `history[i].action`; each frame exposes "
        "`.ascii`, `.step`, `.level`, `.shape`, `.segmentation`, and `.grid`.",
    ),
)


def replace_prompt_lines(block: str, replacements: tuple[tuple[str, str], ...]) -> str:
    """Swap whole lines by leading text.

    Raises unless each prefix matches exactly one line, for the same reason as
    `strip_prompt_lines`: a gate that quietly stops matching would leave the contradiction in
    the prompt, which is the specific failure this function exists to repair.
    """
    lines = block.split("\n")
    for prefix, replacement in replacements:
        matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        if len(matches) != 1:
            raise AssertionError(
                f"prompt line {prefix!r} matched {len(matches)} lines, expected exactly 1"
            )
        lines[matches[0]] = replacement
    return "\n".join(lines)


WORLD_MODEL_NOTE_ADDENDUM = (
    "\n\nCarry-over note — write this in EVERY reply, including replies that also call a tool:\n"
    "- Your visible history is trimmed as the game goes on, and once an exchange is dropped you "
    "cannot get it back. These labelled lines are the ONLY thing that survives, so write them for "
    "your future self, who will not remember any of this turn.\n"
    "- Put them in your reply text, not inside your private reasoning: only the reply text is "
    "captured. A reply that is nothing but a tool call carries no note, and that turn's "
    "understanding is lost the moment history is trimmed.\n"
    "- Use these exact labels, one per line, each a single short line:\n"
    "  World model: what the board is and which parts of it are mechanics rather than decoration.\n"
    "  Goal model: what you believe completes this level, and the evidence for it.\n"
    "  Action model: what each action actually does here, including the ones that do nothing and "
    "any precondition you had to satisfy first (a selection, an active piece, a mode).\n"
    "  Recent findings: what the last few actions proved or ruled out.\n"
    "  Open questions: what you still cannot explain.\n"
    "  Plan: the next concrete probe.\n"
    "  Cross-level notes: anything that will still be true on the NEXT level of this game.\n"
    "- Revise them rather than restating them. A wrong theory that survives because you kept "
    "copying it forward is worse than no theory: it is the single most common way agents lose "
    "this game, clearing level 1 by luck and then failing every later level on the same "
    "misreading.\n"
    "- Omit a label you have nothing new for; do not pad it.\n"
)


# --- Runtime-gated fragments of the blocks above --------------------------------------
# Several lines above describe state the runner only produces under a flag, or a contract it
# only grades under a flag. With `LOCAL_ANALYZER_FRONTIER=0` the action payload carries no
# `untried_here` / `dead_moves_here` at all, and with `LOCAL_ANALYZER_PREDICTION=0` nothing
# reads a `Predict:` line. Leaving that text in is worse than either setting on its own: the
# model spends tokens obeying instructions about fields that will never arrive.
#
# Each entry is a line PREFIX, and `strip_prompt_lines` requires EXACTLY ONE match per prefix.
# That assertion is the point. A gate that quietly stops matching is the specific failure that
# has already cost this project three runs (the frontier's engine-name filter, the
# `batch_index > 0` filter, the compaction test that never reached the trim ceiling), so
# rewording a line above must break loudly here rather than silently leave it in the prompt.

FRONTIER_PROMPT_LINES = (
    "- `last_action_result` also carries a novelty frontier",
    "- Treat `untried_here` as the cheapest source",
)

# Everything we added on top of the shipped prompt that has no runtime switch of its own:
# repeat-state coaching, the mode-discovery rule, and the corrected scoring objective.
# `LOCAL_ANALYZER_PROMPT_EXTRAS=0` removes all of it -- ~750 tokens, 13.8% of the system
# prompt -- which is what an arm reconstructing the older, shorter prompt needs.
EXTRAS_RUNTIME_STATE_LINES = (
    "- The runner fingerprints the interior board",
    "- A `repeat_state` action bought nothing",
    "- Two situations produce repeats.",
    "- If a cardinal move (UP/DOWN/LEFT/RIGHT)",
)

EXTRAS_PYTHON_LINES = (
    "- BUT efficiency stops paying at the baseline.",
    "- What pays is DEPTH.",
    "- Read that as a budget rule:",
)


def strip_prompt_lines(block: str, prefixes: tuple[str, ...]) -> str:
    """Drop whole lines from a prompt block by leading text.

    Raises if any prefix does not match exactly one line, so a stale gate fails at import
    rather than shipping a prompt that still contains what it was meant to remove.
    """
    lines = block.split("\n")
    for prefix in prefixes:
        matches = sum(1 for line in lines if line.startswith(prefix))
        if matches != 1:
            raise AssertionError(
                f"prompt fragment {prefix!r} matched {matches} lines, expected exactly 1"
            )
    return "\n".join(line for line in lines if not line.startswith(prefixes))
