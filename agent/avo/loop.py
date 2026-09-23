"""The core agent loop: inspect context -> plan -> implement -> evaluate ->
diagnose -> repair.

Nothing in here knows what ARC-AGI-3 is or what Claude is. It knows there is an
external interface actions go through, a model that reasons, a workspace that
persists, and a verifier that says whether the model's beliefs survive contact
with the record. Change the domain or the feedback channel and this file should
not need to move.
"""

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence

from .context import build_builder_prompt, build_seed_prompt
from .env import ActionRejected, ArcEnvAdapter
from ..classical_solver import ClassicalSolver
from .goals import action_candidates, induce
from .lineage import Lineage
from .model_claude import ClaudeSession, SessionResult, system_prompt
from .observation import Observation, diff_text, mask_hud
from .planner import diverged, plan_actions, predict_step
from .supervisor import Supervisor
from .verifier import Report, Watcher, verify, verify_and_write
from .workspace import PlayRecord, PlayServer, Workspace

logger = logging.getLogger("avo.loop")

# The three rungs of Tycho's ladder that this harness implements. `orchestrator`
# (the agent invoking the builder when it judges it useful) is deliberately left
# out: it is `single` plus a decision the agent already can make in prose.
POLICIES = ("no_world_model", "single", "trigger")


BACKENDS = ("claude", "vllm")


@dataclass
class AvoConfig:
    policy: str = "trigger"
    supervisor: bool = True
    verify: bool = True
    backend: str = "claude"
    model: str = "sonnet"
    base_url: Optional[str] = None
    effort: Optional[str] = None
    max_actions: int = 200
    segment_actions: int = 25
    segment_timeout_s: float = 900.0
    builder_timeout_s: float = 600.0
    max_segments: int = 40
    replace_system_prompt: bool = True
    # A segment that spends no actions bought nothing. A few in a row means the
    # agent has stopped playing, and every further one is a full inference call
    # for no return -- across 110 games that is hours of GPU time.
    # An idle segment no longer ends the game -- the harness plays instead.
    #
    # This guard used to terminate after 3 segments with no action, and in the
    # first full run it ended **22 of 25 games** after 5-14 actions each, for a
    # final score of zero. It was calibrated when a segment cost a full inference
    # budget; with turns capped at 8 an idle segment is ~500 tokens, so stopping
    # the game is far more expensive than tolerating it.
    #
    # Instead: fall back to the no-LLM novelty search in agent/classical_solver.py
    # for a few actions. Zero tokens, keeps the clock productive, and hands
    # control back to the model with fresh evidence to look at.
    fallback_actions: int = 8
    # Turns a repair segment may spend. It buys no actions, so it is capped
    # tighter than play; see model_vllm.MAX_TURNS_REPAIR.
    repair_max_turns: int = 5
    # Tier 3: let the harness search the world model and execute what it finds.
    # This is the only mechanism that lowers tokens-per-action rather than moving
    # tokens around, so it is on by default; turning it off reproduces the
    # baseline, which is what the instrument test needs.
    planner: bool = True
    # Send the board as a PNG alongside the text grid (vLLM backend only).
    #
    # Prefill is 84.1% of this run's token work and the image cache hits at 93.1%
    # where the text prefix cache hits at 33.7%, so this is the first lever aimed
    # at the dominant cost rather than at decode, window size or thinking budget.
    # Declared as a flag so it can be ablated without a rebuild -- undeclared
    # levers are how runs get wasted.
    vision: bool = True
    # One environment action per model turn, VISTA's cycle: observe, reason, act,
    # and the frame that comes back is the next observation. Anything queued
    # behind the action is refused, because it was chosen against a board that no
    # longer exists.
    #
    # This is a real cost, not a free win. AVO's unmetered loop lets one turn
    # commit a whole sequence, and Corvid averages 2.12 actions per turn; metering
    # trades that away for a fresh look before every action. VISTA could afford it
    # on Opus 5.0 at 302 actions per game -- we get about 93 -- so it is declared
    # as a flag and measured, not assumed.
    meter_actions: bool = False
    # Qwen3.8's thinking mode.
    #
    # `VLLMSession` defaulted this to False and nothing ever set it, while the
    # comment beside the request builder said "Left ON by default: it matches the
    # control config". The comment was right about what we want and the code was
    # doing the opposite, so every AVO run so far has been a non-thinking harness
    # measured against a thinking Corvid: v16 spent 262 tokens per action against
    # Corvid's 1,308 and completed 4 levels against 26.
    #
    # That is not a small confound. `reasoning_low_v1` cut tokens/action by 51%
    # and lost 19% of its levels; this was an 80% cut.
    thinking: bool = True
    plan_max_nodes: int = 20000
    plan_max_depth: int = 40
    plan_timeout_s: int = 25
    plan_max_actions: int = 30
    divergence_tolerance: int = 0
    # Tier 2, "the sortie". Once the model earns trust 2, every action the agent
    # takes is held to what `world_model.py` predicted for it, and the first
    # mismatch halts play until the agent revises the model -- so a wrong
    # assumption costs one action instead of the rest of a committed batch.
    # `verifier.trust()` has defined Tier 2 since the first run; until this flag
    # the loop only branched on `tier >= 3`, so trust 2 silently ran as Tier 1.
    sortie: bool = True
    # Refused actions allowed before the halt lifts without an edit. The agent
    # may be right that the model is irrelevant to its next move; an unbounded
    # halt would let one stubborn turn stall the game.
    sortie_grace: int = 2
    # Flag diffs whose only changes are in the HUD band, in everything the agent
    # reads (play.py output, last_change.txt). Annotation, never masking.
    hud_note: bool = True
    # Before compacting the conversation, give the agent one uncharged turn to
    # write what it knows into GUIDE.md (working model) and WORKING.md (plans,
    # ruled-out hypotheses) -- the "playbook" -- so the reseed loses nothing.
    distill: bool = True
    # Run the planner at Tier 1/2 without executing it, purely to record what it
    # would have done. Costs no actions and no tokens; it is what tells a run
    # where Tier 3 never fires whether the harness or the model was the blocker.
    shadow_planner: bool = True
    # Wall clock. A 110-game scored rerun has a hard runtime budget, so a game
    # that stops making progress has to be abandoned rather than allowed to eat
    # the games behind it.
    max_seconds_per_game: Optional[float] = None
    deadline: Optional[float] = None

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {self.policy!r}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        # `no_world_model` is the control rung: no verifier, so no repair either.
        if self.policy == "no_world_model":
            self.verify = False

    def time_left(self, started: float) -> Optional[float]:
        """Seconds until this game must stop, across both budgets."""
        limits = []
        if self.max_seconds_per_game is not None:
            limits.append(started + self.max_seconds_per_game - time.time())
        if self.deadline is not None:
            limits.append(self.deadline - time.time())
        return min(limits) if limits else None

    def out_of_time(self, started: float) -> bool:
        left = self.time_left(started)
        return left is not None and left <= 0


@dataclass
class SegmentLog:
    index: int
    kind: str  # "play" | "repair" | "plan"
    actions_before: int
    actions_after: int
    levels_completed: int
    ok: bool
    turns: int
    cost_usd: float
    duration_ms: int
    directive: Optional[str] = None
    wm_accuracy: Optional[float] = None
    wm_coverage: Optional[float] = None
    error: Optional[str] = None
    tier: int = 1
    tokens: int = 0
    plan_goal: Optional[str] = None
    plan_length: int = 0
    diverged_at: Optional[int] = None
    # What the model *earned*, as distinct from `tier`, which is what the loop
    # actually ran. The two differ whenever the gate refuses a good model, and
    # the first run had no way to tell those apart: it recorded 0 tier-2
    # segments, which read as "no model was ever that good" when the truth is
    # that `loop.py` only branches on `tier >= 3` and trust 2 falls through to
    # Tier 1 unrecorded.
    wm_trust: Optional[int] = None
    wm_degenerate: Optional[str] = None
    wm_goal_directed: Optional[bool] = None


def _divergence_note(step_index: int, total: int, step: dict,
                     predicted_grid, actual_grid, rejected: str = "") -> list:
    """What to tell the agent when the harness's plan stopped matching reality.

    Tier 3 spends real environment actions on the model's own predictions, so a
    divergence is the most informative failure the agent can be handed -- and
    until now it was the one failure it was never told about. `diverged_at` went
    into a run artifact and nowhere else.
    """
    coords = f"({step.get('x')},{step.get('y')})" if step.get("x") is not None else ""
    head = [
        "",
        "## Your plan diverged",
        "",
        f"The harness searched `world_model.py`, found a {total}-step plan and executed it. "
        f"It stopped at step {step_index + 1}, **{step['action']}{coords}**.",
        "",
    ]
    if rejected:
        return head + [
            f"The environment refused that action: `{rejected}`. Your model proposed a move "
            "the game does not accept, so `actions(state)` is offering something that does "
            "not exist. Narrow it.",
        ]
    if predicted_grid is None:
        return head + ["Your model declined to predict this step, so the plan ran blind past it."]
    detail = diff_text(mask_hud(predicted_grid), mask_hud(actual_grid), max_cells=12)
    return head + [
        f"Predicted board vs. what actually happened (HUD masked): {detail}",
        "",
        "The remaining steps were abandoned and those actions are spent. This transition is "
        "now in your evidence -- fix it before anything else, because a model accurate enough "
        "to earn planning and wrong here is the expensive failure mode.",
    ]


def _sortie_note(action: str, x, y, predicted_grid, actual_grid) -> str:
    """What the agent reads the moment its own world model is falsified live."""
    coords = f"({x},{y})" if x is not None else ""
    detail = diff_text(mask_hud(predicted_grid), mask_hud(actual_grid), max_cells=12)
    return "\n".join([
        "",
        f"HALT -- `world_model.py` predicted a different result for {action}{coords}.",
        f"Predicted vs. actual (HUD masked): {detail}",
        "Play is paused: further actions are refused, unscored, until you save a revised "
        "`world_model.py` that accounts for this transition. It is already in evidence/, "
        "and report.md will score your fix against it.",
    ])


def _wm_fields(report) -> dict:
    """The world-model columns of a `SegmentLog`.

    One helper so the three construction sites cannot disagree about what a
    segment records about the model that produced it.
    """
    if report is None:
        return {}
    return {
        "wm_accuracy": report.accuracy,
        "wm_coverage": report.coverage,
        "wm_trust": report.trust(),
        "wm_degenerate": report.degenerate,
        "wm_goal_directed": report.goal_directed,
    }


@dataclass
class AvoResult:
    """Everything needed to score the run, including `actions_per_level`, which
    the RHAE formula needs and `GameResult` does not carry."""

    game_id: str
    policy: str = "trigger"
    final_state: str = "NOT_PLAYED"
    win: bool = False
    levels_completed: int = 0
    win_levels: int = 0
    actions_taken: int = 0
    actions_per_level: list = field(default_factory=list)
    total_cost_usd: float = 0.0
    elapsed_s: float = 0.0
    segments: list = field(default_factory=list)
    plays: list = field(default_factory=list)
    wm_checks: int = 0
    wm_final_accuracy: Optional[float] = None
    wm_final_coverage: Optional[float] = None
    workspace: str = ""
    error: Optional[str] = None

    # Filled in by the runner, which is where the game's baselines live.
    rhae: float = 0.0
    bypass: bool = False

    # The metrics this whole design is judged on. Score is far too noisy to read
    # at n=1; the causal chain is tokens/action -> actions -> depth -> score, so
    # gate on the front of that chain.
    tokens_generated: int = 0
    actions_by_tier: dict = field(default_factory=dict)
    plans_executed: int = 0
    plan_divergences: int = 0
    planner_failures: int = 0

    # Shadow planning: what Tier 3 *would* have done, measured without spending
    # an action on it. A run where the model never reaches the trust gate is
    # otherwise silent about whether the design works or only about whether this
    # model can write a world model -- these separate the two.
    shadow_plans: int = 0
    shadow_hits: int = 0
    shadow_misses: int = 0
    shadow_last: dict = field(default_factory=dict)
    fallback_actions_used: int = 0

    # Tier 2's mechanism check, read before any outcome. `sortie_checks` is how
    # often a live action was held to a prediction at all; if it stays near zero
    # the tier never fired and the run says nothing about it.
    sortie_checks: int = 0
    sortie_matches: int = 0
    sortie_halts: int = 0
    sortie_refusals: int = 0
    sortie_lifted_by_edit: int = 0
    sortie_lifted_by_grace: int = 0
    # Segments that ran out of clock. They no longer end the game, so count them:
    # a run where this dominates is still bottlenecked on reply length.
    segment_timeouts: int = 0
    reply_truncations: int = 0
    hud_only_notes: int = 0
    compactions: int = 0
    distillations: int = 0

    @property
    def shadow_accuracy(self) -> float:
        graded = self.shadow_hits + self.shadow_misses
        return self.shadow_hits / graded if graded else 0.0

    @property
    def tokens_per_action(self) -> float:
        return self.tokens_generated / self.actions_taken if self.actions_taken else 0.0

    @property
    def turns_per_action(self) -> float:
        """Model turns spent per environment action.

        The first Kaggle probe ran at 10.5 (21 turns, 2 actions). This is the
        number that decides whether the run is viable at all, and it moves before
        tokens/action does.
        """
        turns = sum(getattr(s, "turns", 0) or 0 for s in self.segments)
        return turns / self.actions_taken if self.actions_taken else 0.0

    @property
    def free_action_share(self) -> float:
        """Fraction of environment actions that cost no inference at all."""
        free = self.actions_by_tier.get(3, 0)
        return free / self.actions_taken if self.actions_taken else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["segments"] = [asdict(s) if not isinstance(s, dict) else s for s in self.segments]
        d["plays"] = [asdict(p) if not isinstance(p, dict) else p for p in self.plays]
        return d


def play_games(
    arcade: Any,
    game_ids: Sequence[str],
    workspace_root: Path,
    config: Optional[AvoConfig] = None,
    baselines: Optional[dict] = None,
    concurrency: int = 1,
    deadline: Optional[float] = None,
    seed: int = 0,
    verbose: bool = True,
    on_result: Optional[Any] = None,
) -> list:
    """Play many games, optionally at once.

    The first full run played them **sequentially**: the vLLM log showed
    `Running: 1 reqs` throughout, against Corvid's 25, and the run consumed
    675K of a ~2.8M token budget -- a quarter of the GPU. Games are I/O-bound on
    the HTTP call to the server, so threads are enough; the GIL is released in
    `urllib` and in every `subprocess` the verifier and planner spawn.

    Wall clock is divided by *waves* rather than by games, matching the guard in
    the Corvid notebook: with `concurrency` games in flight, a set of N games
    takes ceil(N / concurrency) waves, and each game may use the whole wave.
    """
    config = config or AvoConfig()
    baselines = baselines or {}
    ids = list(game_ids)
    if not ids:
        return []

    slots = max(1, int(concurrency))
    waves = -(-len(ids) // slots)
    per_game = None
    if deadline is not None:
        per_game = max(60.0, (deadline - time.time()) / waves)
    if verbose:
        logger.info("%d game(s) / %d slot(s) = %d wave(s); per-game budget %s",
                    len(ids), slots, waves,
                    f"{per_game:.0f}s" if per_game else "unbounded")

    # arc_agi.Arcade is not documented as thread-safe and `make()` execs the
    # game module on first use, so construction is serialised. Play is not.
    env_lock = threading.Lock()
    results: list = []
    results_lock = threading.Lock()

    def run_one(game_id: str) -> None:
        cfg = replace(config, max_seconds_per_game=per_game, deadline=deadline)
        try:
            r = play_game_avo(arcade, game_id, Path(workspace_root) / game_id, cfg,
                              baselines=baselines.get(game_id, []), seed=seed,
                              verbose=verbose, env_lock=env_lock)
        except Exception as exc:
            logger.exception("[%s] crashed", game_id)
            r = AvoResult(game_id=game_id, policy=config.policy, error=f"crashed: {exc}")
        with results_lock:
            results.append(r)
        if on_result is not None:
            on_result(r)

    if slots == 1:
        for gid in ids:
            run_one(gid)
    else:
        with ThreadPoolExecutor(max_workers=slots) as pool:
            list(pool.map(run_one, ids))

    order = {g: i for i, g in enumerate(ids)}
    results.sort(key=lambda r: order.get(r.game_id, 0))
    return results


def _build_session(root: Path, config: AvoConfig) -> Any:
    """Pick the reasoning backend. The loop never learns which it got."""
    if config.backend == "vllm":
        from .model_vllm import DEFAULT_BASE_URL, VLLMSession
        from .model_vllm import system_prompt as vllm_system_prompt

        return VLLMSession(
            root,
            model=config.model,
            base_url=config.base_url or DEFAULT_BASE_URL,
            thinking=config.thinking,
            distill=config.distill,
            system_prompt=vllm_system_prompt(
                world_model=config.verify,
                vision=config.vision,
                meter_actions=config.meter_actions,
            ),
        )
    return ClaudeSession(
        root,
        model=config.model,
        effort=config.effort,
        replace_system_prompt=config.replace_system_prompt,
        system_prompt=system_prompt(world_model=config.verify),
    )


def play_game_avo(
    arcade: Any,
    game_id: str,
    workspace_root: Path,
    config: Optional[AvoConfig] = None,
    baselines: Sequence[int] = (),
    seed: int = 0,
    verbose: bool = True,
    env_lock: Optional[Any] = None,
) -> AvoResult:
    """Play one game end to end."""
    config = config or AvoConfig()
    result = AvoResult(game_id=game_id, policy=config.policy, workspace=str(workspace_root))
    started = time.time()

    try:
        # Serialised when games run concurrently: `make()` execs the game module
        # on first use and Arcade makes no thread-safety promise. Only
        # construction is guarded -- play runs in parallel.
        if env_lock is not None:
            with env_lock:
                env = ArcEnvAdapter(arcade, game_id, seed=seed)
        else:
            env = ArcEnvAdapter(arcade, game_id, seed=seed)
    except ActionRejected as exc:
        result.error = str(exc)
        return result

    workspace = Workspace(Path(workspace_root), game_id, world_model=config.verify)
    workspace.hud_note = config.hud_note
    # One chain per game. It outlives level transitions and deaths for the same
    # reason evidence/ does -- what the agent learned about the mechanics is not
    # invalidated by dying.
    lineage = Lineage(workspace.root) if config.verify else None
    # The zero-token player, used whenever the model declines to act. One per
    # game so its novelty table accumulates across the whole game.
    fallback = ClassicalSolver(seed=seed)
    session = _build_session(workspace.root, config)
    supervisor = Supervisor() if config.supervisor else None

    obs = env.observe()
    workspace.record_frame(obs)
    workspace.publish(obs)

    report: Optional[Report] = None
    last_level = obs.levels_completed
    first = True
    idle_segments = 0

    for segment_index in range(config.max_segments):
        if env.won or env.action_count >= config.max_actions:
            break
        if config.out_of_time(started):
            result.error = result.error or "out of time"
            logger.warning("[%s] wall-clock budget exhausted after %d actions",
                           game_id, env.action_count)
            break

        # The engine will not accept anything but RESET here, so spending a model
        # call to be told that would be waste.
        if env.needs_reset:
            obs = _auto_reset(env, workspace, supervisor, verbose)
            if obs is None:
                break
            continue

        # -- Tier 3 first: if the model has earned it, actions are free -------
        if report is not None and config.verify:
            # The harness can supply the goal the model declined to state, so
            # trust is evaluated knowing that.
            report.induced_goal = induce(workspace.evidence_dir).kind != "none"
        tier = report.trust() if (report is not None and config.verify) else 1

        # The supervisor gets a veto. Its stagnation signal is otherwise routed
        # only into the model's prompt -- and Tier 3 does not consult the model,
        # so a plan that loops forever would never be interrupted by the one
        # mechanism built to notice looping. Dropping to Tier 1 puts the model
        # back in the loop *and* delivers the directive to it.
        if supervisor and supervisor.stagnating() and tier >= 3:
            tier = 1
            if verbose:
                logger.info("[%s] supervisor vetoed tier 3: %d stale actions",
                            env.game_id, supervisor.stale_streak)

        if tier >= 3 and config.planner:
            plan_log, plan_report = _run_plan_segment(
                env=env,
                workspace=workspace,
                supervisor=supervisor,
                config=config,
                segment_index=segment_index,
                budget=min(config.max_actions, env.action_count + config.segment_actions * 4),
                result=result,
                started=started,
                verbose=verbose,
                lineage=lineage,
            )
            if plan_log is not None:
                result.segments.append(plan_log)
                report = plan_report or report
                idle_segments = 0
                if env.levels_completed != last_level:
                    last_level = env.levels_completed
                    workspace.reset_working()
                continue
            # No plan available -- fall through and pay for the model.

        # -- 1. inspect context ---------------------------------------------
        directive = supervisor.directive(report, baselines) if supervisor else None
        remaining = config.max_actions - env.action_count
        segment_budget = min(config.segment_actions, remaining)
        prompt = build_seed_prompt(
            env.observe(),
            first=first,
            guide=workspace.read("GUIDE.md"),
            working=workspace.read("WORKING.md"),
            report=report,
            supervisor=supervisor,
            directive=directive,
            baselines=baselines,
            actions_remaining=remaining,
            segment_budget=segment_budget,
        )

        # -- 2/3. plan and implement ----------------------------------------
        segment, report = _run_play_segment(
            env=env,
            workspace=workspace,
            session=session,
            supervisor=supervisor,
            config=config,
            prompt=prompt,
            segment_index=segment_index,
            budget=env.action_count + segment_budget,
            directive=directive,
            result=result,
            verbose=verbose,
            started=started,
            baselines=baselines,
            report_in=report,
            lineage=lineage,
        )
        result.segments.append(segment)
        result.total_cost_usd += segment.cost_usd
        first = False

        if segment.actions_after == segment.actions_before:
            # The model spent a segment without acting. Play on its behalf
            # rather than ending the game -- a zero-token heuristic beats a
            # zero-score forfeit, and the actions it takes become evidence the
            # model can use next segment.
            idle_segments += 1
            spent = _run_fallback_segment(
                env=env,
                workspace=workspace,
                supervisor=supervisor,
                config=config,
                segment_index=segment_index,
                budget=min(config.max_actions, env.action_count + config.fallback_actions),
                result=result,
                started=started,
                fallback=fallback,
                verbose=verbose,
            )
            if spent == 0 and idle_segments >= 6:
                # Neither the model nor the harness can move. That is terminal.
                result.error = result.error or "no action available from model or fallback"
                logger.warning("[%s] %s", game_id, result.error)
                break
        else:
            idle_segments = 0

        # -- 4. evaluate is done in-band by the Watcher; `report` is its verdict.
        # -- 5. diagnose / 6. repair ----------------------------------------
        if supervisor and supervisor.should_repair(report) and config.policy == "trigger":
            supervisor.note_repair(report)
            repair, repaired = _run_repair_segment(
                workspace=workspace,
                session=session,
                config=config,
                report=report,
                segment_index=segment_index,
                env=env,
                result=result,
                verbose=verbose,
                lineage=lineage,
            )
            result.segments.append(repair)
            result.total_cost_usd += repair.cost_usd
            report = repaired or report

        if env.levels_completed != last_level:
            last_level = env.levels_completed
            workspace.reset_working()

        if segment.error and not segment.ok:
            logger.warning("[%s] segment %d failed: %s", game_id, segment_index, segment.error)
            # A timeout is a fact about this segment's clock, not about the game: the
            # fallback has already played above, and the next segment asks again.
            # Ending the game on it is what killed `avo_tier2_v1` -- 24 of 25 games
            # stopped at 20-70 min of a ~125 min budget, each on one slow reply, and
            # the server sat idle for the last two hours. The wall-clock check at
            # the top of the loop still ends a game that is genuinely out of time.
            transient = segment.error.startswith(("TimeoutError", "segment timed out"))
            if segment.actions_after == segment.actions_before and not transient:
                result.error = segment.error
                break
            result.segment_timeouts += int(transient)

    result.final_state = env.state
    result.win = env.won
    result.levels_completed = env.levels_completed
    result.win_levels = env.win_levels
    result.actions_taken = env.action_count
    result.actions_per_level = env.actions_per_level
    result.elapsed_s = time.time() - started
    result.reply_truncations = int(getattr(session, "truncations", 0) or 0)
    result.compactions = int(getattr(session, "compactions", 0) or 0)
    result.distillations = int(getattr(session, "distillations", 0) or 0)
    if report is not None:
        result.wm_final_accuracy = report.accuracy
        result.wm_final_coverage = report.coverage
    return result


# -- phases ------------------------------------------------------------------


def _run_play_segment(
    *,
    env: ArcEnvAdapter,
    workspace: Workspace,
    session: ClaudeSession,
    supervisor: Optional[Supervisor],
    config: AvoConfig,
    prompt: str,
    segment_index: int,
    budget: int,
    directive: Optional[str],
    result: AvoResult,
    verbose: bool,
    started: float = 0.0,
    baselines: Sequence[int] = (),
    report_in: Optional[Report] = None,
    lineage: Optional[Any] = None,
) -> tuple[SegmentLog, Optional[Report]]:
    """One stretch of agent autonomy: it plans, edits, tests and plays until it
    runs out of segment budget or decides it is done for now."""
    before = env.action_count

    shadow = None
    if config.shadow_planner and config.verify:
        shadow = _shadow_probe(env, workspace, config, report_in, result)

    pending_shadow = {"step": shadow}

    # -- Tier 2: hold each live action to the model that earned the tier -----
    # The live report replaces `report_in` as soon as the watcher re-checks, so an
    # edit that loses trust mid-segment also turns the checks off.
    sortie = {"last_grid": env.observe().grid, "halted": False, "mtime": None,
              "refusals": 0, "first_at": None, "rescored": None, "rescored_over": None}
    sortie_enabled = config.sortie and config.verify

    def live_trust() -> int:
        live = getattr(watcher_cm, "report", None)
        # The watcher only re-scores on an edit, so after a live falsification its
        # report is stale until the agent saves. Use the re-score taken at the halt
        # until the watcher has something newer.
        if sortie["rescored"] is not None and live is sortie["rescored_over"]:
            live = sortie["rescored"]
        live = live or report_in
        return live.trust() if live is not None else 1

    def wm_mtime() -> Optional[float]:
        try:
            return workspace.world_model.stat().st_mtime
        except OSError:
            return None

    def gate(action: str, x, y) -> Optional[str]:
        if not sortie["halted"]:
            return None
        if wm_mtime() != sortie["mtime"]:
            sortie["halted"] = False
            result.sortie_lifted_by_edit += 1
            return None
        if sortie["refusals"] >= config.sortie_grace:
            sortie["halted"] = False
            result.sortie_lifted_by_grace += 1
            return None
        sortie["refusals"] += 1
        result.sortie_refusals += 1
        return ("your world model was falsified by your last action and has not been revised. "
                "Save a corrected `world_model.py` first -- see the HALT note above.")

    def on_action(obs: Observation, record: PlayRecord) -> Optional[str]:
        if supervisor:
            supervisor.note(obs, record.action)
        result.plays.append(record)

        before_grid, sortie["last_grid"] = sortie["last_grid"], obs.grid
        tier_now = live_trust() if sortie_enabled else 1
        # Tier 3 never runs here, so a play action is Tier 2 at most.
        tier_now = min(tier_now, 2)
        result.actions_by_tier[tier_now] = result.actions_by_tier.get(tier_now, 0) + 1
        note = None
        # A level crossing changes the scene, which no transition model is asked to
        # predict -- the verifier skips these for the same reason.
        if tier_now >= 2 and not obs.level_completed:
            predicted, _error = predict_step(workspace.root, before_grid, record.action,
                                             x=record.x, y=record.y)
            if predicted is not None:
                result.sortie_checks += 1
                if diverged(predicted, obs.grid, tolerance=config.divergence_tolerance):
                    result.sortie_halts += 1
                    sortie.update(halted=True, mtime=wm_mtime(), refusals=0)
                    # Re-score against the evidence that now includes this miss, so
                    # a model it drops below trust 2 stops being held to at all.
                    # Pure `verify`, never `check_now`: that runs the lineage gate,
                    # which on an unedited model tells the agent its edit was
                    # rejected when it made none.
                    sortie["rescored_over"] = getattr(watcher_cm, "report", None)
                    sortie["rescored"] = verify(workspace.root)
                    if sortie["first_at"] is None:
                        sortie["first_at"] = obs.action_count
                    note = _sortie_note(record.action, record.x, record.y, predicted, obs.grid)
                    if supervisor:
                        # Carries the fact into the next seed prompt, in case this
                        # segment ends before the agent reads the action output.
                        supervisor.pending_divergence = (
                            f"Your world model was falsified live by {record.action} at action "
                            f"{obs.action_count}; see report.md for the transition it got wrong."
                        )
                    if verbose:
                        logger.info("[%s] tier 2 halt at #%d %s", env.game_id,
                                    obs.action_count, record.action)
                else:
                    result.sortie_matches += 1

        # Grade the shadow plan only when the agent independently chose the same
        # action it proposed -- otherwise the predicted frame describes a
        # different move and comparing them would measure nothing.
        step = pending_shadow.pop("step", None)
        if step and step["action"] == record.action and step["x"] == record.x:
            if step["predicted"] is None:
                pass                      # the model declined to predict; not graded
            elif diverged(step["predicted"], obs.grid, tolerance=config.divergence_tolerance):
                result.shadow_misses += 1
            else:
                result.shadow_hits += 1
        if verbose:
            logger.info(
                "[%s] #%d %s%s -> %s lvl=%d%s",
                env.game_id,
                obs.action_count,
                record.action,
                f"({record.x},{record.y})" if record.x is not None else "",
                obs.state,
                obs.levels_completed,
                "" if obs.board_changed else " (no change)",
            )
        return note

    tokens_before = int(getattr(session, "total_tokens", 0) or 0)
    tier_at_start = min(report_in.trust(), 2) if (sortie_enabled and report_in is not None) else 1
    watcher_cm = (Watcher(workspace.root, lineage=lineage) if config.verify
                  else _NullWatcher())
    with PlayServer(env, workspace, on_action=on_action, budget=budget,
                    gate=gate if sortie_enabled else None) as server, watcher_cm as watcher:

        def should_stop() -> bool:
            return (
                server.stop_reason is not None
                or env.action_count >= budget
                or config.out_of_time(started)
            )

        timeout_s = config.segment_timeout_s
        left = config.time_left(started)
        if left is not None:
            timeout_s = max(30.0, min(timeout_s, left))

        def reseed() -> str:
            """Rebuild the opening turn from the workspace.

            This is what makes compaction free: everything durable is on disk,
            so a transcript that has grown too long can be discarded and
            regenerated rather than evicted message by message.
            """
            return build_seed_prompt(
                env.observe(),
                first=False,
                guide=workspace.read("GUIDE.md"),
                working=workspace.read("WORKING.md"),
                report=getattr(watcher, "report", None),
                supervisor=supervisor,
                directive=None,
                baselines=baselines,
                actions_remaining=max(0, budget - env.action_count),
                segment_budget=max(0, budget - env.action_count),
            )

        kwargs = {"should_stop": should_stop}
        if config.backend == "vllm":
            kwargs["reseed"] = reseed
            kwargs["meter_actions"] = config.meter_actions
            if config.vision:
                # Both the opening turn and any reseed carry the current board as
                # an image. `reseed_image` has to be a callable for the same
                # reason `reseed` is: compaction can fire many turns later, by
                # which time the board has moved on.
                kwargs["image_url"] = env.observe().board_image()
                kwargs["reseed_image"] = lambda: env.observe().board_image()
                # And under metering, the frame each action produced becomes the
                # next observation -- otherwise the agent acts, reads a text diff,
                # and acts again without ever seeing the board it now stands on.
                kwargs["observe_image"] = lambda: env.observe().board_image()
        session_result = session.run(prompt, timeout_s=timeout_s, **kwargs)
        report = watcher.check_now() if config.verify else None

    result.wm_checks += getattr(watcher, "checks", 0)
    result.hud_only_notes += server.hud_only_notes
    spent = int(getattr(session, "total_tokens", 0) or 0) - tokens_before
    result.tokens_generated += max(0, spent)
    log = SegmentLog(
        index=segment_index,
        kind="play",
        actions_before=before,
        actions_after=env.action_count,
        levels_completed=env.levels_completed,
        ok=session_result.ok,
        turns=session_result.num_turns,
        cost_usd=session_result.cost_usd,
        duration_ms=session_result.duration_ms,
        directive=directive,
        **_wm_fields(report),
        error=session_result.error,
        tier=tier_at_start,
        tokens=max(0, spent),
        diverged_at=sortie["first_at"],
    )
    return log, report


def _run_repair_segment(
    *,
    workspace: Workspace,
    session: ClaudeSession,
    config: AvoConfig,
    report: Optional[Report],
    segment_index: int,
    env: ArcEnvAdapter,
    result: AvoResult,
    verbose: bool,
    lineage: Optional[Any] = None,
) -> tuple[SegmentLog, Optional[Report]]:
    """The `trigger` rung: the harness, not the agent, decides the model needs
    fixing. No `play` server is running, so this cannot spend an action -- repair
    is paid for in tokens, never in RHAE.
    """
    if verbose:
        logger.info("[%s] harness triggered world-model repair", env.game_id)
    before = env.action_count

    with Watcher(workspace.root, lineage=lineage) as watcher:
        # Repair cannot spend actions, so it gets a tighter turn budget than
        # play. Probe 2 gave 23 turns to two repair segments for zero actions.
        session_result = session.run(
            build_builder_prompt(report),
            timeout_s=config.builder_timeout_s,
            max_turns=config.repair_max_turns,
        )
        after_report = watcher.check_now()

    result.wm_checks += watcher.checks
    log = SegmentLog(
        index=segment_index,
        kind="repair",
        actions_before=before,
        actions_after=env.action_count,
        levels_completed=env.levels_completed,
        ok=session_result.ok,
        turns=session_result.num_turns,
        cost_usd=session_result.cost_usd,
        duration_ms=session_result.duration_ms,
        **_wm_fields(after_report),
        error=session_result.error,
    )
    return log, after_report


def _shadow_probe(
    env: ArcEnvAdapter,
    workspace: Workspace,
    config: AvoConfig,
    report: Optional[Report],
    result: AvoResult,
) -> Optional[dict]:
    """Ask the planner what it would do, without doing it.

    Returns the first step of the plan (and its predicted frame) so the caller
    can grade it later if the agent happens to take the same action. Also records
    *why* Tier 3 is not firing, which is the diagnostic that matters: a model can
    predict transitions perfectly and still be unplannable because it never
    defined `outcome()`, and the verifier alone cannot tell those apart.
    """
    obs = env.observe()
    plan = plan_actions(
        workspace.root,
        obs.grid,
        obs.valid_actions,
        max_nodes=min(4000, config.plan_max_nodes),   # cheaper than the real thing
        max_depth=config.plan_max_depth,
        timeout_s=min(10, config.plan_timeout_s),
        induced=induce(workspace.evidence_dir).payload(),
        candidates=action_candidates(obs.grid, obs.valid_actions),
    )
    trust = report.trust() if report is not None else 1
    result.shadow_last = {
        "trust": trust,
        "found": bool(plan),
        "goal": plan.goal,
        "length": len(plan),
        "error": plan.error,
        "blocked_by": (
            "planner" if trust >= 3 and not plan
            else "trust gate" if not plan or trust < 3
            else None
        ),
    }
    if not plan:
        return None

    result.shadow_plans += 1
    step = plan.actions[0]
    return {
        "action": step["action"],
        "x": step.get("x"),
        "y": step.get("y"),
        "predicted": plan.predicted[0] if plan.predicted else None,
    }


def _run_plan_segment(
    *,
    env: ArcEnvAdapter,
    workspace: Workspace,
    supervisor: Optional[Supervisor],
    config: AvoConfig,
    segment_index: int,
    budget: int,
    result: AvoResult,
    started: float,
    verbose: bool,
    lineage: Optional[Any] = None,
) -> tuple[Optional[SegmentLog], Optional[Report]]:
    """Tier 3: search the world model, then execute what it found.

    Returns `(None, None)` when no plan was available, so the caller falls
    through to the model. Every action here is a real, scored, irreversible
    environment action -- the saving is in the *inference*, not the actions.
    """
    obs = env.observe()
    goal = induce(workspace.evidence_dir)
    plan = plan_actions(
        workspace.root,
        obs.grid,
        obs.valid_actions,
        max_nodes=config.plan_max_nodes,
        max_depth=config.plan_max_depth,
        timeout_s=config.plan_timeout_s,
        induced=goal.payload(),
        candidates=action_candidates(obs.grid, obs.valid_actions),
    )
    if not plan:
        result.planner_failures += 1
        if verbose:
            logger.info("[%s] %s", env.game_id, plan.describe())
        return None, None

    if verbose:
        logger.info("[%s] tier 3: %s", env.game_id, plan.describe())

    before = env.action_count
    steps = plan.actions[: config.plan_max_actions]
    predicted = plan.predicted[: config.plan_max_actions]
    diverged_at: Optional[int] = None
    notes: list = []

    for i, step in enumerate(steps):
        if env.action_count >= budget or config.out_of_time(started) or env.won:
            break
        if env.needs_reset:
            break

        prev_grid = env.observe().grid
        before_idx = workspace._frame_count - 1
        try:
            obs = env.act(step["action"], x=step.get("x"), y=step.get("y"))
        except ActionRejected as exc:
            # The model proposed something the environment will not take. That
            # is a fact about the model, so it belongs in the evidence.
            logger.info("[%s] plan step %d rejected: %s", env.game_id, i, exc)
            diverged_at = i
            notes = _divergence_note(i, len(steps), step, None, None, rejected=str(exc))
            if supervisor:
                supervisor.note_divergence(i, len(steps), step["action"])
            break

        after_idx = workspace.record_frame(obs, env.animation_grids())
        workspace.record_transition(
            before_idx, after_idx, step["action"], step.get("x"), step.get("y"), obs
        )
        workspace.publish(obs, prev_grid=prev_grid)
        record = PlayRecord(
            index=len(result.plays),
            action=step["action"],
            x=step.get("x"),
            y=step.get("y"),
            board_changed=obs.board_changed,
            level_completed=obs.level_completed,
            state=obs.state,
            levels_completed=obs.levels_completed,
        )
        result.plays.append(record)
        result.actions_by_tier[3] = result.actions_by_tier.get(3, 0) + 1
        if supervisor:
            supervisor.note(obs, step["action"])

        if obs.level_completed or env.won or env.needs_reset:
            break

        # The moment reality disagrees with the model, stop spending actions on
        # it. The disagreement is already recorded above, so the next
        # verification will see it and the tier will fall on its own.
        if i < len(predicted) and diverged(
            predicted[i], obs.grid, tolerance=config.divergence_tolerance
        ):
            diverged_at = i
            result.plan_divergences += 1
            notes = _divergence_note(i, len(steps), step, predicted[i], obs.grid)
            if supervisor:
                supervisor.note_divergence(i, len(steps), step["action"])
            if verbose:
                logger.info("[%s] plan diverged at step %d/%d", env.game_id, i + 1, len(steps))
            break

    executed = env.action_count - before
    if executed == 0:
        return None, None

    result.plans_executed += 1
    # Re-check the model against the transitions we just produced. This is the
    # feedback that makes Tier 3 safe: a model that only looked right is now
    # measured against its own predictions being acted on.
    report = (verify_and_write(workspace.root, lineage=lineage, notes=notes)
              if config.verify else None)

    return (
        SegmentLog(
            index=segment_index,
            kind="plan",
            actions_before=before,
            actions_after=env.action_count,
            levels_completed=env.levels_completed,
            ok=True,
            turns=0,
            cost_usd=0.0,
            duration_ms=0,
            **_wm_fields(report),
            tier=3,
            tokens=0,
            plan_goal=plan.goal,
            plan_length=len(steps),
            diverged_at=diverged_at,
        ),
        report,
    )


def _run_fallback_segment(
    *,
    env: ArcEnvAdapter,
    workspace: Workspace,
    supervisor: Optional[Supervisor],
    config: AvoConfig,
    segment_index: int,
    budget: int,
    result: AvoResult,
    started: float,
    fallback: Any,
    verbose: bool,
) -> int:
    """Play with the no-LLM solver when the model declines to act.

    `agent/classical_solver.py` is the novelty-seeking search that has run in
    this repo since the beginning: prefer untried actions from the current board,
    otherwise the least-visited successor, RESET to escape a dead cycle. It costs
    no tokens, so an idle segment becomes progress instead of a forfeit.

    Returns the number of actions actually spent.
    """
    before = env.action_count
    for _ in range(config.fallback_actions):
        if (env.action_count >= budget or env.won or env.needs_reset
                or config.out_of_time(started)):
            break

        grid = env.observe().grid
        valid = env.valid_actions()
        try:
            choice = fallback.choose(grid, valid)
        except Exception:
            logger.exception("fallback solver failed")
            break

        prev_grid = grid
        before_idx = workspace._frame_count - 1
        try:
            kwargs = ({"x": choice.x, "y": choice.y}
                      if choice.action_name == "ACTION6" else {})
            obs = env.act(choice.action_name, **kwargs)
        except ActionRejected as exc:
            logger.info("[%s] fallback action rejected: %s", env.game_id, exc)
            break

        after_idx = workspace.record_frame(obs, env.animation_grids())
        workspace.record_transition(before_idx, after_idx, choice.action_name,
                                    choice.x, choice.y, obs)
        workspace.publish(obs, prev_grid=prev_grid)
        try:
            fallback.record(prev_grid, choice, obs.grid)
        except Exception:
            pass

        result.plays.append(PlayRecord(
            index=len(result.plays), action=choice.action_name, x=choice.x, y=choice.y,
            board_changed=obs.board_changed, level_completed=obs.level_completed,
            state=obs.state, levels_completed=obs.levels_completed,
        ))
        result.actions_by_tier[0] = result.actions_by_tier.get(0, 0) + 1
        if supervisor:
            supervisor.note(obs, choice.action_name)
        if obs.level_completed or env.won:
            break

    spent = env.action_count - before
    if spent and verbose:
        logger.info("[%s] fallback played %d action(s) at zero tokens",
                    env.game_id, spent)
    if spent:
        result.fallback_actions_used += spent
        result.segments.append(SegmentLog(
            index=segment_index, kind="fallback", actions_before=before,
            actions_after=env.action_count, levels_completed=env.levels_completed,
            ok=True, turns=0, cost_usd=0.0, duration_ms=0, tier=0, tokens=0,
        ))
    return spent


def _auto_reset(
    env: ArcEnvAdapter,
    workspace: Workspace,
    supervisor: Optional[Supervisor],
    verbose: bool,
) -> Optional[Observation]:
    """RESET is still a scored action -- it just is not a decision."""
    before_idx = workspace._frame_count - 1
    prev_grid = env.observe().grid
    try:
        obs = env.act("RESET")
    except ActionRejected as exc:
        logger.error("auto-reset failed: %s", exc)
        return None
    after_idx = workspace.record_frame(obs, env.animation_grids())
    workspace.record_transition(before_idx, after_idx, "RESET", None, None, obs)
    workspace.publish(obs, prev_grid=prev_grid)
    if supervisor:
        supervisor.on_level_change(obs.levels_completed)
    workspace.reset_working()
    if verbose:
        logger.info("[%s] auto-RESET -> %s", env.game_id, obs.status_text())
    return obs


class _NullWatcher:
    """Stands in when verification is off, so the `no_world_model` rung runs the
    same code path as the others."""

    checks = 0
    report: Optional[Report] = None

    def __enter__(self) -> "_NullWatcher":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def check_now(self) -> Optional[Report]:
        return None
