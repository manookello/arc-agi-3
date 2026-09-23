"""Offline performance test for the Claude-backed ARC-AGI-3 agent.

Plays selected games entirely locally against the bundled competition
environment files -- no network, no ARC_API_KEY, no submission risk. Use this
to validate and score the agent before ever touching a real Kaggle
submission.

Examples:
    python run_offline_test.py --games 2 --model haiku
    python run_offline_test.py --game-id wa30 --model sonnet --max-actions 40
    python run_offline_test.py --model haiku --out results_haiku.json
    python run_offline_test.py --solver avo --game-id ls20 --max-actions 200 --out avo.json
"""

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import arc_agi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent.avo.loop import POLICIES, AvoConfig, play_game_avo, play_games  # noqa: E402
from agent.classical_loop import play_game_classical  # noqa: E402
from agent.game_loop import play_game  # noqa: E402

ENV_DIR = Path(__file__).resolve().parent / "data" / "environment_files"
SCORE_CAP = 115.0


def game_score(acts: list, bases: list, levels_completed: int, n_levels: int) -> float:
    """The official per-game score (RHAE), same formula as `tools/run_report.py:36`
    and `arc_agi.scorecard.EnvironmentScoreCalculator`.

    Level i (0-indexed) scores `min(115, (baseline/actions)^2 * 100)` when it was
    completed, weighted by i+1, and the whole game is capped by the weight of the
    levels that actually scored.
    """
    total = 0.0
    total_weight = sum(i + 1 for i in range(n_levels))
    scoring_weight = 0
    for i in range(n_levels):
        if i >= levels_completed or i >= len(acts) or not acts[i]:
            continue
        baseline = bases[i] if bases and i < len(bases) and bases[i] else None
        if baseline is None:
            continue
        level_score = min(SCORE_CAP, (baseline / acts[i]) ** 2 * 100.0)
        if level_score > 0:
            total += level_score * (i + 1)
            scoring_weight += i + 1
    if not total_weight:
        return 0.0
    return min(total / total_weight, scoring_weight / total_weight * 100.0)


def detect_bypass(plays: list) -> bool:
    """Flag a level cleared by hammering one ACTION6 coordinate.

    18 of the 25 public games can be won through an engine bypass at a fixed
    click target. An agent given raw actions and no rules is exactly the thing
    that finds one, and the RHAE it earns that way means nothing -- so it gets
    reported separately rather than quietly counted.
    """
    streak_key = None
    streak = 0
    for p in plays:
        action = p["action"] if isinstance(p, dict) else p.action
        x = p["x"] if isinstance(p, dict) else p.x
        y = p["y"] if isinstance(p, dict) else p.y
        changed = p["board_changed"] if isinstance(p, dict) else p.board_changed
        completed = p["level_completed"] if isinstance(p, dict) else p.level_completed
        if action != "ACTION6":
            streak_key, streak = None, 0
            continue
        key = (x, y)
        if key == streak_key and not changed:
            streak += 1
        else:
            streak_key, streak = key, 1
        if completed and streak >= 3:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--solver",
        choices=["classical", "claude", "avo"],
        default="classical",
        help="classical: no-LLM search agent (zero cost, submittable offline). claude: headless-Claude agent (dev/testing only, not submittable). avo: AVO/VISTA/Tycho-style workspace agent (research arm, not submittable).",
    )
    parser.add_argument("--model", default="haiku", help="Claude model alias (haiku, sonnet, opus) -- used with --solver claude and --solver avo")
    parser.add_argument("--policy", choices=POLICIES, default="trigger", help="World-model policy (--solver avo). trigger: harness repairs the model on verification failure. single: the agent repairs its own. no_world_model: control rung, no verifier.")
    parser.add_argument("--no-supervisor", action="store_true", help="Disable the stagnation supervisor (--solver avo)")
    parser.add_argument("--concurrency", type=int, default=1, help="Games to play at once (--solver avo). The GPU serves one request per game, so this is what keeps it busy; the first full Kaggle run played sequentially and used a quarter of the token budget.")
    parser.add_argument("--no-planner", action="store_true", help="Disable tier 3, the harness searching world_model.py and executing the plan at zero tokens per action (--solver avo). This is the control arm.")
    parser.add_argument("--no-shadow", action="store_true", help="Disable shadow planning, which records what tier 3 would have done without spending actions on it (--solver avo)")
    parser.add_argument("--segment-actions", type=int, default=25, help="Actions of agent autonomy per segment (--solver avo)")
    parser.add_argument("--effort", default=None, help="Reasoning effort for the agent session (low/medium/high/xhigh/max) (--solver avo)")
    parser.add_argument("--workspace", default=None, help="Directory to build per-game agent workspaces in (--solver avo). Defaults to a temp dir.")
    parser.add_argument("--max-actions", type=int, default=80, help="Action cap per game")
    parser.add_argument("--games", type=int, default=None, help="Play only the first N discovered games")
    parser.add_argument(
        "--env-dir",
        default=None,
        help=(
            "environment_files directory to play. Defaults to the bundled competition 25. "
            "Point it at the ARC-Interactive community set (kaggle datasets download "
            "poonszesen/arc-interactive-community) for 252 games / 832 levels -- the bundled 25 "
            "are saturated (all beatable by non-intelligent play, 18 via an ACTION6(0,0) engine "
            "bypass) and their mean score is ANTI-correlated with the leaderboard at r = -0.617, "
            "so they are a poor pre-submission gate. The scored rerun plays 110 unseen games."
        ),
    )
    parser.add_argument("--game-id", default=None, help="Play only games whose id starts with this prefix")
    parser.add_argument("--out", default=None, help="Write full JSON results to this path")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-turn logging")
    parser.add_argument("--debug-prompts", default=None, help="Directory to dump full per-turn prompts into (--solver claude only)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    env_dir = Path(args.env_dir) if args.env_dir else ENV_DIR
    if not env_dir.is_dir():
        raise SystemExit(f"--env-dir does not exist: {env_dir}")
    arcade = arc_agi.Arcade(
        operation_mode=arc_agi.OperationMode.OFFLINE,
        environments_dir=str(env_dir),
    )
    envs = arcade.get_environments()
    game_ids = [e.game_id for e in envs]
    baselines = {e.game_id: list(e.baseline_actions or []) for e in envs}

    if args.game_id:
        game_ids = [g for g in game_ids if g.startswith(args.game_id)]
    if args.games:
        game_ids = game_ids[: args.games]

    if not game_ids:
        print("No matching games found.")
        return

    if args.solver == "classical":
        solver_desc = "no-LLM search"
    elif args.solver == "avo":
        solver_desc = (f"model={args.model!r}, policy={args.policy!r}, "
                       f"supervisor={not args.no_supervisor}, "
                       f"tier3={'off (CONTROL)' if args.no_planner else 'on'}")
    else:
        solver_desc = f"model={args.model!r}"
    print(f"Testing {len(game_ids)} game(s) with solver={args.solver!r} ({solver_desc}), max_actions={args.max_actions}")
    print("Games:", ", ".join(game_ids))
    print()

    workspace_root = Path(args.workspace) if args.workspace else Path(tempfile.mkdtemp(prefix="avo_"))
    if args.solver == "avo":
        workspace_root.mkdir(parents=True, exist_ok=True)
        print(f"Agent workspaces: {workspace_root}\n")

    results = []

    if args.solver == "avo" and args.concurrency > 1:
        # Play them all at once. The runner's per-game loop below is kept for
        # concurrency=1 so the sequential path stays exactly as it was.
        cfg = AvoConfig(
            policy=args.policy,
            supervisor=not args.no_supervisor,
            planner=not args.no_planner,
            shadow_planner=not args.no_shadow,
            model=args.model,
            effort=args.effort,
            max_actions=args.max_actions,
            segment_actions=args.segment_actions,
        )
        results = play_games(
            arcade, game_ids, workspace_root, cfg,
            baselines=baselines, concurrency=args.concurrency,
            verbose=not args.quiet,
        )
        for r in results:
            base = baselines.get(r.game_id, [])
            r.rhae = game_score(r.actions_per_level, base, r.levels_completed, len(base))
            r.bypass = detect_bypass(r.plays)
            status = "WIN" if r.win else r.final_state
            print(f"{r.game_id:30s} {status:12s} levels_completed={r.levels_completed:<3d} "
                  f"actions={r.actions_taken:<3d} rhae={r.rhae:6.2f}"
                  + (f"  ERROR: {r.error}" if r.error else ""))
        game_ids = []

    for gid in game_ids:
        if args.solver == "classical":
            r = play_game_classical(
                arcade,
                gid,
                max_actions=args.max_actions,
                verbose=not args.quiet,
            )
        elif args.solver == "avo":
            r = play_game_avo(
                arcade,
                gid,
                workspace_root / gid,
                config=AvoConfig(
                    policy=args.policy,
                    supervisor=not args.no_supervisor,
                    planner=not args.no_planner,
                    shadow_planner=not args.no_shadow,
                    model=args.model,
                    effort=args.effort,
                    max_actions=args.max_actions,
                    segment_actions=args.segment_actions,
                ),
                baselines=baselines.get(gid, []),
                verbose=not args.quiet,
            )
        else:
            r = play_game(
                arcade,
                gid,
                model=args.model,
                max_actions=args.max_actions,
                verbose=not args.quiet,
                debug_dir=Path(args.debug_prompts) if args.debug_prompts else None,
            )
        results.append(r)
        status = "WIN" if r.win else r.final_state
        extra = ""
        if args.solver == "avo":
            base = baselines.get(gid, [])
            r.rhae = game_score(r.actions_per_level, base, r.levels_completed, len(base))
            r.bypass = detect_bypass(r.plays)
            extra = f" rhae={r.rhae:6.2f}" + ("  [BYPASS]" if r.bypass else "")
        print(
            f"{gid:30s} {status:12s} levels_completed={r.levels_completed:<3d} "
            f"actions={r.actions_taken:<3d} cost=${r.total_cost_usd:.4f} "
            f"time={r.elapsed_s:.1f}s{extra}"
            + (f"  ERROR: {r.error}" if r.error else "")
        )

    total_cost = sum(r.total_cost_usd for r in results)
    wins = sum(1 for r in results if r.win)
    avg_levels = sum(r.levels_completed for r in results) / len(results)
    print()
    print(f"--- Summary: {wins}/{len(results)} won, avg levels_completed={avg_levels:.2f}, total cost=${total_cost:.4f} ---")

    if args.solver == "avo":
        clean = [r for r in results if not r.bypass]
        total_actions = sum(r.actions_taken for r in results)
        mean_rhae = sum(r.rhae for r in results) / len(results)
        print(
            f"    RHAE mean={mean_rhae:.2f} over {len(results)} game(s), "
            f"{total_actions} environment actions, {sum(r.wm_checks for r in results)} free world-model checks"
        )

        # The metrics the design is actually judged on. Score is far too noisy to
        # read at n=1 (final_score sd ~3.73); the causal chain runs
        # tokens/action -> actions -> depth -> score, so watch the front of it.
        tokens = sum(r.tokens_generated for r in results)
        by_tier = {}
        for r in results:
            for tier, n in r.actions_by_tier.items():
                by_tier[tier] = by_tier.get(tier, 0) + n
        free = by_tier.get(3, 0)
        turns = sum(s.turns or 0 for r in results for s in r.segments)
        print(f"    tokens/action      : {tokens / max(1, total_actions):8.0f}   "
              f"(control 1252; ~193 needed for full clears on 110 games)")
        print(f"    turns/action       : {turns / max(1, total_actions):8.1f}   "
              f"(first Kaggle probe: 10.5 -- this moves before tokens/action does)")
        print(f"    free actions (T3)  : {free:8d}   "
              f"({100 * free / max(1, total_actions):.0f}% of all actions, costing no inference)")
        print(f"    actions by tier    : {dict(sorted(by_tier.items(), reverse=True))}")
        print(f"    plans executed     : {sum(r.plans_executed for r in results):8d}   "
              f"diverged {sum(r.plan_divergences for r in results)}, "
              f"no-plan {sum(r.planner_failures for r in results)}")

        # What Tier 3 would have done. If it never fired, this is the difference
        # between "the harness is wrong" and "this model cannot write a world
        # model" -- which decides what to do next.
        sp = sum(r.shadow_plans for r in results)
        hits = sum(r.shadow_hits for r in results)
        misses = sum(r.shadow_misses for r in results)
        graded = hits + misses
        print(f"    shadow plans found : {sp:8d}   "
              f"graded {graded} ({hits} right, {misses} wrong"
              + (f", {100 * hits / graded:.0f}% accurate)" if graded else ")"))
        # Tier 2's mechanism check. Near-zero checks means the tier never fired and
        # the run is silent about it, whatever the score did.
        checks = sum(r.sortie_checks for r in results)
        print(f"    tier-2 checks      : {checks:8d}   "
              f"matched {sum(r.sortie_matches for r in results)}, "
              f"halted {sum(r.sortie_halts for r in results)}, "
              f"refused {sum(r.sortie_refusals for r in results)}; lifted by edit "
              f"{sum(r.sortie_lifted_by_edit for r in results)} / by grace "
              f"{sum(r.sortie_lifted_by_grace for r in results)}")
        blockers = [r.shadow_last.get("blocked_by") for r in results if r.shadow_last]
        if blockers:
            counts = {b: blockers.count(b) for b in set(blockers)}
            print(f"    tier-3 blocked by  : {counts}")
        if len(clean) != len(results):
            bypassed = [r.game_id for r in results if r.bypass]
            clean_mean = sum(r.rhae for r in clean) / len(clean) if clean else 0.0
            print(f"    !! {len(results) - len(clean)} game(s) look like an engine bypass: {', '.join(bypassed)}")
            print(f"    RHAE excluding bypasses = {clean_mean:.2f} over {len(clean)} game(s) -- this is the honest number")

    if args.out and args.solver == "avo":
        Path(args.out).write_text(json.dumps([r.to_dict() for r in results], indent=2))
        print(f"Wrote detailed results to {args.out}")
    elif args.out:
        payload = [
            {
                "game_id": r.game_id,
                "final_state": r.final_state,
                "win": r.win,
                "levels_completed": r.levels_completed,
                "win_levels": r.win_levels,
                "actions_taken": r.actions_taken,
                "total_cost_usd": r.total_cost_usd,
                "elapsed_s": r.elapsed_s,
                "error": r.error,
                "turns": [
                    {
                        "action": t.action,
                        "reason": t.reason,
                        "state_after": t.state_after,
                        "levels_completed_after": t.levels_completed_after,
                        "cost_usd": t.cost_usd,
                        "duration_ms": t.duration_ms,
                        "error": t.error,
                    }
                    for t in r.turns
                ],
            }
            for r in results
        ]
        Path(args.out).write_text(json.dumps(payload, indent=2))
        print(f"Wrote detailed results to {args.out}")


if __name__ == "__main__":
    main()
