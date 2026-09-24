"""Read an AVO run in its pre-registered order: health, mechanism, then outcome.

Usage: `python tools/avo_run_report.py data/run_traces/avo_tier2_v2/avo_results.json`

The order matters and is the point of this file. `avo_tier2_v1` scored 2 levels, and the number meant
nothing: 24 of 25 games had ended on one slow reply. So:

1. health -- did games end by error, did segments time out? If yes, stop reading: the run is broken.
2. mechanism -- did Tier 2, Tier 3, the playbook distillation and the HUD note actually fire?
   A mechanism that did not fire leaves the outcome silent about it.
3. outcome -- levels against the control (baseline3x_v23, 30.7/pass), then the supporting rates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONTROL_LEVELS = 30.7          # baseline3x_v23, 33/30/29
PASS_AT, KILL_BELOW = 26, 20   # pre-registered 2026-09-23


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rs = json.loads(args.results.read_text(encoding="utf-8"))
    S = lambda k: sum((r.get(k) or 0) for r in rs)
    acts = S("actions_taken")

    print(f"=== {args.results.parent.name}: {len(rs)} games")
    print("--- 1. health")
    errors = {r["game_id"][:4]: r["error"] for r in rs if r.get("error") and r["error"] != "out of time"}
    print(f"  games ended by error : {len(errors)}  {dict(list(errors.items())[:6])}")
    print(f"  segment timeouts     : {S('segment_timeouts')}   reply truncations: {S('reply_truncations')}")
    minutes = sorted(round((r.get("elapsed_s") or 0) / 60) for r in rs)
    print(f"  game minutes         : min {minutes[0]}  median {minutes[len(minutes) // 2]}  max {minutes[-1]}")
    healthy = not errors
    print(f"  VERDICT: {'healthy' if healthy else 'BROKEN -- the outcome below is not evidence'}")

    print("--- 2. mechanism")
    by_tier = {}
    for r in rs:
        for tier, n in (r.get("actions_by_tier") or {}).items():
            by_tier[tier] = by_tier.get(tier, 0) + n
    t2_games = sum(1 for r in rs if (r.get("sortie_checks") or 0) > 0)
    trusts = [max([s.get("wm_trust") or 0 for s in r.get("segments", [])] or [0]) for r in rs]
    print(f"  actions by tier      : {dict(sorted(by_tier.items(), reverse=True))}")
    print(f"  max trust per game   : {dict(sorted({t: trusts.count(t) for t in set(trusts)}.items()))}")
    print(f"  tier-2               : {S('sortie_checks')} checks on {t2_games} games (bar 5); matched "
          f"{S('sortie_matches')}, halted {S('sortie_halts')}, refused {S('sortie_refusals')}, lifted by "
          f"edit {S('sortie_lifted_by_edit')} / grace {S('sortie_lifted_by_grace')}")
    print(f"  tier-3               : {S('plans_executed')} plans, {S('plan_divergences')} diverged, "
          f"{S('planner_failures')} no-plan")
    print(f"  playbook             : {S('distillations')} distillations, {S('compactions')} compactions")
    print(f"  hud-only notes       : {S('hud_only_notes')}")
    print(f"  fallback actions     : {S('fallback_actions_used')} of {acts}")

    print("--- 3. outcome")
    levels = S("levels_completed")
    verdict = ("no verdict (run broken)" if not healthy
               else "no verdict on Tier 2 (fired on < 5 games)" if t2_games < 5
               else "PASS -> replicate once" if levels >= PASS_AT
               else "KILL" if levels < KILL_BELOW else "between gates -> inconclusive")
    print(f"  levels               : {levels}  (control {CONTROL_LEVELS}/pass; pass >= {PASS_AT}, "
          f"kill < {KILL_BELOW})  games scoring {sum(1 for r in rs if r.get('levels_completed'))}")
    turns = sum((s.get("turns") or 0) for r in rs for s in r.get("segments", []))
    dead = sum(1 for r in rs for p in r.get("plays", []) if not p.get("board_changed"))
    print(f"  actions {acts}   tokens/action {S('tokens_generated') / max(1, acts):.0f}   "
          f"turns/action {turns / max(1, acts):.2f}   dead-action rate {100 * dead / max(1, acts):.1f}%")
    print(f"  VERDICT: {verdict}")
    print("--- per game (levels desc)")
    for r in sorted(rs, key=lambda r: (-(r.get("levels_completed") or 0), r["game_id"])):
        print("  %-5s lv %d/%-2d acts %4d  t2 %3d/%-2d  t3 %2d  distil %2d  %s"
              % (r["game_id"][:4], r.get("levels_completed") or 0, r.get("win_levels") or 0,
                 r.get("actions_taken") or 0, r.get("sortie_checks") or 0, r.get("sortie_halts") or 0,
                 r.get("plans_executed") or 0, r.get("distillations") or 0, (r.get("error") or "")[:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
