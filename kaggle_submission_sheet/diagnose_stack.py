"""Per-game diagnosis of a stack run against the control runs.

    python kaggle_submission_sheet/diagnose_stack.py <stack_run> <control_run> [<control_run> ...]

For every game: levels in the stack vs each control; requests and median reply tokens (per-game
AGENTFIX_TIMING tags exist since the timing-game-tag patch); throttle naps and minutes slept; how many
chronological sheets were multi-action; and the reply tokens of requests that carried a sheet vs not.
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path


def kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def per_game_levels(run: Path) -> dict:
    bench = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    return {r["game_id"].split("-")[0]: int(r.get("levels_completed") or 0) for r in bench["game_runs"]}


def per_game_log(run: Path) -> dict:
    out: dict[str, dict] = {}
    log = run / "stdout.log"
    if not log.is_file():
        return out
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("AGENTFIX_TIMING chat "):
            d = kv(line)
            g = d.get("state", "?").split("-")[0]
            rec = out.setdefault(g, {"ctok": [], "naps": 0, "slept": 0.0, "chrono": 0, "multi": 0})
            if d.get("ctok", "").isdigit():
                rec["ctok"].append(int(d["ctok"]))
        elif line.startswith("AGENTFIX_EVENT stall "):
            d = kv(line)
            g = d.get("state", "?").split("-")[0]
            rec = out.setdefault(g, {"ctok": [], "naps": 0, "slept": 0.0, "chrono": 0, "multi": 0})
            rec["naps"] += 1
            rec["slept"] += float(d.get("sleep", 0))
        elif line.startswith("AGENTFIX_EVENT chrono game="):
            d = kv(line)
            g = d.get("game", "?").split("-")[0]
            rec = out.setdefault(g, {"ctok": [], "naps": 0, "slept": 0.0, "chrono": 0, "multi": 0})
            rec["chrono"] += 1
            rec["multi"] += int(d.get("actions", "1")) > 1
    return out


def main() -> int:
    stack, controls = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    s_lv, s_log = per_game_levels(stack), per_game_log(stack)
    c_lv = [per_game_levels(c) for c in controls]
    c_log = [per_game_log(c) for c in controls]
    print(f"{'game':5s} {'stack':>5s} {'controls':>12s}  {'req':>4s} {'reply p50':>9s} {'ctrl reply p50':>14s}  "
          f"{'naps':>4s} {'slept':>6s}  {'sheets':>6s} {'multi':>5s}")
    lost, gained = [], []
    for g in sorted(s_lv):
        ctrl = [c.get(g, 0) for c in c_lv]
        rec = s_log.get(g, {"ctok": [], "naps": 0, "slept": 0.0, "chrono": 0, "multi": 0})
        ctrl_ctok = [x for c in c_log for x in c.get(g, {}).get("ctok", [])]
        mark = ""
        if s_lv[g] < min(ctrl):
            mark, _ = "  <- below every control", lost.append(g)
        elif s_lv[g] > max(ctrl):
            mark, _ = "  <- above every control", gained.append(g)
        print(f"{g:5s} {s_lv[g]:5d} {str(ctrl):>12s}  {len(rec['ctok']):4d} "
              f"{(st.median(rec['ctok']) if rec['ctok'] else 0):9.0f} {(st.median(ctrl_ctok) if ctrl_ctok else 0):14.0f}  "
              f"{rec['naps']:4d} {rec['slept'] / 60:5.0f}m  {rec['chrono']:6d} {rec['multi']:5d}{mark}")
    all_s = [x for r in s_log.values() for x in r["ctok"]]
    all_c = [x for c in c_log for r in c.values() for x in r["ctok"]]
    print(f"\nreply tokens p50: stack {st.median(all_s):.0f} vs controls {st.median(all_c):.0f}; "
          f"requests per game p50: stack {st.median(len(r['ctok']) for r in s_log.values()):.0f} vs controls "
          f"{st.median(len(r['ctok']) for c in c_log for r in c.values()):.0f}")
    naps = {g: r for g, r in s_log.items() if r["naps"]}
    print(f"throttled games: {sorted(naps)}; their levels stack {sum(s_lv[g] for g in naps)} vs control means "
          f"{sum(st.mean(c.get(g, 0) for c in c_lv) for g in naps):.1f}")
    print(f"games below every control: {lost}; above every control: {gained}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
