"""One-command diagnostics for a Kaggle offline run of the ARC-AGI-3 duck solver.

Answers, in order, the three questions that decide whether a run is worth analysing:

  1. Did the config under test actually take effect? A run whose boot line disagrees with
     the notebook is measuring something other than the change you shipped. This is not
     hypothetical -- version 16 shipped four unvalidated changes at once and the only reason
     they were separable afterwards was the boot line.
  2. What did it score, and WHERE did the score come from? The mean alone has been wrong on
     3 of 3 comparisons against leaderboard ground truth, so the breakdown matters more:
     zero-scoring games, and whether each was STARVED (died near its baseline) or STUCK
     (died far past it). Those need different fixes.
  3. What is the headroom, priced with the real scoring formula?

Scoring is reimplemented here rather than read from `final_score`, and asserted against it,
so a mismatch is caught loudly instead of silently invalidating the counterfactuals.

Usage:
    python tools/run_report.py RUN_DIR [BASELINE_DIR]

Needs only `benchmark.json` (+ the kernel log and `vllm-openai-server.log` if present).
Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Level i (0-indexed) scores min(115,(baseline/actions)^2*100) when completed, weighted i+1.
SCORE_CAP = 115.0


def game_score(acts: list[float], bases: list, levels_completed: int, n_levels: int) -> float:
    """The shipped per-game score. Verified to reproduce `final_score` exactly on 75 games."""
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
    # Final cap: only levels that actually scored count toward the achievable maximum.
    return min(total / total_weight, scoring_weight / total_weight * 100.0)


def load_runs(run_dir: Path) -> list[dict]:
    path = run_dir / "benchmark.json"
    if not path.is_file():
        raise SystemExit(f"no benchmark.json under {run_dir}")
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = data.get("game_runs") or data.get("runs") or []
    return list(runs.values()) if isinstance(runs, dict) else list(runs)


def _acts(run: dict) -> list:
    return list(run.get("actions_per_level") or [])


def _bases(run: dict) -> list:
    return list(run.get("base_actions_per_level") or [])


def _nlevels(run: dict) -> int:
    return int(run.get("number_of_levels") or len(_acts(run)) or 1)


# ---------------------------------------------------------------------------
# 1. Did the config take effect?
# ---------------------------------------------------------------------------
CONFIG_PATTERNS = {
    "vLLM boot line": r"KV cache dtype:\s*(\S+),\s*analyzer context window:\s*(\d+)",
    "analyzer window": r"taaf\.kaggle: analyzer context window = ([^\n,]+)",
    "novelty frontier": r"taaf\.kaggle: novelty frontier = ([^\n]+)",
    "loop mode": r"taaf\.kaggle: loop mode = ([^\n]+)",
    "mid-turn abort": r"taaf\.kaggle: mid-turn abort = ([^\n]+)",
    "cut_loss floor": r"taaf\.kaggle: cut_loss floor = ([^\n]+)",
    "calibration arm": r"taaf\.kaggle: calibration_arm=([^\n]+)",
    "TRUE_SUBMISSION": r"taaf\.kaggle: TRUE_SUBMISSION=([^\n]+)",
}


def _clean(text: str) -> str:
    """Kaggle kernel logs are JSON, so a line runs on into an escaped newline and `"}`.
    Cut at whichever terminator comes first."""
    for terminator in ("\\n", "\\r", '"}', "\n"):
        index = text.find(terminator)
        if index != -1:
            text = text[:index]
    return text.strip().rstrip('",')


def report_config(run_dir: Path) -> None:
    text = ""
    for candidate in sorted(run_dir.glob("*.log")) + sorted(run_dir.glob("*.txt")):
        if candidate.name == "vllm-openai-server.log":
            continue
        try:
            text += candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    server_log = run_dir / "vllm-openai-server.log"
    if server_log.is_file():
        text += server_log.read_text(encoding="utf-8", errors="replace")[:400_000]
    print("\n[1] did the config actually take effect?")
    if not text:
        print("    no kernel log found in this directory - cannot verify")
        return
    for label, pattern in CONFIG_PATTERNS.items():
        found = re.search(pattern, text)
        print(f"    {label:18s} {_clean(found.group(0)) if found else 'NOT FOUND'}")
    trims = re.findall(r"(?:FINAL )?taaf\.ctxtrim: [^\n]+", text)
    print(f"    ctxtrim (final)    {_clean(trims[-1]) if trims else 'NOT FOUND'}")


# ---------------------------------------------------------------------------
# 2. What did it score, and where did the score come from?
# ---------------------------------------------------------------------------
def report_scores(runs: list[dict], label: str) -> dict:
    n = len(runs)
    recorded = [float(r.get("final_score") or 0.0) for r in runs]
    recomputed = [
        game_score(_acts(r), _bases(r), int(r.get("levels_completed") or 0), _nlevels(r))
        for r in runs
    ]
    err = max((abs(a - b) for a, b in zip(recorded, recomputed)), default=0.0)
    levels = sum(int(r.get("levels_completed") or 0) for r in runs)
    actions = sum(sum(_acts(r)) for r in runs)
    zero = [r for r in runs if (r.get("levels_completed") or 0) == 0]
    zero_actions = sum(sum(_acts(r)) for r in zero)

    print(f"\n[2] {label}")
    print(f"    games {n}   mean {sum(recorded)/max(1,n):.3f}   levels {levels}   actions {actions}")
    print(f"    zero-scoring {len(zero)}/{n}, burning {zero_actions}/{actions} actions "
          f"({zero_actions/max(1,actions):.0%}) for 0.00")
    if err > 1e-6:
        print(f"    !! scoring model disagrees with final_score by {err:.4f} - "
              f"counterfactuals below are NOT trustworthy")
    else:
        print(f"    scoring model reproduces final_score exactly (max err {err:.1e})")

    if zero:
        print("\n    zero-scoring games - STARVED (died at/near baseline) vs STUCK (far past it):")
        rows = []
        for r in zero:
            spent = sum(_acts(r))
            base = (_bases(r) or [None])[0]
            ratio = (spent / base) if base else None
            rows.append((ratio if ratio is not None else 99.0, r.get("game_id", "?"), spent, base, ratio))
        for ratio_key, gid, spent, base, ratio in sorted(rows):
            kind = "STARVED" if ratio is not None and ratio <= 2.0 else "STUCK  "
            shown = f"{ratio:.2f}x" if ratio is not None else "  n/a"
            print(f"      {kind} {str(gid)[:14]:14s} {spent:4d} actions  L1 baseline "
                  f"{str(base):>4}  = {shown}")
        starved = sum(1 for _, _, _, b, rt in rows if rt is not None and rt <= 2.0)
        print(f"      -> {starved} starved (buy them actions), {len(zero)-starved} stuck "
              f"(precondition/gating problem)")
    return {"n": n, "mean": sum(recorded) / max(1, n), "levels": levels, "actions": actions}


# ---------------------------------------------------------------------------
# 3. Headroom
# ---------------------------------------------------------------------------
def report_headroom(runs: list[dict]) -> None:
    n = max(1, len(runs))

    def mean_with(transform) -> float:
        return sum(transform(r) for r in runs) / n

    print("\n[3] headroom, priced with the verified scoring formula")

    for k in (1.25, 1.5, 2.0, 3.0):
        val = mean_with(
            lambda r, k=k: game_score(
                [max(1.0, a / k) for a in _acts(r)], _bases(r),
                int(r.get("levels_completed") or 0), _nlevels(r)
            )
        )
        print(f"    efficiency x{k:<5} on completed levels -> {val:.3f}")

    def plus_one_level(r):
        acts, bases = _acts(r), _bases(r)
        lc, nl = int(r.get("levels_completed") or 0), _nlevels(r)
        if 0 < lc < nl and lc < len(bases) and bases[lc]:
            ratio = (acts[lc - 1] / bases[lc - 1]) if bases[lc - 1] else 2.0
            while len(acts) <= lc:
                acts.append(0)
            acts[lc] = max(1.0, bases[lc] * ratio)
            lc += 1
        return game_score(acts, bases, lc, nl)

    print(f"    +1 level at current efficiency        -> {mean_with(plus_one_level):.3f}")

    print("    rescuing zero-scoring games at level 1:")
    for ratio in (1.5, 2.0):
        cells = []
        for count in (3, 5, 8, 11):
            rescued = 0
            total = 0.0
            for r in runs:
                acts, bases = _acts(r), _bases(r)
                lc, nl = int(r.get("levels_completed") or 0), _nlevels(r)
                if lc == 0 and rescued < count and bases and bases[0]:
                    acts, lc = [max(1.0, bases[0] * ratio)], 1
                    rescued += 1
                total += game_score(acts, bases, lc, nl)
            cells.append(f"N={count}: {total/n:.2f}")
        print(f"      at {ratio}x baseline   " + "   ".join(cells))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("baseline_dir", type=Path, nargs="?")
    args = parser.parse_args()

    runs = load_runs(args.run_dir)
    report_config(args.run_dir)
    current = report_scores(runs, f"score breakdown - {args.run_dir.name}")
    report_headroom(runs)

    if args.baseline_dir:
        base_runs = load_runs(args.baseline_dir)
        base = report_scores(base_runs, f"score breakdown - {args.baseline_dir.name} (baseline)")
        print(f"\n[4] {args.run_dir.name} vs {args.baseline_dir.name}")
        for key in ("mean", "levels", "actions"):
            delta = current[key] - base[key]
            if key == "mean":
                print(f"    {key:8s} {base[key]:.3f} -> {current[key]:.3f}   ({delta:+.3f})")
            else:
                print(f"    {key:8s} {base[key]} -> {current[key]}   ({delta:+d})")
        print("\n    Reminder: offline mean was wrong on 3 of 3 comparisons under the old")
        print("    token-bound shape. Gate on tools/dead_action_rate.py, and treat mean as")
        print("    a shape check until the offline->LB correspondence is established.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
