"""Running mean and standard error per arm, plus what the max-display mechanic implies.

Why this exists. Every config decision in this project since 08-01 rests on a single
submission, against a between-run sd of ~0.17. Nothing was ever resolvable, and twice a
single draw was read as signal and sent the next two weeks in the wrong direction. Two
mechanics change that:

  * The public leaderboard shows the BEST submission, not the latest -- our row read 1.48
    while carrying the 1.18 run's timestamp. Extra draws can only raise the displayed number.
  * Submissions do not consume the notebook GPU quota. Verified 08-07: the GPU quota was
    exhausted at ~16:40 and a submission at 20:17 ran and scored 0.88.

So a submission is both a lottery ticket and a measurement. n draws of one config estimate
its true mean at sd/sqrt(n), and the same draws feed the displayed max.

Usage:
    python tools/arm_ledger.py                      # report
    python tools/arm_ledger.py --add A 1.31         # append a result, then report
    python tools/arm_ledger.py --target 1.7 --subs 170
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LEDGER = REPO / "data" / "lb_submissions.csv"
FIELDS = ["date", "arm", "label", "score", "notes"]

COMPETITION = "arc-prize-2026-arc-agi-3"
#: Cached leaderboard snapshot. Refresh with `--refresh-lb`.
LB_SNAPSHOT = REPO / "data" / "lb_snapshot.csv"

#: Ranks worth aiming at. Milestone #2 pays 1st/2nd/3rd only.
TARGET_RANKS = (1, 2, 3, 5, 10, 20, 50)


def refresh_leaderboard() -> None:
    """Download the public leaderboard and cache it.

    This exists because the ranks used to be hardcoded (1st = 1.86, 3rd = 1.65) and went
    stale by a factor of four: by 2026-09-07 1st was 7.63 and 3rd 6.43. Run against those
    constants the report said we needed a LOWER mean than we already had to take first
    place. Any target that is typed in by hand rots the same way.
    """
    import shutil
    import subprocess
    import tempfile
    import zipfile

    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ["kaggle", "competitions", "leaderboard", "-c", COMPETITION, "--download",
             "-p", tmp],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        archives = list(Path(tmp).glob("*.zip"))
        if not archives:
            raise SystemExit(
                "leaderboard download produced no zip.\n"
                + (result.stderr or result.stdout or "").strip()[:400]
            )
        with zipfile.ZipFile(archives[0]) as bundle:
            name = bundle.namelist()[0]
            LB_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as src, LB_SNAPSHOT.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"refreshed {LB_SNAPSHOT.relative_to(REPO)}")


def leaderboard_targets() -> tuple[list[tuple[float, str]], str]:
    """(score, label) for each rank in TARGET_RANKS, read from the cached snapshot."""
    if not LB_SNAPSHOT.is_file():
        return [], "no snapshot -- run `python tools/arm_ledger.py --refresh-lb`"
    with LB_SNAPSHOT.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return [], "snapshot is empty"
    scores = sorted((float(r["Score"]) for r in rows), reverse=True)
    out: list[tuple[float, str]] = []
    for rank in TARGET_RANKS:
        if rank <= len(scores):
            out.append((scores[rank - 1], f"{rank}{_ordinal(rank)}"))
    return out, f"{len(rows)} teams"


def _ordinal(n: int) -> str:
    return {1: "st", 2: "nd", 3: "rd"}.get(n if n < 20 else n % 10, "th")


def backfill_from_api() -> int:
    """Merge any scored submission the ledger is missing, keyed on the submission ref."""
    import io
    import subprocess

    result = subprocess.run(
        ["kaggle", "competitions", "submissions", "-c", COMPETITION, "-v"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    rows = [r for r in csv.DictReader(io.StringIO(result.stdout)) if r.get("publicScore")]
    if not rows:
        raise SystemExit("no scored submissions returned by the API")
    existing = LEDGER.read_text(encoding="utf-8") if LEDGER.is_file() else ""
    added = 0
    with LEDGER.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        for row in rows:
            ref = str(row.get("ref") or "").strip()
            if not ref or f"submission {ref}" in existing:
                continue
            writer.writerow({
                "date": str(row.get("date") or "")[:10],
                "arm": "unattributed",
                "label": "backfilled",
                "score": f"{float(row['publicScore']):.2f}",
                "notes": f"submission {ref}, backfilled from the Kaggle API",
            })
            added += 1
    print(f"backfilled {added} submission(s) into {LEDGER.relative_to(REPO)}")
    return added


def load() -> list[dict]:
    with LEDGER.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if (row.get("score") or "").strip()]
    for row in rows:
        row["score"] = float(row["score"])
    return rows


def append(arm: str, score: float, label: str, notes: str) -> None:
    with LEDGER.open("a", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, FIELDS).writerow(
            {
                "date": dt.date.today().isoformat(),
                "arm": arm,
                "label": label,
                "score": f"{score:.2f}",
                "notes": notes,
            }
        )


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def p_max_at_least(target: float, mean: float, sd: float, draws: int) -> float:
    """P(at least one of `draws` independent runs lands >= target)."""
    if sd <= 0:
        return 1.0 if mean >= target else 0.0
    p_single = 1.0 - normal_cdf((target - mean) / sd)
    return 1.0 - (1.0 - p_single) ** draws


def mean_needed(target: float, sd: float, draws: int, confidence: float) -> float:
    """True mean a config needs so that `draws` of it show >= target with `confidence`.

    The inverse of p_max_at_least, and the more useful direction once the draw count is
    fixed by a deadline rather than chosen.
    """
    p_single = 1.0 - (1.0 - confidence) ** (1.0 / draws)
    # z such that P(X >= target) = p_single, i.e. the (1 - p_single) normal quantile.
    lo, hi = -6.0, 6.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1.0 - normal_cdf(mid) > p_single:
            lo = mid
        else:
            hi = mid
    return target - ((lo + hi) / 2) * sd


def subs_per_arm(delta: float, sd: float, power: float = 0.80, alpha: float = 0.05) -> int:
    """Draws per arm to resolve a `delta` gap, one-sided two-sample test."""
    z_alpha, z_power = 1.645, 0.842  # 0.95 and 0.80 normal quantiles
    if delta <= 0:
        return 0
    return math.ceil(2 * ((z_alpha + z_power) * sd / delta) ** 2)


def summarise(rows: list[dict]) -> None:
    arms: dict[str, list[float]] = {}
    for row in rows:
        arms.setdefault(row["arm"], []).append(row["score"])

    print(f"{'arm':<12}{'n':>4}{'mean':>8}{'sd':>8}{'se':>8}{'min':>7}{'max':>7}   95% CI")
    print("-" * 74)
    for arm, scores in sorted(arms.items()):
        n = len(scores)
        mean = statistics.fmean(scores)
        sd = statistics.stdev(scores) if n > 1 else float("nan")
        se = sd / math.sqrt(n) if n > 1 else float("nan")
        ci = f"[{mean - 1.96 * se:.3f}, {mean + 1.96 * se:.3f}]" if n > 1 else "--"
        print(f"{arm:<12}{n:>4}{mean:>8.3f}{sd:>8.3f}{se:>8.3f}"
              f"{min(scores):>7.2f}{max(scores):>7.2f}   {ci}")

    all_scores = [row["score"] for row in rows]
    print("-" * 74)
    print(f"{'ALL':<12}{len(all_scores):>4}{statistics.fmean(all_scores):>8.3f}"
          f"{statistics.stdev(all_scores):>8.3f}{'':>8}"
          f"{min(all_scores):>7.2f}{max(all_scores):>7.2f}")
    print(f"\nDISPLAYED ON THE LEADERBOARD (the max): {max(all_scores):.2f}")

    a, b = arms.get("A", []), arms.get("B", [])
    if a and b:
        gap = statistics.fmean(a) - statistics.fmean(b)
        print(f"\nA - B = {gap:+.3f}", end="")
        if len(a) > 1 and len(b) > 1:
            se_gap = math.sqrt(statistics.stdev(a) ** 2 / len(a) + statistics.stdev(b) ** 2 / len(b))
            if se_gap > 0:
                z = gap / se_gap
                print(f"  (se {se_gap:.3f}, z {z:+.2f}, "
                      f"two-sided p {2 * (1 - normal_cdf(abs(z))):.3f})")
                if abs(gap) < 0.20:
                    print("  Gap is under 0.20: not resolvable at this n. Keep drawing, or "
                          "take the simpler arm.")
            else:
                print()
        else:
            print("  (need n>1 in both arms for a standard error)")
    elif a or b:
        print("\nOnly one Phase 1 arm has data so far -- no comparison yet.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--add", nargs=2, metavar=("ARM", "SCORE"),
                        help="append a result, e.g. --add A 1.31")
    parser.add_argument("--label", default="", help="optional label for --add")
    parser.add_argument("--notes", default="", help="optional notes for --add")
    parser.add_argument("--target", type=float, default=1.70)
    parser.add_argument("--subs", type=int, default=52,
                        help="draws to assume in the probability table")
    parser.add_argument("--per-day", type=int, default=1,
                        help="scored submissions landed per day (observed: 1)")
    parser.add_argument("--refresh-lb", action="store_true",
                        help="re-download the leaderboard snapshot the rank targets use")
    parser.add_argument("--backfill", action="store_true",
                        help="merge scored submissions the ledger is missing, from the API")
    args = parser.parse_args()

    if args.refresh_lb:
        refresh_leaderboard()
    if args.backfill:
        backfill_from_api()

    if args.add:
        append(args.add[0], float(args.add[1]), args.label, args.notes)
        print(f"recorded: arm {args.add[0]} = {float(args.add[1]):.2f}\n")

    rows = load()
    summarise(rows)

    scores = [row["score"] for row in rows]
    sd = statistics.stdev(scores)
    print(f"\n\nP(displayed max >= {args.target:.2f}), sd {sd:.3f}, by true mean and draw count")
    print(f"{'mean':>8}" + "".join(f"{n:>9}" for n in (10, 40, 85, args.subs)))
    print("-" * (8 + 9 * 4))
    for mean in (statistics.fmean(scores), 1.20, 1.25, 1.30, 1.35, 1.40, 1.45):
        cells = "".join(
            f"{p_max_at_least(args.target, mean, sd, n) * 100:>8.1f}%"
            for n in (10, 40, 85, args.subs)
        )
        marker = "  <- today" if abs(mean - statistics.fmean(scores)) < 1e-9 else ""
        print(f"{mean:>8.3f}{cells}{marker}")

    print(f"\nDraws per arm to resolve a gap (80% power, sd {sd:.3f}):")
    for delta in (0.30, 0.25, 0.20, 0.15, 0.10):
        print(f"  {delta:.2f} -> {subs_per_arm(delta, sd):>3} per arm")

    # The direction that actually matters once a deadline fixes the draw count.
    deadline = dt.date(2026, 9, 30)
    days = (deadline - dt.date.today()).days
    draws = days * args.per_day
    current = statistics.fmean(scores)
    print(f"\n\nMILESTONE #2 ({deadline}): {days} days left"
          f" x {args.per_day}/day = {draws} draws")
    print(f"Observed cadence is 1/day -- we have never landed two scored submissions in one "
          f"day in 28 attempts.\nCurrent mean {current:.3f}. Mean REQUIRED to display a target:")
    targets, provenance = leaderboard_targets()
    if not targets:
        print(f"\n!! cannot show rank targets: {provenance}")
        return 0
    print(f"\n{'target (rank today)':<24}{'50% odds':>12}{'80% odds':>12}{'gap @80%':>12}")
    print("-" * 60)
    for target, rank in targets:
        m50 = mean_needed(target, sd, draws, 0.50)
        m80 = mean_needed(target, sd, draws, 0.80)
        print(f"{f'{target:.2f} ({rank})':<24}{m50:>12.3f}{m80:>12.3f}{m80 - current:>+12.3f}")
    print(f"\nRanks are from {LB_SNAPSHOT.name} ({provenance}); refresh with --refresh-lb.")
    print("They drift UP as the deadline nears -- carry a margin. Milestone #2 pays top 3.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
