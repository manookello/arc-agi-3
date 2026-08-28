"""The lineage: a versioned chain of world models under greedy accept-if-better.

This is AVO's actual mechanism, and it was the one piece missing here.

NVIDIA's paper (arXiv 2603.24517, "AVO: Agentic Variation Operators for
Autonomous Evolutionary Search") formulates variation as

    Vary(P_t) = Agent(P_t, K, f)

where `P_t` is the lineage of prior solutions, `K` a knowledge base, and `f` a
scoring function. It runs a **single-lineage regime** -- one chain of
progressively better versions rather than a diverse population -- and commits a
candidate only when it is correct *and* measurably better than the current best.
Over seven days that meant 500+ directions explored and **40 committed**: an 8%
accept rate. Cheap rejection is the point.

What we had instead was a single mutable `world_model.py` that each repair
overwrote. A repair that made the model worse silently destroyed a better one and
nothing could tell. This restores the missing half:

* every structurally distinct version is scored and kept,
* a version is committed only if it strictly beats the incumbent on `f`,
* a regression is **rolled back** and the agent is told what it broke.

`f` here is retrodiction against recorded evidence, which costs no environment
actions -- the same asymmetry that makes AVO affordable on kernels, where
compiling and benchmarking is cheap relative to the search.
"""

import json
import logging
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("avo.lineage")

# A candidate must beat the incumbent by more than this to be committed. Guards
# against churn from ties and from floating-point noise in the score.
MIN_IMPROVEMENT = 1e-6


@dataclass
class Version:
    """One committed or rejected candidate in the chain."""

    index: int
    fingerprint: str
    score: float
    accuracy: float
    coverage: float
    transitions: int
    committed: bool
    reason: str
    degenerate: Optional[str] = None
    fatal: Optional[str] = None
    goal_directed: bool = False
    # Set when this version was re-measured against new evidence rather than
    # proposed as an edit. Defaults keep old manifests loadable.
    rescored: bool = False
    # How many times the agent has re-submitted this exact source after it was
    # rejected. The signal that it is stuck rather than exploring.
    repeats: int = 0

    def describe(self) -> str:
        if self.fatal:
            return f"v{self.index:03d} rejected: {self.fatal}"
        verdict = "committed" if self.committed else "rejected"
        again = f", resubmitted unchanged {self.repeats}x" if self.repeats else ""
        return (f"v{self.index:03d} {verdict}{again}: "
                f"score {self.score:.3f} "
                f"(accuracy {self.accuracy:.0%} x coverage {self.coverage:.0%}) "
                f"-- {self.reason}")


def score_of(report) -> float:
    """`f`: how good is this world model, for free.

    `accuracy x coverage`, so the two failure modes trade off against each
    other rather than either being gameable alone. A model that predicts one
    transition perfectly and declines the rest scores near zero on coverage; one
    that guesses at everything scores near zero on accuracy. Both hard failures
    -- unparseable, or degenerate in the "nothing ever changes" sense -- score
    zero outright, so they can never displace a working incumbent.
    """
    if report is None or report.fatal or report.degenerate:
        return 0.0
    return report.accuracy * report.coverage


class Lineage:
    """The chain of world models, and the gate that decides what enters it."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.dir = self.root / "lineage"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest = self.dir / "lineage.json"
        self.versions: list = []
        self._load()

    # -- state ---------------------------------------------------------------

    @property
    def committed(self) -> list:
        return [v for v in self.versions if v.committed]

    @property
    def best(self) -> Optional[Version]:
        winners = self.committed
        return winners[-1] if winners else None

    @property
    def best_score(self) -> float:
        best = self.best
        return best.score if best else 0.0

    def best_source(self) -> Optional[str]:
        best = self.best
        if best is None:
            return None
        path = self.dir / f"v{best.index:03d}.py"
        return path.read_text(encoding="utf-8") if path.exists() else None

    # -- the gate ------------------------------------------------------------

    def consider(self, source: str, report, fingerprint: str) -> Version:
        """Score a candidate and either commit it or reject it.

        Greedy accept-if-better, exactly as AVO commits kernel versions: correct
        first, then strictly better than the incumbent, or it does not enter the
        chain.

        Unchanged source is not a candidate. Two callers re-verify without an
        edit -- Tier 3 re-scores the incumbent after executing a plan
        (`loop.py`), and the watcher re-runs on new evidence -- and putting that
        through the gate rejected a model the agent had never touched, rolled
        the file back over itself, and told the agent "your last edit was
        rejected" when it had made no edit. Re-scoring instead also keeps the
        incumbent's score current, so a genuine improvement is compared against
        what the incumbent is worth *now* rather than a stale high-water mark
        set before the evidence got harder.
        """
        incumbent_version = self.best
        if (fingerprint and incumbent_version is not None
                and fingerprint == incumbent_version.fingerprint):
            return self._rescore(incumbent_version, report)

        # Same source as the last rejection: a genuine repeat. Count it in place
        # rather than appending a duplicate, so `report_lines` shows the agent it
        # is looping instead of showing six copies of one dead end.
        if fingerprint and self.versions:
            last = self.versions[-1]
            if last.fingerprint == fingerprint and not last.committed:
                last.repeats += 1
                self._rescore(last, report, rescored=False)
                logger.info("lineage: %s", last.describe())
                return last

        score = score_of(report)
        index = len(self.versions) + 1
        incumbent = self.best_score

        if report is None:
            committed, reason = False, "no verification result"
        elif report.fatal:
            committed, reason = False, f"does not run: {report.fatal}"
        elif report.degenerate:
            committed, reason = False, f"degenerate: {report.degenerate}"
        elif not self.committed:
            committed, reason = True, "first working version"
        elif score > incumbent + MIN_IMPROVEMENT:
            committed = True
            reason = f"beats v{self.best.index:03d} ({score:.3f} > {incumbent:.3f})"
        else:
            committed = False
            reason = (f"no better than v{self.best.index:03d} "
                      f"({score:.3f} vs {incumbent:.3f})")

        version = Version(
            index=index,
            fingerprint=fingerprint or "",
            score=score,
            accuracy=getattr(report, "accuracy", 0.0) if report else 0.0,
            coverage=getattr(report, "coverage", 0.0) if report else 0.0,
            transitions=getattr(report, "transitions", 0) if report else 0,
            committed=committed,
            reason=reason,
            degenerate=getattr(report, "degenerate", None) if report else None,
            fatal=getattr(report, "fatal", None) if report else None,
            goal_directed=bool(getattr(report, "goal_directed", False)) if report else False,
        )
        self.versions.append(version)

        # Every candidate is kept, committed or not: the rejected ones are the
        # record of what has already been tried and failed, which is the part of
        # persistent memory that stops the agent re-proposing it.
        (self.dir / f"v{index:03d}.py").write_text(source, encoding="utf-8")
        self._save()
        logger.info("lineage: %s", version.describe())
        return version

    def _rescore(self, version: Version, report, rescored: bool = True) -> Version:
        """Refresh a version's numbers against new evidence, without judging it.

        Deliberately does not touch `committed` or `reason`: this is a
        measurement, not a verdict. A rescore that turns the incumbent fatal or
        degenerate drives its score to zero, which is the honest reading -- the
        model that looked right no longer does.
        """
        version.score = score_of(report)
        version.accuracy = getattr(report, "accuracy", 0.0) if report else 0.0
        version.coverage = getattr(report, "coverage", 0.0) if report else 0.0
        version.transitions = getattr(report, "transitions", 0) if report else 0
        version.degenerate = getattr(report, "degenerate", None) if report else None
        version.fatal = getattr(report, "fatal", None) if report else None
        version.goal_directed = bool(getattr(report, "goal_directed", False)) if report else False
        version.rescored = rescored
        self._save()
        return version

    def rollback(self, target: Path) -> bool:
        """Restore the best committed version over a rejected candidate."""
        source = self.best_source()
        if source is None:
            return False
        Path(target).write_text(source, encoding="utf-8")
        return True

    # -- what the agent is told ---------------------------------------------

    def report_lines(self, latest: Optional[Version] = None) -> list:
        """The lineage section of `report.md`.

        Deliberately shows the rejects too. The agent needs to know which
        directions are already closed -- that is what stops a long run
        rediscovering the same dead end, and it is the reason AVO's memory
        carries prior attempts rather than only the current best.
        """
        lines = ["## Lineage", ""]
        best = self.best
        if best is None:
            lines.append("No working version committed yet.")
        else:
            lines.append(f"Best so far: **v{best.index:03d}** — score {best.score:.3f} "
                         f"(accuracy {best.accuracy:.0%} over {best.coverage:.0%} of "
                         f"{best.transitions} transitions).")
        if latest is not None and latest.rescored:
            # No edit was made -- this was a re-measurement against new
            # evidence. Saying "rejected" here would be a lie the agent then
            # spends a repair segment reacting to.
            lines += [
                "",
                f"Re-measured **v{latest.index:03d}** against the transitions since it was "
                f"committed: score {latest.score:.3f}.",
            ]
        elif latest is not None and not latest.committed:
            lines += [
                "",
                f"**Your last edit was rejected and rolled back.** {latest.reason}.",
                "",
                "`world_model.py` has been restored to the best version. Change something "
                "different: an edit only enters the lineage if it explains more of the "
                "recorded transitions, or explains the same ones more accurately.",
            ]
            if latest.repeats >= 2:
                lines += [
                    "",
                    f"**You have now submitted this same code {latest.repeats + 1} times.** "
                    "Re-sending it will not change the verdict. Stop editing and go read "
                    "evidence: run the failing transition by hand (`report.md` names it), "
                    "print what your `transition` returns next to what actually happened, "
                    "and change the rule that produced the difference.",
                ]
        recent = self.versions[-6:]
        if len(recent) > 1:
            lines += ["", "Recent attempts:", ""]
            lines += [f"- {v.describe()}" for v in recent]
        return lines

    # -- persistence ---------------------------------------------------------

    def _load(self) -> None:
        if not self.manifest.exists():
            return
        try:
            raw = json.loads(self.manifest.read_text(encoding="utf-8"))
            self.versions = [Version(**v) for v in raw.get("versions", [])]
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("lineage manifest unreadable (%s); starting a new chain", exc)
            self.versions = []

    def _save(self) -> None:
        self.manifest.write_text(
            json.dumps({"versions": [asdict(v) for v in self.versions]}, indent=1),
            encoding="utf-8",
        )
