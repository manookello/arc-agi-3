"""Out-of-band progress supervision.

AVO's second pillar: something that watches the broader trajectory for
stagnation or repeated unproductive cycles and redirects the agent when the
search plateaus. It never chooses an action -- the agent keeps ownership of what
to inspect, change and test -- and it costs no model calls, because every signal
it reads is already lying around.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .observation import Observation, interior_key
from .verifier import Report

logger = logging.getLogger("avo.supervisor")

# A board is "the same" if its interior is, ignoring a border band where HUD
# timers and progress bars tick every action. Without this every board looks
# novel and stagnation is undetectable.
BORDER = 3

STALE_WARN = 2
STALE_STOP = 4


@dataclass
class Supervisor:
    warn_at: int = STALE_WARN
    stop_at: int = STALE_STOP
    border: int = BORDER
    min_accuracy: float = 0.8
    min_coverage: float = 0.5
    # Repairing against three transitions produces a model of nothing, and
    # repairing twice against the same evidence produces the same answer twice.
    min_transitions_for_repair: int = 5

    seen_keys: set = field(default_factory=set)
    stale_streak: int = 0
    dead_actions: list = field(default_factory=list)
    level: int = 0
    actions_on_level: int = 0
    repaired_at_transitions: int = -1
    # Set when a Tier-3 plan stopped matching reality. Delivered once, in the
    # next directive, then cleared -- the full account is in report.md, but the
    # agent has to be told it happened or it will never go and read it.
    pending_divergence: Optional[str] = None

    def note(self, obs: Observation, action: str) -> None:
        """Record one action's outcome. Called for every scored action."""
        if obs.levels_completed != self.level:
            self.on_level_change(obs.levels_completed)
            return

        self.actions_on_level += 1
        key = interior_key(obs.grid, border=self.border)
        if key in self.seen_keys:
            self.stale_streak += 1
            if action not in self.dead_actions:
                self.dead_actions.append(action)
                del self.dead_actions[:-8]
        else:
            self.seen_keys.add(key)
            self.stale_streak = 0
            self.dead_actions.clear()

    def on_level_change(self, level: int) -> None:
        """Everything positional is level-scoped. Rules are not, but the
        supervisor does not hold rules -- GUIDE.md does."""
        self.level = level
        self.seen_keys.clear()
        self.dead_actions.clear()
        self.stale_streak = 0
        self.actions_on_level = 0

    # -- signals -------------------------------------------------------------

    def stagnating(self) -> bool:
        return self.stale_streak >= self.warn_at

    def over_baseline(self, baselines: Sequence[int]) -> bool:
        """Spent more actions on this level than a first-time human needed.

        The RHAE-native stagnation signal: past this point the level's score is
        already falling quadratically, whatever the board looks like.
        """
        if self.level >= len(baselines):
            return False
        return self.actions_on_level > baselines[self.level]

    def should_repair(self, report: Optional[Report]) -> bool:
        """Whether the harness should invoke the builder itself.

        This is the `trigger` policy: repair is driven by the verification
        signal, not by the agent noticing it is wrong. Noticing is the thing
        that degrades first over a long horizon.

        Gated on new evidence, so a model that cannot be fixed yet does not get
        re-attacked every segment at full token price.
        """
        if report is None or report.transitions < self.min_transitions_for_repair:
            return False
        if report.transitions <= self.repaired_at_transitions:
            return False
        if report.fatal or report.degenerate:
            return True
        return not report.passes(self.min_accuracy, self.min_coverage)

    def note_divergence(self, step_index: int, total: int, action: str) -> None:
        """Record that the harness's own plan failed, to be reported next turn."""
        self.pending_divergence = (
            f"The harness planned {total} actions from your world model and reality stopped "
            f"matching it at step {step_index + 1} ({action}). Those actions are spent. "
            f"`report.md` has the predicted board next to what actually happened -- that "
            f"transition is the most valuable thing in your evidence right now."
        )

    def note_repair(self, report: Optional[Report]) -> None:
        """Record that a repair was spent against this much evidence."""
        self.repaired_at_transitions = report.transitions if report else 0

    def directive(
        self,
        report: Optional[Report] = None,
        baselines: Sequence[int] = (),
    ) -> Optional[str]:
        """The nudge, or nothing. Kept short on purpose -- it is competing for
        the same context the evidence needs."""
        lines: list[str] = []

        if self.pending_divergence:
            lines.append(self.pending_divergence)
            self.pending_divergence = None

        if self.stale_streak >= self.stop_at:
            lines.append(
                f"The last {self.stale_streak} actions all ended on a board this level has "
                f"already been in. Your model of the game is probably wrong, not merely "
                f"under-executed. Discard the current plan and probe a structurally different "
                f"action class."
            )
        elif self.stale_streak >= self.warn_at:
            lines.append(
                f"The last {self.stale_streak} actions bought nothing -- each ended on a board "
                f"this level has already been in. You are in a loop; break it."
            )
        if self.dead_actions and lines:
            lines.append(f"Those actions were: {', '.join(self.dead_actions)}.")

        if self.over_baseline(baselines):
            lines.append(
                f"You have spent {self.actions_on_level} actions on level {self.level + 1}; "
                f"{baselines[self.level]} is the pace this level is scored against. Every further "
                f"action lowers this level's score, so stop exploring and commit to your best plan."
            )

        if report is not None and report.transitions:
            if report.fatal:
                lines.append(f"world_model.py is not running: {report.fatal}")
            elif report.degenerate:
                lines.append(f"world_model.py is degenerate: {report.degenerate}")
            elif report.covered and report.accuracy < self.min_accuracy:
                lines.append(
                    f"world_model.py predicts only {report.accuracy:.0%} of recorded transitions "
                    f"correctly. See report.md for the first one it gets wrong."
                )
            elif report.coverage < self.min_coverage:
                lines.append(
                    f"world_model.py declines to predict {1 - report.coverage:.0%} of what you have "
                    f"seen. It is not yet a hypothesis about most of this game."
                )

        if not lines:
            return None
        return "SUPERVISOR:\n" + "\n".join(f"- {line}" for line in lines)
