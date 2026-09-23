"""Phase 1: inspect context.

Assembling what the agent starts a segment knowing is a harness decision, not a
model one. The rule here is that anything the agent can recompute for free gets
pointed at rather than pasted -- evidence, segmentation, past frames all live in
the workspace and cost nothing to read. What gets inlined is only what it would
otherwise burn a turn fetching: the board, the legal actions, and whatever the
harness has concluded since it last ran.
"""

from typing import Optional, Sequence

from .observation import Observation
from .supervisor import Supervisor
from .verifier import Report
from .workspace import _WORKING_SEED

_WORKING_SEED_TEXT = _WORKING_SEED.strip()

FIRST_SEGMENT = """\
This is a new game. You have never seen it before and nothing here describes it.

Find out what the actions do, what the board means, and what the game wants, by acting and \
watching what changes. Record what you establish in GUIDE.md and world_model.py as you go.
"""

RESUMED_SEGMENT = """\
Continue. Your notes, evidence and world model are all where you left them.
"""


def build_seed_prompt(
    obs: Observation,
    *,
    first: bool,
    guide: str = "",
    working: str = "",
    report: Optional[Report] = None,
    supervisor: Optional[Supervisor] = None,
    directive: Optional[str] = None,
    baselines: Sequence[int] = (),
    actions_remaining: int = 0,
    segment_budget: int = 0,
) -> str:
    """The user turn that opens one segment.

    **Ordered by volatility, most stable first.** A prefix cache only rewards a
    byte-identical *prefix*, so anything that changes every action must come
    last: put the action counter near the top and it invalidates GUIDE.md, the
    world-model report and the action list behind it, every single turn. Ordered
    this way, the framing and notes stay cached and only the tail is re-prefilled.
    """
    parts: list[str] = [FIRST_SEGMENT if first else RESUMED_SEGMENT]

    # -- stable across the whole game -------------------------------------
    if guide.strip() and not first:
        parts.append(f"## GUIDE.md\n\n{guide.strip()}")

    # -- changes only when the agent revises its model ---------------------
    if report is not None and report.transitions:
        parts.append(f"## Last world model check\n\n{_report_digest(report)}")

    # -- changes on level transitions --------------------------------------
    parts.append(f"## Available actions\n\n{', '.join(obs.valid_actions)}")

    # -- changes when the agent revises its plan -----------------------------
    # The playbook's second half. Compaction reseeds from this prompt, so without
    # it a reseed kept the working model (GUIDE.md) but dropped the current plan
    # and every ruled-out hypothesis. Skipped while it is still the empty seed.
    if not first and working.strip() and working.strip() != _WORKING_SEED_TEXT:
        parts.append(f"## WORKING.md\n\n{working.strip()}")

    # -- changes every action ----------------------------------------------
    progress = (
        f"## Progress\n\n"
        f"- {obs.status_text()}\n"
        f"- {actions_remaining} actions left in this game; "
        f"about {segment_budget} before I check in again."
    )
    if baselines and obs.levels_completed < len(baselines):
        spent = supervisor.actions_on_level if supervisor else 0
        progress += (
            f"\n- Level {obs.levels_completed + 1} is scored against a pace of "
            f"{baselines[obs.levels_completed]} actions; you have spent {spent} on it."
        )
    parts.append(progress)

    if directive:
        parts.append(directive)

    parts.append(f"## Board\n\n```\n{obs.board_text()}\n```")

    return "\n\n".join(parts)


def _report_digest(report: Report) -> str:
    if report.fatal:
        return f"`world_model.py` did not run: {report.fatal}. Nothing was scored."
    if report.degenerate:
        return f"`world_model.py` is degenerate -- {report.degenerate}. Full detail in report.md."
    bits = [
        f"coverage {report.coverage:.0%} ({report.covered}/{report.transitions})",
        f"exact accuracy {report.accuracy:.0%}",
        f"cell accuracy {report.cell_accuracy:.1%}",
    ]
    text = "`world_model.py`: " + ", ".join(bits) + "."
    if report.first_falsifying:
        f = report.first_falsifying
        text += f" First wrong on transition #{f['transition']} ({f['action']}). See report.md."
    return text


BUILDER_PROMPT = """\
Your world model is failing its check and the harness is asking you to repair it. Do not \
play this turn -- `play.py` is unavailable and any action you try will be refused.

{verdict}

Work only in `world_model.py`:

1. Read `report.md` for the first transition it gets wrong.
2. Reproduce that transition with `wmlib` and look at what actually happened.
3. Change the model so it accounts for that transition without breaking the ones it already \
explains. Saving the file re-runs the check automatically; read `report.md` again to see \
whether you improved it.
4. Repeat until the check passes or you have established what you cannot yet explain -- in \
which case make `transition` return None for those cases and write down why in `GUIDE.md`.

A model that declines to predict is honest. A model that predicts the board never changes is \
not; it scores well and tells you nothing.
"""


def build_builder_prompt(report: Optional[Report]) -> str:
    if report is None or not report.transitions:
        verdict = "There is not enough evidence yet to check the model against."
    elif report.fatal:
        verdict = f"It does not run: {report.fatal}"
    elif report.degenerate:
        verdict = f"It is degenerate: {report.degenerate}"
    else:
        verdict = (
            f"It predicts {report.accuracy:.0%} of recorded transitions exactly, "
            f"covering {report.coverage:.0%} of them."
        )
    return BUILDER_PROMPT.format(verdict=verdict)
