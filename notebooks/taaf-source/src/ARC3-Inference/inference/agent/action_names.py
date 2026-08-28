"""Shared action-name mapping between model-facing labels and engine actions."""
from __future__ import annotations

import os
from typing import Iterable


ENGINE_TO_MODEL_ACTION = {
    "ACTION1": "UP",
    "ACTION2": "DOWN",
    "ACTION3": "LEFT",
    "ACTION4": "RIGHT",
    "ACTION5": "SPACE",
    "ACTION6": "MOUSE",
    # ACTION7 is deliberately NOT mapped. It is UNDO (arcengine: "ACTION7: Z - Used for Undo";
    # e.g. ar25 pops an undo stack then calls complete_action()). Leaving it unmapped makes
    # to_engine_action() return None, so an attempt is rejected during parsing and costs ZERO
    # scored actions. Mapping it through (tried 2026-07-27, sub 55035768) dropped the score from
    # 1.05 to 0.83: every attempt then burned a scored action *and* reversed the previous one,
    # which is doubly expensive under the per-level (baseline/actions)^2 metric, and the model
    # reaches for it often when it is listed (18 solo ACTION7 calls in one bp35 run).
    # Do not re-enable without first telling the model in prompts.py that ACTION7 means UNDO.
    # See LOCAL_ANALYZER_ENABLE_ACTION7 below for the one legitimate reason to switch it on.
    "RESET": "RESET",
}

# Calibration switch — OFF unless explicitly set, and never set in a scored rerun.
#
# The offline benchmark has given the wrong verdict on 3 of 3 comparisons with known
# leaderboard ground truth, so a reshaped harness has to be re-validated before its
# verdicts mean anything. Mapping ACTION7 is the only change whose true sign we know
# independently (1.05 -> 0.83 on the leaderboard), which makes it the calibration
# probe: a trustworthy harness MUST report this arm as a regression. Gating it on an
# env var rather than a separate dataset version keeps both arms on one codebase, so
# the arms provably differ by this flag alone.
if os.environ.get("LOCAL_ANALYZER_ENABLE_ACTION7", "").strip().lower() in {"1", "true", "yes"}:
    ENGINE_TO_MODEL_ACTION["ACTION7"] = "ACTION7"

MODEL_TO_ENGINE_ACTION = {value: key for key, value in ENGINE_TO_MODEL_ACTION.items()}


def to_model_action(name: str | None) -> str:
    raw = str(name or "").strip().upper()
    return ENGINE_TO_MODEL_ACTION.get(raw, raw)


def to_engine_action(name: str | None) -> str | None:
    raw = str(name or "").strip().upper()
    if not raw:
        return None
    if raw in ENGINE_TO_MODEL_ACTION:
        return raw
    return MODEL_TO_ENGINE_ACTION.get(raw)


def to_model_actions(names: Iterable[str]) -> list[str]:
    resolved: list[str] = []
    for name in names:
        label = to_model_action(name)
        if label and label not in resolved:
            resolved.append(label)
    return resolved
