"""Falsifies the agent's world model against everything it has recorded.

This is the mechanic the whole design leans on. When `world_model.py` changes,
the harness replays it over every recorded transition and writes the verdict to
`report.md` -- in the same breath as the edit, costing no model turn and no
environment action. Noticing you are wrong stops being something the agent has
to remember to do and becomes something the harness does to it.

Runs in a subprocess with a timeout: the model under test is code the agent
wrote, so it will hang, recurse, and throw.
"""

import ast
import json
import logging
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .observation import HUD_BORDER

logger = logging.getLogger("avo.verifier")

DEFAULT_TIMEOUT_S = 30

# Thresholds for earning an action tier. Tier 3 lets the harness spend real,
# irreversible environment actions on the model's predictions, so it is set high:
# a model that is right 19 times in 20 across most of what we have seen. Tier 2
# only uses predictions to notice divergence, so a weaker model is still useful.
TRUST_MIN_TRANSITIONS = 12
TRUST_MIN_COVERED = 8
TRUST3_ACCURACY = 0.95
TRUST3_COVERAGE = 0.80
TRUST2_ACCURACY = 0.75
TRUST2_COVERAGE = 0.50

_PROBE = r'''
import json, sys, importlib.util
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))

def fail(reason):
    print(json.dumps({"error": reason}))
    sys.exit(0)

try:
    spec = importlib.util.spec_from_file_location("world_model", root / "world_model.py")
    wm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wm)
except Exception as exc:
    import traceback
    # The whole traceback, not just the message. Without it the agent gets
    # `TypeError: msg` with no line number and burns a repair segment locating
    # its own bug. `-I` also hides third-party packages, so an import that works
    # in the agent's shell can fail here -- name that explicitly rather than
    # letting it read as a mystery.
    tb = traceback.format_exc(limit=8)
    if isinstance(exc, ImportError):
        missing = getattr(exc, "name", None) or str(exc)
        fail(f"{type(exc).__name__}: {exc}\n\nCannot import `{missing}` here. "
             f"world_model.py is verified in an isolated interpreter with only the "
             f"standard library and `wmlib` -- numpy and anything else you can import "
             f"in your shell is unavailable. Rewrite using lists and `wmlib`.")
    fail(f"{type(exc).__name__}: {exc}\n\n```\n{tb}```")

def read_jsonl(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

frames = read_jsonl(root / "evidence" / "frames.jsonl")
transitions = read_jsonl(root / "evidence" / "transitions.jsonl")

# Substituted from observation.HUD_BORDER when the probe source is assembled
# below. This code runs in an isolated `python -I` subprocess and cannot import
# from the package, so the value has to be baked in -- but it is baked in from
# the one definition rather than retyped. The remaining independent copy is the
# upstream solver's _INTERIOR_BORDER, which lives in a tree we do not own.
HUD_BORDER = __HUD_BORDER__

def mask_hud(grid):
    """Zero the border band rather than cropping it.

    HUD timers and progress bars live in that band and tick on every action, so
    comparing full grids forces the model to predict a clock exactly or score
    nothing -- on vc33, 100% of observed cell changes were in this band. Zeroing
    rather than cropping keeps every cell coordinate valid, which matters
    because the model's own indices refer to the uncropped board. Same choice
    `backtest` makes in notebooks/taaf-source (python_tool_sandbox.py:269).
    """
    if not grid or HUD_BORDER <= 0:
        return grid
    h, w = len(grid), len(grid[0])
    if h <= 2 * HUD_BORDER or w <= 2 * HUD_BORDER:
        return grid
    out = []
    for r, row in enumerate(grid):
        if r < HUD_BORDER or r >= h - HUD_BORDER:
            out.append([0] * w)
        else:
            out.append([0] * HUD_BORDER + list(row[HUD_BORDER:w - HUD_BORDER])
                       + [0] * HUD_BORDER)
    return out

init_state = getattr(wm, "init_state", lambda g: g)
transition = getattr(wm, "transition", None)
render = getattr(wm, "render", lambda s: s)
if transition is None:
    fail("world_model.py defines no transition()")

covered = exact = 0
cell_num = cell_den = 0
errors = {}
first_falsifying = None
first_error = None
predicted_no_change = 0
changed_truth = 0

skipped_level_crossings = 0
for t in transitions:
    # The board after a level completes belongs to the *next* level, so holding
    # the model to it is not a falsification -- it is asking it to predict a
    # scene change. `backtest` skips these too. Opus's model scored 1.000 on 15
    # transitions and then 0.385 across 49 purely because level 2's evidence
    # mixed in, which is what kept Tier 3 out of reach.
    if t.get("level_completed"):
        skipped_level_crossings += 1
        continue
    before = mask_hud(frames[t["before"]]["grid"])
    after = mask_hud(frames[t["after"]]["grid"])
    if before != after:
        changed_truth += 1
    try:
        state = init_state([list(r) for r in before])
        nxt = transition(state, t["action"], x=t.get("x"), y=t.get("y"))
        pred = render(nxt) if nxt is not None else None
    except Exception as exc:
        key = f"{type(exc).__name__}: {exc}"
        errors[key] = errors.get(key, 0) + 1
        if first_error is None:
            # One real traceback, from the first transition that raised. The
            # tally alone tells the agent *that* something threw, never where.
            import traceback
            first_error = {"transition": t["i"], "action": t["action"],
                           "message": key, "traceback": traceback.format_exc(limit=6)}
        continue
    if pred is None:
        continue
    try:
        # `after` is masked, so the prediction must be too, or every comparison
        # is against a board the target no longer contains.
        pred = mask_hud([list(r) for r in pred])
        if len(pred) != len(after) or any(len(a) != len(b) for a, b in zip(pred, after)):
            errors["shape mismatch"] = errors.get("shape mismatch", 0) + 1
            continue
    except Exception:
        errors["render() did not return a grid"] = errors.get("render() did not return a grid", 0) + 1
        continue

    covered += 1
    if pred == before:
        predicted_no_change += 1
    same = sum(1 for r in range(len(after)) for c in range(len(after[r])) if pred[r][c] == after[r][c])
    total = sum(len(r) for r in after)
    cell_num += same
    cell_den += total
    if pred == after:
        exact += 1
    elif first_falsifying is None:
        wrong = [[r, c, after[r][c], pred[r][c]]
                 for r in range(len(after)) for c in range(len(after[r]))
                 if pred[r][c] != after[r][c]]
        first_falsifying = {
            "transition": t["i"], "action": t["action"], "x": t.get("x"), "y": t.get("y"),
            "wrong_cells": len(wrong), "sample": wrong[:12],
        }

# Does the model discriminate between states at all? An `outcome` that returns
# None everywhere, or a `heuristic` that is constant, gives the planner nothing
# to search toward -- and it will still happily execute whatever it finds.
outcome_fn = getattr(wm, "outcome", None)
heuristic_fn = getattr(wm, "heuristic", None)
verdicts = set()
h_values = set()
for f in frames[:40]:
    try:
        s = init_state([list(r) for r in f["grid"]])
    except Exception:
        continue
    if outcome_fn is not None:
        try:
            verdicts.add(outcome_fn(s))
        except Exception:
            pass
    if heuristic_fn is not None:
        try:
            h_values.add(round(float(heuristic_fn(s)), 6))
        except Exception:
            pass

print(json.dumps({
    "transitions": len(transitions),
    "covered": covered,
    "exact": exact,
    "cell_num": cell_num,
    "cell_den": cell_den,
    "errors": errors,
    "first_error": first_error,
    "first_falsifying": first_falsifying,
    "skipped_level_crossings": skipped_level_crossings,
    "predicted_no_change": predicted_no_change,
    "changed_truth": changed_truth,
    "has_outcome": outcome_fn is not None,
    "outcome_verdicts": sorted(str(v) for v in verdicts),
    "heuristic_distinct": len(h_values),
}))
'''

# Bake the one definition of the border into the subprocess source. A silent
# no-op here would restore the exact four-way divergence this removes -- the
# last time these copies disagreed it falsified 18 of 18 Tier-3 plans -- so a
# missing placeholder is a hard failure, not a shrug.
if "__HUD_BORDER__" not in _PROBE:
    raise RuntimeError("verifier probe lost its __HUD_BORDER__ placeholder")
_PROBE = _PROBE.replace("__HUD_BORDER__", str(HUD_BORDER))


@dataclass
class Report:
    """What the harness concluded about the current world model."""

    transitions: int = 0
    covered: int = 0
    exact: int = 0
    cell_accuracy: float = 0.0
    errors: dict = field(default_factory=dict)
    first_falsifying: Optional[dict] = None
    # The first transition that raised, with a real traceback. The `errors`
    # tally says what was raised and how often, never where.
    first_error: Optional[dict] = None
    degenerate: Optional[str] = None
    fatal: Optional[str] = None
    # Whether the model can tell states apart at all. Accuracy says the model
    # predicts *what happens*; these say whether it knows what it *wants*.
    has_outcome: bool = False
    outcome_verdicts: list = field(default_factory=list)
    heuristic_distinct: int = 0
    # Set by the loop from `goals.induce`: whether the harness can supply a goal
    # even though the model did not.
    induced_goal: bool = False

    @property
    def goal_directed(self) -> bool:
        """Is there anything here for a planner to search toward?

        A model whose `outcome` is None everywhere and whose `heuristic` is
        constant scores perfectly on transitions and is still useless to plan
        with -- it rates every state identically. Measured after a local run
        spent 39 free actions alternating RESET and ACTION6(0,0), all of them
        correctly predicted and all of them worthless.
        """
        useful = [v for v in self.outcome_verdicts if v not in ("None", "")]
        return bool(useful) or self.heuristic_distinct > 1

    @property
    def coverage(self) -> float:
        return self.covered / self.transitions if self.transitions else 0.0

    @property
    def accuracy(self) -> float:
        return self.exact / self.covered if self.covered else 0.0

    def passes(self, min_accuracy: float = 0.8, min_coverage: float = 0.5) -> bool:
        """Whether the model is good enough to be worth trusting.

        A degenerate model never passes, however good its numbers look.
        """
        if self.fatal or self.degenerate:
            return False
        return self.accuracy >= min_accuracy and self.coverage >= min_coverage

    def trust(self) -> int:
        """Which action tier this model has earned. 3 is cheapest, 1 is today's cost.

        3 -- the harness may search this model and execute the plan it finds,
             spending no inference per action.
        2 -- the model is decent but not trusted to plan against: let the agent
             commit a sequence and use these predictions only to detect when
             reality has diverged from it.
        1 -- no usable model. Ask the agent for one action at a time.

        Deliberately conservative and deliberately the harness's decision, not
        the agent's -- the same principle as the `trigger` repair policy. A
        model that is confidently wrong is worse than no model, because Tier 3
        spends real environment actions on its mistakes.
        """
        if self.fatal or self.degenerate:
            return 1
        # Below this there is not enough evidence for the numbers to mean
        # anything, however good they look.
        if self.transitions < TRUST_MIN_TRANSITIONS or self.covered < TRUST_MIN_COVERED:
            return 1
        if self.accuracy >= TRUST3_ACCURACY and self.coverage >= TRUST3_COVERAGE:
            # Predicting the world correctly is necessary but not sufficient:
            # Tier 3 hands the planner real actions, and something has to say
            # which states are better. That can come from the model or, when it
            # declines to say (which is what both local runs did), from the
            # harness's own induced goal -- so the model only has to predict.
            return 3 if (self.goal_directed or self.induced_goal) else 2
        if self.accuracy >= TRUST2_ACCURACY and self.coverage >= TRUST2_COVERAGE:
            return 2
        return 1

    def to_markdown(self) -> str:
        if self.fatal:
            # The fatal text now carries a traceback, so it cannot go inside
            # single backticks -- a multi-line span renders as one run-on line
            # and the line numbers become unreadable.
            first, _, rest = str(self.fatal).partition("\n")
            body = f"**world_model.py did not run:** `{first}`\n"
            if rest.strip():
                body += f"\n{rest.strip()}\n"
            return (
                "# World model check\n\n"
                f"{body}\n"
                "Nothing was scored. Fix the error and save again.\n"
            )
        if self.transitions == 0:
            return "# World model check\n\nNo transitions recorded yet -- nothing to check against.\n"

        lines = [
            "# World model check",
            "",
            f"Checked against all {self.transitions} recorded transitions.",
            "",
            f"- **coverage**: {self.coverage:.0%} ({self.covered}/{self.transitions} predicted)",
            f"- **exact accuracy**: {self.accuracy:.0%} ({self.exact}/{self.covered} boards predicted perfectly)",
            f"- **cell accuracy**: {self.cell_accuracy:.1%}",
        ]
        if self.degenerate:
            lines += ["", f"**Degenerate model: {self.degenerate}**",
                      "This scores well without predicting anything. It is not a hypothesis."]
        if self.covered and not self.goal_directed:
            lines += [
                "",
                "**This model has no goal.** `outcome()` returns the same thing for every "
                "state seen so far"
                + ("" if self.heuristic_distinct > 1 else " and `heuristic()` is constant")
                + ", so nothing can be planned toward. Predicting the board correctly is only "
                "half the job -- until the model can say which states are *better*, the harness "
                "has to keep asking you for every single action. Define `outcome()` to return "
                "\"win\" when a level is cleared, and a `heuristic()` that gets smaller as you "
                "approach it.",
            ]
        if self.errors:
            lines += ["", "Errors raised while predicting:"]
            lines += [f"- `{msg}` ({n}x)" for msg, n in sorted(self.errors.items(), key=lambda kv: -kv[1])[:5]]
        if self.first_error:
            e = self.first_error
            lines += [
                "",
                f"Where the first one came from -- transition #{e['transition']} "
                f"({e['action']}):",
                "",
                "```",
                e["traceback"].rstrip(),
                "```",
            ]
        if self.first_falsifying:
            f = self.first_falsifying
            coords = f"({f['x']},{f['y']})" if f.get("x") is not None else ""
            lines += [
                "",
                f"First transition it gets wrong: **#{f['transition']}, {f['action']}{coords}** "
                f"-- {f['wrong_cells']} cells off.",
                "",
                "| cell | actual | you predicted |",
                "|---|---|---|",
            ]
            lines += [f"| y{r:02d}x{c:02d} | {a} | {p} |" for r, c, a, p in f["sample"]]
            lines += ["", "Reproduce it:", "",
                      "```python", "import wmlib", "e = wmlib.load()",
                      f"before, t, after = e.pairs()[{f['transition']}]", "```"]
        elif self.covered:
            lines += ["", "No falsifying transition found -- consistent with everything recorded so far."]
        return "\n".join(lines) + "\n"


def fingerprint(source: str) -> Optional[str]:
    """Structural identity of the file, ignoring comments, docstrings and
    formatting. `None` when the source does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, annotate_fields=False)


def verify(workspace_root: Path, timeout_s: int = DEFAULT_TIMEOUT_S) -> Report:
    """Replay the world model over the whole evidence store."""
    root = Path(workspace_root)
    source = (root / "world_model.py").read_text(encoding="utf-8") if (root / "world_model.py").exists() else ""
    if fingerprint(source) is None:
        return Report(fatal="SyntaxError: world_model.py does not parse")

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PROBE, str(root)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return Report(fatal=f"timed out after {timeout_s}s -- the model probably loops forever")

    if proc.returncode != 0:
        return Report(fatal=f"probe exited {proc.returncode}: {proc.stderr.strip()[:300]}")
    try:
        raw = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return Report(fatal=f"probe produced no result: {proc.stdout.strip()[:200]}")

    if "error" in raw:
        return Report(fatal=raw["error"])

    report = Report(
        transitions=raw["transitions"],
        covered=raw["covered"],
        exact=raw["exact"],
        cell_accuracy=(raw["cell_num"] / raw["cell_den"]) if raw["cell_den"] else 0.0,
        errors=raw["errors"],
        first_error=raw.get("first_error"),
        first_falsifying=raw["first_falsifying"],
        has_outcome=bool(raw.get("has_outcome")),
        outcome_verdicts=list(raw.get("outcome_verdicts") or []),
        heuristic_distinct=int(raw.get("heuristic_distinct") or 0),
    )

    # A model that echoes the board back scores ~99% on cell accuracy, because
    # almost every cell is unchanged. Catch it before it reads as understanding.
    if raw["covered"] and raw["predicted_no_change"] == raw["covered"] and raw["changed_truth"] > 0:
        report.degenerate = (
            f"predicts the board never changes, but {raw['changed_truth']} "
            f"of {raw['transitions']} recorded transitions did change it"
        )
    return report


def verify_and_write(
    workspace_root: Path,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    lineage: Optional[Any] = None,
    notes: Optional[list] = None,
) -> Report:
    """Verify, publish the verdict, and put the candidate through the lineage gate.

    With a `lineage`, this becomes AVO's variation step: the edit is scored, and
    either committed to the chain or **rolled back** with an explanation. Without
    one it is the old behaviour -- score and keep whatever was written, better or
    worse.

    `notes` are extra markdown lines appended to `report.md`. This is how
    something the *harness* observed -- a plan diverging, an action the
    environment refused -- reaches the agent at all. Without it those facts were
    recorded only in run artifacts the agent never sees, so it could execute a
    twenty-step plan, watch it fail at step three, and never be told.
    """
    root = Path(workspace_root)
    report = verify(root, timeout_s=timeout_s)
    body = report.to_markdown()

    if lineage is not None:
        model_path = root / "world_model.py"
        source = model_path.read_text(encoding="utf-8") if model_path.exists() else ""
        version = lineage.consider(source, report, fingerprint(source) or "")
        if not version.committed and lineage.rollback(model_path):
            # The file on disk is now the incumbent again, so the verdict the
            # agent reads must describe *that*, not the rejected edit.
            report = verify(root, timeout_s=timeout_s)
            body = report.to_markdown()
        body += "\n" + "\n".join(lineage.report_lines(latest=version)) + "\n"

    if notes:
        body += "\n" + "\n".join(notes) + "\n"

    (root / "report.md").write_text(body, encoding="utf-8")
    return report


class Watcher:
    """Re-verifies `world_model.py` whenever the agent saves a structural change.

    Runs in a background thread while the agent session is live, so `report.md`
    is already up to date by the time the agent reads it. This is what makes the
    check free: no turn is spent asking for it, and no action is spent earning it.
    """

    def __init__(self, workspace_root: Path, interval_s: float = 0.5,
                 timeout_s: int = DEFAULT_TIMEOUT_S, lineage: Optional[Any] = None) -> None:
        self.root = Path(workspace_root)
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self.lineage = lineage
        self.report: Optional[Report] = None
        self.checks = 0
        self._fingerprint: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "Watcher":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout_s + 5)

    def check_now(self) -> Optional[Report]:
        """Force a check regardless of whether the file changed."""
        self._fingerprint = None
        return self._check()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._check()
            except Exception:
                logger.exception("world model watcher failed")

    def _check(self) -> Optional[Report]:
        path = self.root / "world_model.py"
        if not path.exists():
            return None
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:
            return None  # mid-write; catch it on the next tick

        fp = fingerprint(source)
        if fp is not None and fp == self._fingerprint:
            return self.report

        self._fingerprint = fp
        self.report = verify_and_write(self.root, timeout_s=self.timeout_s,
                                       lineage=self.lineage)
        # A rollback rewrites world_model.py, so re-anchor on what is now on disk
        # or the next poll would see a "change" and re-score the incumbent.
        try:
            self._fingerprint = fingerprint((self.root / "world_model.py")
                                            .read_text(encoding="utf-8"))
        except OSError:
            pass
        self.checks += 1
        logger.debug(
            "world model re-checked: coverage=%.0f%% accuracy=%.0f%%",
            self.report.coverage * 100,
            self.report.accuracy * 100,
        )
        return self.report
