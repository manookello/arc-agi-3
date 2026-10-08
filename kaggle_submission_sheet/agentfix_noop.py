"""agentfix_noop: F26, tell the model which of its actions changed nothing, for the SHIPPED Duck agent.

Applied from the kernel cell after the other installs (build_notebook.py inlines this file verbatim):

    _rep.update(install_noop(_ta, _an, _solv, _rep) or {})

WHY (run archive README, "Phase 1 -- the level atlas")
  On the levels some runs win and others lose, losing runs repeat actions that change nothing far more than
  winning runs: exact no-ops 7.7% vs 1.0% of actions, border-masked 14.6% vs 5.2%. A warning would have had
  something to say in 45 of 73 losing runs, and 58% of those levels' actions came after the first repeat.
  sc25: the click pad spans rows 49-59; losers repeated a pattern whose last click was row 60 -- a silent
  no-op -- for 20-30 steps. sb26: every loser clicked the same dead cell 7-12 times. The model is told
  `board_changed`, but every game ticks an action-budget bar on the border, so a dead click still reads as
  "changed"; and a batch reports only whether ANY of its actions changed anything.

WHAT
  Every executed action (RESETs and level completions excepted) is judged on its own: a no-op leaves the board
  identical outside the outer AGENTFIX_NOOP_BORDER rows/cols, where HUD bars live. No-ops are counted per level
  and per action string. The first user prompt after a step that contained no-ops gets ONE factual line:

      No visible effect from these actions (nothing changed outside the border rows/cols):
      MOUSE(row=60, col=29) (3rd time on this level), SPACE (1st time).

  Facts only -- which action, how often; nothing about what the action should have done. Re-entries of the
  same step (60 s yield) do not repeat the line.

Env switches
  AGENTFIX_NOOP=0          master switch, OFF unless set.
  AGENTFIX_NOOP_BORDER=2   border rows/cols ignored when judging a no-op.

Fail-safe: any exception leaves the engine step and the prompt exactly as they were. Idempotent.
"""
import os as _no_os
from collections import Counter as _no_Counter

_no_on = lambda k, d="0": _no_os.environ.get(k, d).strip() not in ("0", "", "false", "False")


def _no_int_env(key, default):
    try:
        return int(str(_no_os.environ.get(key, default)).strip() or default)
    except Exception:
        return int(default)


NOOP_BORDER = max(0, _no_int_env("AGENTFIX_NOOP_BORDER", 2))
NOOP_MAX_LISTED = 3
_NOOP_STATS = {"actions": 0, "noops": 0, "lines": 0, "errors": 0}


def board_inner(grid, border=None):
    """The grid without its outer `border` rows/cols, as a hashable tuple; None if unusable."""
    b = NOOP_BORDER if border is None else int(border)
    try:
        rows = [tuple(int(v) for v in row) for row in grid]
    except Exception:
        return None
    if len(rows) <= 2 * b or not rows or len(rows[0]) <= 2 * b:
        return tuple(rows)
    return tuple(row[b:len(row) - b] for row in rows[b:len(rows) - b])


def _ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def noop_line(pending):
    """The one prompt line for [(action, times_on_this_level)] (newest last), or '' when there is nothing."""
    if not pending:
        return ""
    latest = {}
    for name, times in pending:
        latest[name] = max(times, latest.get(name, 0))
    items = sorted(latest.items(), key=lambda kv: -kv[1])
    shown = [f"{name} ({_ordinal(times)} time on this level)" for name, times in items[:NOOP_MAX_LISTED]]
    more = len(items) - len(shown)
    return ("No visible effect from these actions (nothing changed outside the border rows/cols): "
            + ", ".join(shown) + (f", +{more} more" if more > 0 else "") + ".")


def _no_error(where, exc):
    _NOOP_STATS["errors"] += 1
    if _NOOP_STATS["errors"] <= 5:
        try:
            print(f"AGENTFIX_EVENT noop_error where={where} {type(exc).__name__}: {exc}", flush=True)
        except Exception:
            pass


def install_noop(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F26_noop", False)
    report["F26_noop_enabled"] = _no_on("AGENTFIX_NOOP")
    if not _no_on("AGENTFIX_NOOP"):
        return report
    if getattr(ta_mod, "_agentfix_noop_installed", False):
        report["F26_noop"] = True
        return report
    S = solv_mod._HarnessGameSession
    TA = ta_mod.ToolAgent
    grid_of = solv_mod._grid_from_state
    _orig_exec = S._execute_action

    def _execute_action(self, action, *args, **kwargs):
        before = level = None
        try:
            if getattr(getattr(action, "id", None), "name", "") != "RESET":
                before = board_inner(grid_of(self.game.current_state))
                level = int(self.game.current_state.levels_completed) + 1
        except Exception as exc:
            _no_error("before", exc)
            before = None
        payload = _orig_exec(self, action, *args, **kwargs)
        if before is None:
            return payload
        try:
            _NOOP_STATS["actions"] += 1
            if isinstance(payload, dict) and not payload.get("level_completed") and not payload.get("run_complete") \
                    and board_inner(grid_of(self.game.current_state)) == before:
                name = str(payload.get("action_display") or payload.get("action_name") or "?")
                ledger = self.__dict__.setdefault("_agentfix_noop_ledger", {})
                counts = ledger.setdefault(level, _no_Counter())
                counts[name] += 1
                _NOOP_STATS["noops"] += 1
                agent = getattr(self, "analyzer", None)
                if agent is not None:
                    agent.__dict__.setdefault("_agentfix_noop_pending", []).append((name, counts[name]))
        except Exception as exc:
            _no_error("after", exc)
        return payload

    _orig_lines = TA._summarized_knowledge_lines

    def _summarized_knowledge_lines(self):
        stock = _orig_lines(self)
        try:
            pending = self.__dict__.get("_agentfix_noop_pending") or []
            if not pending:
                return stock
            self.__dict__["_agentfix_noop_pending"] = []
            line = noop_line(pending)
            if not line:
                return stock
            _NOOP_STATS["lines"] += 1
            try:
                print(f"AGENTFIX_EVENT noop game={getattr(self, '_agentfix_state', '?')} listed={len(set(n for n, _ in pending))} "
                      f"max_repeat={max(t for _, t in pending)}", flush=True)
            except Exception:
                pass
            return [*stock, line]
        except Exception as exc:
            _no_error("line", exc)
            return stock

    S._execute_action = _execute_action
    TA._summarized_knowledge_lines = _summarized_knowledge_lines
    for fn in (S._execute_action, TA._summarized_knowledge_lines):
        try:
            fn._agentfix = True
        except Exception:
            pass
    ta_mod._agentfix_noop_installed = True
    report["F26_noop"] = True
    report["noop_border"] = NOOP_BORDER
    report["noop_stats"] = _NOOP_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
