"""agentfix_idle: F27, an investigation budget per step, for the SHIPPED Duck agent.

Applied from the kernel cell after the other installs (build_notebook.py inlines this file verbatim):

    _rep.update(install_idle(_ta, _an, _solv, _rep) or {})

WHY (run archive README, "Phase 1 -- the level atlas")
  The largest pool of lost score is CLOCK: frontier levels that got <= 8 analysis steps before time ran out
  (public value ~11 of the +16.6 on the target list). Games that end that way spend a mean 33-37% of their
  clock in streaks of >= 3 consecutive analyze() calls that do not act; 95% of those calls are one
  investigation request ended by the 60 s yield. Steps with 5+ calls precede a level-up no more often than
  1-call steps (22-23% vs 19% within 3 steps), so per unit of clock they yield about 5x less.

WHAT
  Consecutive analyze() calls of the same analysis step with no action in between are counted (the same test
  F25 used). When a step has already used AGENTFIX_IDLE_CALLS such calls, the next user prompt gets ONE line:

      Harness note: this step has used 3 turns without executing an action. Execute your best current
      candidate now; its result is evidence too.

  Once per step. Nothing is refused or executed on the model's behalf.

Env switches
  AGENTFIX_IDLE=0         master switch, OFF unless set.
  AGENTFIX_IDLE_CALLS=3   non-acting calls in one step before the line.

Fail-safe: any exception leaves the stock call path untouched. Idempotent.
"""
import os as _id_os

_id_on = lambda k, d="0": _id_os.environ.get(k, d).strip() not in ("0", "", "false", "False")


def _id_int_env(key, default):
    try:
        return int(str(_id_os.environ.get(key, default)).strip() or default)
    except Exception:
        return int(default)


IDLE_CALLS = max(1, _id_int_env("AGENTFIX_IDLE_CALLS", 3))
_IDLE_STATS = {"calls": 0, "nudges": 0, "errors": 0}


def idle_note(n):
    return (f"Harness note: this step has used {n} turns without executing an action. Execute your best "
            "current candidate now; its result is evidence too.")


def idle_tick(agent, analysis_step, session_key, calls_needed=None):
    """Count this analyze() call; return True when the line is due (exactly once per step)."""
    need = IDLE_CALLS if calls_needed is None else max(1, int(calls_needed))
    st = agent.__dict__.get("_agentfix_idle")
    if st is None or st.get("session") != session_key:
        st = {"session": session_key, "step": None, "done": None, "idle": 0, "nudged": False}
        agent.__dict__["_agentfix_idle"] = st
    last = getattr(agent, "_last_action_result", None)
    done = last.get("action_num") if isinstance(last, dict) else None
    _IDLE_STATS["calls"] += 1
    if analysis_step is not None and analysis_step == st["step"] and done == st["done"]:
        st["idle"] += 1                                   # the previous call of this step did not act
    else:
        st.update(step=analysis_step, done=done, idle=0, nudged=False)
    if st["idle"] >= need and not st["nudged"]:
        st["nudged"] = True
        _IDLE_STATS["nudges"] += 1
        agent.__dict__["_agentfix_idle_note"] = idle_note(st["idle"])
        return True
    return False


def install_idle(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F27_idle", False)
    report["F27_idle_enabled"] = _id_on("AGENTFIX_IDLE")
    if not _id_on("AGENTFIX_IDLE"):
        return report
    if getattr(ta_mod, "_agentfix_idle_installed", False):
        report["F27_idle"] = True
        return report
    TA = ta_mod.ToolAgent
    _orig_analyze = TA.analyze
    _orig_lines = TA._summarized_knowledge_lines

    def analyze(self, state_path, action_num, *args, **kwargs):
        try:
            if idle_tick(self, kwargs.get("analysis_step"), str(state_path)):
                try:
                    print(f"AGENTFIX_EVENT idle game={getattr(self, '_agentfix_state', '?')} "
                          f"step={kwargs.get('analysis_step')} calls={self._agentfix_idle['idle']}", flush=True)
                except Exception:
                    pass
        except Exception:
            _IDLE_STATS["errors"] += 1
        return _orig_analyze(self, state_path, action_num, *args, **kwargs)

    def _summarized_knowledge_lines(self):
        stock = _orig_lines(self)
        try:
            note = str(self.__dict__.get("_agentfix_idle_note", "") or "")
            if not note:
                return stock
            self.__dict__["_agentfix_idle_note"] = ""
            return [*stock, note]
        except Exception:
            _IDLE_STATS["errors"] += 1
            return stock

    TA.analyze = analyze
    TA._summarized_knowledge_lines = _summarized_knowledge_lines
    for fn in (TA.analyze, TA._summarized_knowledge_lines):
        try:
            fn._agentfix = True
        except Exception:
            pass
    ta_mod._agentfix_idle_installed = True
    report["F27_idle"] = True
    report["idle_calls"] = IDLE_CALLS
    report["idle_stats"] = _IDLE_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
