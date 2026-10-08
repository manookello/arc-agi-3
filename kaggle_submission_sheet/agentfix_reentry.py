"""agentfix_reentry: F25, a yield re-entry continues the turn instead of restating it, for the SHIPPED Duck.

Applied from the kernel cell after the other installs (build_notebook.py inlines this file verbatim):

    _rep.update(install_reentry(_ta, _an, _solv, _rep) or {})

WHY
  LOCAL_ANALYZER_YIELD_SECONDS=60 (Tufa's own default) makes analyze() return to the solver once a turn
  has run 60 s, and with ~3 requests served and ~22 queued a single request takes ~3 minutes. So 44% of
  analyze() calls are re-entries of the same analysis step with nothing executed in between (control run:
  494 of 1,059). Each re-entry builds a brand-new user message: the full instruction block, the world-model
  block, the executed-actions summary of the PREVIOUS step (which reads as if it had just happened again)
  and a new board image. That text is ~1 K tokens of duplicate history per re-entry, in a context budget
  that already trims history on 74% of requests.

WHAT
  A re-entry is an analyze() call with the same `analysis_step` as the previous call and the same
  executed-action count (no action ran in between). On a re-entry the user prompt TEXT becomes one
  continuation line plus the valid-actions line. Everything else is built exactly as before -- the original
  prompt builder still runs first (so F13/F19/F23 capture their frames and the sheet), and the board image
  and any frame sheet are still attached to the message. A new step, or any executed action, gets the full
  stock prompt. Nothing about the game is narrated.

Env switches
  AGENTFIX_REENTRY=0   master switch, OFF unless set.

Fail-safe: any exception returns the stock prompt. Idempotent.
"""
import os as _re_os
import re as _re_re

_re_on = lambda k, d="0": _re_os.environ.get(k, d).strip() not in ("0", "", "false", "False")
_REENTRY_STATS = {"calls": 0, "reentries": 0, "errors": 0}
_VALID_RX = _re_re.compile(r"^Valid actions right now:.*$", _re_re.M)


def continuation_text(step, stock_text):
    valid = _VALID_RX.search(str(stock_text or ""))
    head = (f"Continuing the same turn (analysis step {step}): no action has been executed since your previous "
            "message, so the board and the game state are unchanged. Continue from your last tool result; "
            "when ready, call `action(actions)` from the `python` tool.")
    return head + ("\n" + valid.group(0) if valid else "")


def reentry_tick(agent, analysis_step):
    """Flag this analyze() call as a re-entry (True) or a fresh turn (False)."""
    last = getattr(agent, "_last_action_result", None)
    done = last.get("action_num") if isinstance(last, dict) else None
    prev = agent.__dict__.get("_agentfix_reentry_prev")
    here = (analysis_step, done)
    agent.__dict__["_agentfix_reentry_prev"] = here
    flag = analysis_step is not None and prev is not None and prev == here
    agent.__dict__["_agentfix_reentry"] = flag
    _REENTRY_STATS["calls"] += 1
    _REENTRY_STATS["reentries"] += flag
    return flag


def install_reentry(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F25_reentry", False)
    report["F25_reentry_enabled"] = _re_on("AGENTFIX_REENTRY")
    if not _re_on("AGENTFIX_REENTRY"):
        return report
    if getattr(ta_mod, "_agentfix_reentry_installed", False):
        report["F25_reentry"] = True
        return report
    TA = ta_mod.ToolAgent
    _orig_analyze = TA.analyze
    _orig_prompt = TA._build_user_prompt

    def analyze(self, state_path, action_num, *args, **kwargs):
        try:
            if getattr(self, "_agentfix_reentry_session", None) != str(state_path):   # a new game: forget
                self.__dict__["_agentfix_reentry_session"] = str(state_path)
                self.__dict__["_agentfix_reentry_prev"] = None
            reentry_tick(self, kwargs.get("analysis_step"))
        except Exception:
            _REENTRY_STATS["errors"] += 1
            self.__dict__["_agentfix_reentry"] = False
        return _orig_analyze(self, state_path, action_num, *args, **kwargs)

    def _build_user_prompt(self, action_num, *args, **kwargs):
        text = _orig_prompt(self, action_num, *args, **kwargs)      # always: side effects (sheet entries, notes)
        try:
            if self.__dict__.get("_agentfix_reentry"):
                prev = self.__dict__.get("_agentfix_reentry_prev") or (None, None)
                try:
                    print(f"AGENTFIX_EVENT reentry game={getattr(self, '_agentfix_state', '?')} step={prev[0]}", flush=True)
                except Exception:
                    pass
                return continuation_text(prev[0], text)
        except Exception:
            _REENTRY_STATS["errors"] += 1
        return text

    TA.analyze = analyze
    TA._build_user_prompt = _build_user_prompt
    for fn in (TA.analyze, TA._build_user_prompt):
        try:
            fn._agentfix = True
        except Exception:
            pass
    ta_mod._agentfix_reentry_installed = True
    report["F25_reentry"] = True
    report["reentry_stats"] = _REENTRY_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
