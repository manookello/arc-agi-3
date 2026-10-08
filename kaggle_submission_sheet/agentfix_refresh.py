"""agentfix_refresh: F20, a fresh context for a level that has stalled, for the SHIPPED Duck agent.

Applied from the kernel cell AFTER agentfix.install / install_anim / install_sheet, with the same
modules (kaggle_submission_sheet/build_notebook.py inlines this file verbatim into that cell):

    _rep.update(install_refresh(_ta, _an, _solv, _rep) or {})

WHY
  Four NVFP4-family public-25 runs (197 level attempts; data/run_archive/README.md, 2026-09-27):
  115 of 122 cleared levels were cleared within 16 analysis steps of reaching the level, and a step
  spent past step 16 on one level cleared 2.9 levels per 100 steps against 7.5 in a level's first
  16. 25 of 75 unfinished levels ran past 16 steps. A controlled study on the competition forum
  (topic 743723) found that stuck and successful runs of the same game diverge within the first
  moves of a level: the goal judgement is formed early and then defended. What carries that
  judgement from turn to turn is the persistent chat history and the world-model notes that every
  user prompt repeats.

WHAT
  At the start of an analysis step, once the game has spent REFRESH_STEPS analysis steps on the
  current level (since reaching it, or since the last refresh), the agent's persistent chat history
  is emptied and the per-level world-model notes are cleared -- the same six keys the stock agent
  clears on a level-up (tool_agent.py:1118); `cross_level_notes` survives. The engine, the board,
  the action counter and the sandbox `history` (every earlier frame and action) are untouched. The
  next user prompt carries one factual line saying so; nothing about the game is narrated.

  Steps are counted per distinct `analysis_step`: a turn that yields at the 60 s budget re-enters
  with the same step and is not counted twice. A level change resets the count; GAME_OVER (a level
  retry) does not. A new game (a new runtime state path) starts from zero.

Env switches
  AGENTFIX_REFRESH=0          master switch, OFF unless set; 0 -> nothing here is patched.
  AGENTFIX_REFRESH_STEPS=16   analysis steps on one level before each refresh.

Fail-safe: any exception in the bookkeeping leaves the stock call path untouched. Idempotent.
"""
import os as _rf_os

_rf_on = lambda k, d="0": _rf_os.environ.get(k, d).strip() not in ("0", "", "false", "False")


def _rf_int_env(key, default):
    try:
        return int(str(_rf_os.environ.get(key, default)).strip() or default)
    except Exception:
        return int(default)


REFRESH_STEPS = max(1, _rf_int_env("AGENTFIX_REFRESH_STEPS", 16))
REFRESH_LEVEL_KEYS = ("world_model", "goal_model", "action_model", "recent_findings",
                      "open_questions", "current_plan")
_REFRESH_STATS = {"steps": 0, "refreshes": 0, "games": 0, "errors": 0}
_REFRESH_GAMES = set()


def refresh_note(spent):
    """The one line the model is told. Facts only: what the harness did, and where the evidence is."""
    return (f"Harness note: after {spent} turns on this level without completing it, the conversation "
            "and working notes for this level were cleared. Every earlier action and frame is still "
            "available in `history`.")


def _rf_tag(session_key):
    """Game id from the runtime state path (`artifacts/<game>_p<pass>_<file>`). Every game's state file
    lives in the same `artifacts/` dir, so the dir name alone tags nothing (sheetu12b-refresh v1)."""
    parts = [p for p in str(session_key).replace("\\", "/").split("/") if p]
    name = parts[-1] if parts else "?"
    return name.split("_p", 1)[0] if "_p" in name else name


def _rf_error(where, exc):
    """Count a swallowed error; print the first few so a run can be checked for module errors."""
    _REFRESH_STATS["errors"] += 1
    if _REFRESH_STATS["errors"] <= 5:
        try:
            print(f"AGENTFIX_EVENT refresh_error where={where} {type(exc).__name__}: {exc}", flush=True)
        except Exception:
            pass


def refresh_tick(agent, analysis_step, session_key, steps_per_refresh=None):
    """Count one analyze() call against the current level; refresh the agent's context when due.

    Returns True when this call refreshed. `session_key` is the game's runtime state path. The solver
    builds a fresh ToolAgent per game (solver.py:1223), so this only guards against reuse."""
    every = REFRESH_STEPS if steps_per_refresh is None else max(1, int(steps_per_refresh))
    st = agent.__dict__.get("_agentfix_refresh")
    fresh_session = st is None or st.get("session") != session_key
    if fresh_session:
        st = {"session": session_key, "step": None, "level": None, "count": 0, "refreshes": 0}
        agent.__dict__["_agentfix_refresh"] = st
        agent.__dict__["_agentfix_refresh_note"] = ""
    elif analysis_step is not None and analysis_step == st["step"]:
        return False                                  # a yield re-entry of the same analysis step
    st["step"] = analysis_step
    last = None if fresh_session else getattr(agent, "_last_action_result", None)  # stale across games
    level = last.get("level") if isinstance(last, dict) else None
    if level != st["level"]:
        st["level"] = level
        st["count"] = 0
    st["count"] += 1
    _REFRESH_STATS["steps"] += 1
    spent = st["count"] - 1                           # steps already spent on this level
    if spent <= 0 or spent % every != 0:
        return False
    history = getattr(agent, "_history_messages", None)
    if isinstance(history, list):
        agent._history_messages = []
    knowledge = getattr(agent, "_summarized_knowledge", None)
    if isinstance(knowledge, dict):
        for key in REFRESH_LEVEL_KEYS:
            if key in knowledge:
                knowledge[key] = ""
    agent.__dict__["_agentfix_refresh_note"] = refresh_note(spent)
    st["refreshes"] += 1
    _REFRESH_STATS["refreshes"] += 1
    if session_key not in _REFRESH_GAMES:
        _REFRESH_GAMES.add(session_key)
        _REFRESH_STATS["games"] = len(_REFRESH_GAMES)
    try:
        print(f"AGENTFIX_EVENT refresh state={_rf_tag(session_key)} level={level} steps={spent} "
              f"n={st['refreshes']} history_msgs={len(history) if isinstance(history, list) else '?'}",
              flush=True)
    except Exception:
        pass
    return True


def install_refresh(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F20_refresh", False)
    report["F20_refresh_enabled"] = _rf_on("AGENTFIX_REFRESH")
    report["refresh_steps"] = REFRESH_STEPS
    if not _rf_on("AGENTFIX_REFRESH"):
        return report
    if getattr(ta_mod, "_agentfix_refresh_installed", False):
        report["F20_refresh"] = True
        report["note_refresh"] = "already installed"
        return report

    TA = ta_mod.ToolAgent

    # -- 1. the counter, outermost around analyze(): it must run before agentfix's own wrapper
    #       snapshots the history (h0) and before the stock loop builds its first message list.
    _orig_analyze = TA.analyze

    def analyze(self, state_path, action_num, *args, **kwargs):
        try:
            refresh_tick(self, kwargs.get("analysis_step"), str(state_path))
        except Exception as exc:
            _rf_error("analyze", exc)
        return _orig_analyze(self, state_path, action_num, *args, **kwargs)

    TA.analyze = analyze

    # -- 2. the note: appended to the world-model block of the NEXT user prompt, exactly once.
    #       (_summarized_knowledge_lines has one caller, _build_user_prompt, tool_agent.py:1236.)
    _orig_lines = TA._summarized_knowledge_lines

    def _summarized_knowledge_lines(self):
        stock = _orig_lines(self)
        try:
            note = str(self.__dict__.get("_agentfix_refresh_note", "") or "")
            if not note:
                return stock
            self.__dict__["_agentfix_refresh_note"] = ""
            return [*stock, note]
        except Exception as exc:
            _rf_error("knowledge_lines", exc)
            return stock

    TA._summarized_knowledge_lines = _summarized_knowledge_lines

    for fn in (TA.analyze, TA._summarized_knowledge_lines):
        try:
            fn._agentfix = True
        except Exception:
            pass
    ta_mod._agentfix_refresh_installed = True
    report["F20_refresh"] = True
    report["refresh_stats"] = _REFRESH_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
