"""agentfix_memory: F21, durable mechanics that survive a level change, for the SHIPPED Duck agent.

Applied from the kernel cell AFTER agentfix.install(...) (which installs F3), with the same modules
(kaggle_submission_sheet/build_notebook.py inlines this file verbatim into that cell):

    _rep.update(install_memory(_ta, _an, _solv, _rep) or {})

WHY
  The agent's notes have seven labelled blocks. On a level-up the stock agent clears six of them --
  world model, goal model, ACTION MODEL, findings, open questions, plan -- and keeps only
  `Cross-level notes`, which the model almost never writes (level-memory analysis, run archive
  README). So what the model learned about the game's mechanics (what each action does, how objects
  interact) is thrown away at every level boundary, and the next level starts from zero.
  F3 already stops the same wipe on GAME_OVER (a level retry), which preserves mechanics after failure.

  The obvious repair has already failed once: `levelmemory_v24` carried the world, goal AND action
  model across level-ups, tagged for re-verification, and lost 22% of its levels -- levels beyond a
  game's first fell 40 -> 21. The archive's reading is that the previous level's world model (its
  layout and coordinates) misleads the model on the new layout. F21 is the narrow variant that was
  never tested: carry ONLY the action model, and ask the model to keep coordinates out of it.

WHAT
  1. On a level-up (not a run completion), the action model is kept, prefixed
     `[carried from level N; re-test on this level]`. The other five level keys are still cleared as
     before; `Cross-level notes` is still kept. When the model rewrites its action model the tag goes
     away with the old text; a stale tag is replaced, never stacked.
  2. One line is appended to the system addendum separating durable mechanics from level-specific
     facts. It is the only model-visible text F21 adds; nothing about any game is narrated.

Env switches
  AGENTFIX_MEMORY_CARRY=0   master switch, OFF unless set; 0 -> nothing here is patched.

Fail-safe: any exception leaves the F3/stock behaviour in place. Idempotent.
"""
import os as _mc_os
import re as _mc_re

_mc_on = lambda k, d="0": _mc_os.environ.get(k, d).strip() not in ("0", "", "false", "False")

MEMORY_TAG_RX = _mc_re.compile(r"^\s*\[carried from level [^\]]*\]\s*")
MEMORY_NOTE = (
    "- Memory across levels: keep `Action model:` to level-independent mechanics that you have "
    "confirmed (what each action does, how objects interact, what counts as progress); put positions, "
    "coordinates and this level's layout in `World model:`. When a new level starts, the action model "
    "is carried over and tagged for re-testing; every other block except `Cross-level notes:` is reset.\n"
)
_MEMORY_STATS = {"carried": 0, "errors": 0}


def memory_carry_text(action_model, old_level):
    """The carried action model: the old text with one fresh tag, or '' when there is nothing to carry."""
    text = MEMORY_TAG_RX.sub("", str(action_model or "")).strip()
    if not text:
        return ""
    label = f"level {old_level}" if old_level is not None else "the previous level"
    return f"[carried from {label}; re-test on this level] {text}"


def _mc_error(where, exc):
    _MEMORY_STATS["errors"] += 1
    if _MEMORY_STATS["errors"] <= 5:
        try:
            print(f"AGENTFIX_EVENT memory_error where={where} {type(exc).__name__}: {exc}", flush=True)
        except Exception:
            pass


def install_memory(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F21_memory", False)
    report["F21_memory_enabled"] = _mc_on("AGENTFIX_MEMORY_CARRY")
    if not _mc_on("AGENTFIX_MEMORY_CARRY"):
        return report
    if getattr(ta_mod, "_agentfix_memory_installed", False):
        report["F21_memory"] = True
        report["note_memory"] = "already installed"
        return report

    TA = ta_mod.ToolAgent
    _orig_update = TA._update_summarized_knowledge_from_step_summary   # F3's version when F3 is on

    def _update_summarized_knowledge_from_step_summary(self):
        carry = ""
        summary = getattr(self, "_last_step_summary", None)
        try:
            if isinstance(summary, dict) and summary.get("level_transition") and not summary.get("run_complete"):
                knowledge = getattr(self, "_summarized_knowledge", None) or {}
                try:
                    new_level = int(summary.get("level"))
                    old_level = new_level - 1 if new_level > 1 else None
                except (TypeError, ValueError):
                    old_level = None
                carry = memory_carry_text(knowledge.get("action_model", ""), old_level)
        except Exception as exc:
            _mc_error("read", exc)
            carry = ""
        _orig_update(self)
        if carry:
            try:
                self._summarized_knowledge["action_model"] = carry
                _MEMORY_STATS["carried"] += 1
                print(f"AGENTFIX_EVENT memory_carry game={getattr(self, '_agentfix_state', '?')} "
                      f"level={summary.get('level')} chars={len(carry)}", flush=True)
            except Exception as exc:
                _mc_error("write", exc)

    TA._update_summarized_knowledge_from_step_summary = _update_summarized_knowledge_from_step_summary
    try:
        if MEMORY_NOTE not in ta_mod.STRUCTURED_RUNTIME_STATE_ADDENDUM:
            ta_mod.STRUCTURED_RUNTIME_STATE_ADDENDUM = ta_mod.STRUCTURED_RUNTIME_STATE_ADDENDUM + MEMORY_NOTE
    except Exception as exc:
        _mc_error("addendum", exc)
    try:
        TA._update_summarized_knowledge_from_step_summary._agentfix = True
    except Exception:
        pass
    ta_mod._agentfix_memory_installed = True
    report["F21_memory"] = True
    report["memory_stats"] = _MEMORY_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
