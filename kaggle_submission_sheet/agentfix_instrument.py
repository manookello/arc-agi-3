"""agentfix_instrument: F22, model-invisible measurements for every kaggle_submission_sheet arm.

Applied from the kernel cell after the other agentfix installs (build_notebook.py inlines this file):

    _rep.update(install_instrument(_ta, _an, _solv, _rep) or {})

WHAT
  AGENTFIX_EVENT trim game=<id> in=<n> out=<m> dropped=<n-m> est=<tokens> budget=<tokens> imgs=<k>
      printed whenever `_trim_messages_for_context` drops history to fit the context budget -- the
      truncation that the AGENTFIX_TIMING prompt-token counts alone cannot show. `imgs` counts image
      parts left in the trimmed request, so visual-history arms can be read against it.
  Nothing the model sees changes: the wrapper returns the original function's result untouched.

Env switches
  AGENTFIX_INSTRUMENT=1   on by default in these arms; 0 -> nothing is patched.
"""
import os as _in_os

_in_on = lambda k, d="1": _in_os.environ.get(k, d).strip() not in ("0", "", "false", "False")
_INSTRUMENT_STATS = {"trims": 0, "errors": 0}


def count_images(messages):
    n = 0
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            n += sum(1 for part in content if isinstance(part, dict) and part.get("type") == "image_url")
    return n


def install_instrument(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F22_instrument", False)
    if not _in_on("AGENTFIX_INSTRUMENT"):
        return report
    if getattr(ta_mod, "_agentfix_instrument_installed", False):
        report["F22_instrument"] = True
        return report
    TA = ta_mod.ToolAgent
    _orig_trim = TA._trim_messages_for_context

    def _trim_messages_for_context(self, messages, *args, **kwargs):
        out = _orig_trim(self, messages, *args, **kwargs)
        try:
            n_in, n_out = len(messages or []), len(out or [])
            if n_out < n_in:
                _INSTRUMENT_STATS["trims"] += 1
                try:
                    est = int(self._estimate_request_input_tokens(out, tools=kwargs.get("tools")))
                except Exception:
                    est = -1
                print(f"AGENTFIX_EVENT trim game={getattr(self, '_agentfix_state', '?')} in={n_in} out={n_out} "
                      f"dropped={n_in - n_out} est={est} budget={getattr(self, '_context_budget_tokens', '?')} "
                      f"imgs={count_images(out)}", flush=True)
        except Exception:
            _INSTRUMENT_STATS["errors"] += 1
        return out

    TA._trim_messages_for_context = _trim_messages_for_context
    try:
        TA._trim_messages_for_context._agentfix = True
    except Exception:
        pass
    ta_mod._agentfix_instrument_installed = True
    report["F22_instrument"] = True
    report["instrument_stats"] = _INSTRUMENT_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
