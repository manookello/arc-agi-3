"""agentfix_images: F24, the history shows DISTINCT previous boards, for the SHIPPED Duck agent.

Applied from the kernel cell after install_sheet(...) (build_notebook.py inlines this file verbatim):

    _rep.update(install_images(_ta, _an, _solv, _rep) or {})

WHY
  F1 keeps the board images of the 2 newest image-bearing history messages so the model can compare
  before and after. But 44% of analyze() calls are re-entries after the 60 s yield, and every re-entry
  re-sends the SAME board in a new user message (sheetu12b control run: 1,059 calls, 494 without an
  action). So the "previous" images are very often copies of the current board, and the model loses the
  before-picture that F1 was meant to give it -- at full image cost.

WHAT
  The lever raises F1's persist-time keep to AGENTFIX_IMAGE_KEEP=4 image-bearing messages, then this
  module rewrites the OUTGOING copy of every request (the stored history is untouched):
    * the newest user message keeps its board image (the current board);
    * older board images identical to the current board, or to a board already kept, are dropped;
    * of the rest, the newest AGENTFIX_IMAGES_HISTORY (2) distinct boards are kept, older ones dropped.
  A board image is the image part that follows the stock "Current grid image:" text; F19/F23 sheet images
  are never touched (F19's strip-old handles those). A dropped board also loses its dangling
  "Current grid image:" label, as F1 does. Nothing is added or narrated.

Env switches
  AGENTFIX_IMAGES_DISTINCT=0   master switch, OFF unless set.
  AGENTFIX_IMAGES_HISTORY=2    distinct previous boards kept in the outgoing request.

Fail-safe: any exception sends the request exactly as it would have gone. Idempotent.
"""
import hashlib as _im_hashlib
import os as _im_os

_im_on = lambda k, d="0": _im_os.environ.get(k, d).strip() not in ("0", "", "false", "False")


def _im_int_env(key, default):
    try:
        return int(str(_im_os.environ.get(key, default)).strip() or default)
    except Exception:
        return int(default)


IMAGES_HISTORY = max(0, _im_int_env("AGENTFIX_IMAGES_HISTORY", 2))
BOARD_LABEL = "Current grid image:"
_IMAGES_STATS = {"requests": 0, "dupes_dropped": 0, "old_dropped": 0, "errors": 0}


def _board_positions(content):
    """Indices of board image parts: an image part right after a text part ending with the board label."""
    out = []
    for i in range(1, len(content)):
        part, prev = content[i], content[i - 1]
        if (isinstance(part, dict) and part.get("type") == "image_url" and isinstance(prev, dict)
                and prev.get("type") == "text" and str(prev.get("text", "")).rstrip().endswith(BOARD_LABEL)):
            out.append(i)
    return out


def _url_key(part):
    url = str((part.get("image_url") or {}).get("url", "")) if isinstance(part, dict) else ""
    return _im_hashlib.sha1(url.encode("utf-8")).hexdigest() if url else None


def distinct_boards(messages, history=None):
    """(new message list, dupes dropped, old dropped). Pure; the input list and its dicts are not mutated."""
    keep_n = IMAGES_HISTORY if history is None else int(history)
    users = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"
             and isinstance(m.get("content"), list)]
    if not users:
        return list(messages), 0, 0
    newest = users[-1]
    seen = set()
    for pos in _board_positions(messages[newest]["content"]):
        key = _url_key(messages[newest]["content"][pos])
        if key:
            seen.add(key)
    out = list(messages)
    kept = dupes = old = 0
    for index in reversed(users[:-1]):
        content = messages[index]["content"]
        drop = set()
        for pos in reversed(_board_positions(content)):
            key = _url_key(content[pos])
            if key is None:
                continue
            if key in seen:
                drop.add(pos)
                dupes += 1
            elif kept >= keep_n:
                drop.add(pos)
                old += 1
            else:
                seen.add(key)
                kept += 1
        if not drop:
            continue
        parts = []
        for i, part in enumerate(content):
            if i in drop:
                continue
            if i + 1 in drop and isinstance(part, dict) and part.get("type") == "text":
                text = str(part.get("text", "")).rstrip()
                text = text[: -len(BOARD_LABEL)].rstrip() if text.endswith(BOARD_LABEL) else text
                if not text:
                    continue
                part = {**part, "text": text}
            parts.append(part)
        if len(parts) == 1 and isinstance(parts[0], dict) and parts[0].get("type") == "text":
            out[index] = {**messages[index], "content": parts[0]["text"]}
        else:
            out[index] = {**messages[index], "content": parts}
    return out, dupes, old


def install_images(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F24_images", False)
    report["F24_images_enabled"] = _im_on("AGENTFIX_IMAGES_DISTINCT")
    if not _im_on("AGENTFIX_IMAGES_DISTINCT"):
        return report
    if getattr(ta_mod, "_agentfix_images_installed", False):
        report["F24_images"] = True
        return report
    TA = ta_mod.ToolAgent
    _orig_chat = TA._chat_completion

    def _chat_completion(self, messages, *args, **kwargs):
        try:
            new, dupes, old = distinct_boards(messages)
            _IMAGES_STATS["requests"] += 1
            _IMAGES_STATS["dupes_dropped"] += dupes
            _IMAGES_STATS["old_dropped"] += old
            if dupes:
                try:
                    print(f"AGENTFIX_EVENT images game={getattr(self, '_agentfix_state', '?')} dupes={dupes} old={old}",
                          flush=True)
                except Exception:
                    pass
            messages = new
        except Exception as exc:
            _IMAGES_STATS["errors"] += 1
            if _IMAGES_STATS["errors"] <= 5:
                try:
                    print(f"AGENTFIX_EVENT images_error {type(exc).__name__}: {exc}", flush=True)
                except Exception:
                    pass
        return _orig_chat(self, messages, *args, **kwargs)

    TA._chat_completion = _chat_completion
    try:
        TA._chat_completion._agentfix = True
    except Exception:
        pass
    ta_mod._agentfix_images_installed = True
    report["F24_images"] = True
    report["images_history"] = IMAGES_HISTORY
    report["images_stats"] = _IMAGES_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
