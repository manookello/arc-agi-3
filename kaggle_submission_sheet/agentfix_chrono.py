"""agentfix_chrono: F23, the CHRONOLOGICAL frame sheet for the SHIPPED Duck agent.

Applied from the kernel cell AFTER install_sheet(...) (F19), in the same cell namespace
(kaggle_submission_sheet/build_notebook.py inlines this file verbatim into that cell):

    _rep.update(install_chrono(_ta, _an, _solv, _rep) or {})

WHY
  F19's contact sheet shows the intermediate frames of the LAST action only. A step usually executes
  a batch (the upstream runs average ~4 actions per executed step), so the animations of every
  earlier action in the batch never reach the model, and the sheet never shows the board the step
  started from. F23 makes the sheet the whole step, in order, with nothing interpreted.

WHAT
  When at least one action of the last executed step animated, ONE sheet replaces F19's, built from
  every action of that step, chronologically:

      0      the board before the step
      a.i    intermediate frame i of action a (i = the engine's ORIGINAL frame number, 1-based)
      a.E    the board after action a; the LAST one is the current board and is drawn with a black
             border (labels use F19's 3x5 digit glyphs plus '.' and 'E'; an 'S' or 'N' at that size
             reads as '5' or 'M', so the start is '0' and the end is marked by the border)

  The one text line lists each action exactly as it was executed -- original coordinates included,
  e.g. `1=MOUSE(row=12, col=34) (4 frames)` -- and the panel order. Coordinates, labels and counts
  only; nothing says what an animation means. If the step has more panels than
  AGENTFIX_CHRONO_MAX_PANELS, the selection is explicit (the start and the final board always, then
  action ends latest first, then evenly spaced intermediates) and the line says `K of N panels
  shown`. Anything that
  cannot be rendered means no sheet and no line (F19's all-or-none rule), never a partial claim.
  F19's strip-old rule still applies: only the newest user message carries a sheet.

  Frames exist only for the newest AGENTFIX_ANIM_KEEP history entries (F13), so the arm raises that
  from 3 to 8; an action whose frames were not kept is listed as such rather than silently dropped.

Env switches
  AGENTFIX_CHRONO=0             master switch, OFF unless set; 0 -> F19 exactly as upstream.
  AGENTFIX_CHRONO_MAX_PANELS=8  panels on one sheet, END and S included.

Fail-safe: any exception leaves F19's own sheet builder in charge. Idempotent.
"""
import base64 as _ch_b64
import io as _ch_io
import os as _ch_os

_ch_on = lambda k, d="0": _ch_os.environ.get(k, d).strip() not in ("0", "", "false", "False")


def _ch_int_env(key, default):
    try:
        return int(str(_ch_os.environ.get(key, default)).strip() or default)
    except Exception:
        return int(default)


CHRONO_MAX_PANELS = max(2, _ch_int_env("AGENTFIX_CHRONO_MAX_PANELS", 8))
CHRONO_BORDER = 3                      # px; fits inside F19's 4 px panel padding
_CHRONO_GLYPHS = {                     # 3x5, added to F19's digit glyphs for the panel labels
    ".": ("000", "000", "000", "000", "010"),
    "E": ("111", "100", "111", "100", "111"),
}
_CHRONO_STATS = {"sheets": 0, "multi_action": 0, "truncated": 0, "unavailable": 0, "errors": 0}


def _ch_keep(total, cap):
    """Evenly spaced indices, first and last included (F13/F19's rule)."""
    if total <= 0 or cap <= 0:
        return []
    if total <= cap:
        return list(range(total))
    if cap == 1:
        return [total - 1]
    return sorted({int(round(i * (total - 1) / float(cap - 1))) for i in range(cap)})


def chrono_items(step_entries, start_entry):
    """([(label, frame, kind)], [(a, action, total_frames, kept_frames)]) in chronological order."""
    items, actions = [], []
    if start_entry is not None and getattr(start_entry, "frame", None) is not None:
        items.append(("0", start_entry.frame, "start"))
    count = len(step_entries)
    for a, entry in enumerate(step_entries, 1):
        captured = [f for f in (getattr(entry, "frames", ()) or ()) if f is not None]
        total = max(int(getattr(entry, "frame_count", 0) or 0), len(captured))
        for position, item in enumerate(captured):
            index = item.get("index", position) if isinstance(item, dict) else position
            items.append((f"{a}.{int(index) + 1}", item, "inter"))
        items.append((f"{a}.E", entry.frame, "final" if a == count else "end"))
        actions.append((a, str(getattr(entry, "action", "") or "").strip(), total, len(captured)))
    return items, actions


def chrono_select(items, cap):
    """Indices of the panels to draw, chronological. START and END always; then the latest action
    ends; then evenly spaced intermediate frames."""
    if len(items) <= cap:
        return list(range(len(items)))
    keep = {i for i, (_, _, kind) in enumerate(items) if kind in ("final", "start")}
    for i in reversed([i for i, (_, _, kind) in enumerate(items) if kind == "end"]):
        if len(keep) >= cap:
            break
        keep.add(i)
    inters = [i for i, (_, _, kind) in enumerate(items) if kind == "inter"]
    room = cap - len(keep)
    if room > 0 and inters:
        keep.update(inters[j] for j in _ch_keep(len(inters), room))
    return sorted(keep)


def chrono_line(prefix, actions, labels, shown, total, scale, has_start):
    parts = []
    for a, name, frames, kept in actions:
        if frames <= 0:
            note = "no animation"
        elif kept >= frames:
            note = f"{frames} frame{'s' if frames != 1 else ''}"
        else:
            note = f"{frames} frames, {kept} kept"
        parts.append(f"{a}={name or '?'} ({note})")
    count = f" ({shown} of {total} panels shown)" if shown < total else ""
    legend = ("0 = board before the step, " if has_start else "") + (
        f"a.i = frame i of action a, a.E = board after action a, {labels[-1]} (black border) = current board")
    return (f"{prefix} chronological, last step's actions: {'; '.join(parts)}. Panels left-to-right/"
            f"top-to-bottom = {', '.join(labels)}{count}; {legend}; integer scale {scale}; act in ORIGINAL "
            f"board coordinates, never sheet coordinates.")


def _ch_border(rendered, panel_index):
    """(data url, png bytes) with a black border drawn in the padding around one panel."""
    from PIL import Image
    raw = _ch_b64.b64decode(rendered["url"].split(",", 1)[1])
    image = Image.open(_ch_io.BytesIO(raw)).convert("RGB")
    x0, y0, x1, y1 = rendered["panels"][panel_index]["box_xyxy"]
    t = CHRONO_BORDER
    for bx0, by0, bx1, by1 in ((x0 - t, y0 - t, x1 + t, y0), (x0 - t, y1, x1 + t, y1 + t),
                               (x0 - t, y0, x0, y1), (x1, y0, x1 + t, y1)):
        bx0, by0 = max(0, bx0), max(0, by0)
        bx1, by1 = min(image.width, bx1), min(image.height, by1)
        if bx1 > bx0 and by1 > by0:
            image.paste(Image.new("RGB", (bx1 - bx0, by1 - by0), (0, 0, 0)), (bx0, by0))
    buffer = _ch_io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + _ch_b64.b64encode(buffer.getvalue()).decode("ascii"), buffer.tell()


def _chrono_sheet_build(agent, current_frame):
    """Drop-in for F19's `_sheet_build`: (line, image part, meta) for the last step, or None."""
    entries = list(getattr(agent, "_sheet_entries", None) or [])
    summary = getattr(agent, "_last_step_summary", None)
    try:
        n = int(summary.get("executed_count") or 0) if isinstance(summary, dict) else 0
    except (TypeError, ValueError):
        n = 0
    acted = [i for i, e in enumerate(entries) if str(getattr(e, "action", "") or "").strip()]
    if n <= 0 or not acted:
        return None
    n = min(n, len(acted))
    step_entries = entries[-n:]
    if any(not str(getattr(e, "action", "") or "").strip() for e in step_entries):
        return None                                        # the step does not line up with history
    if not any(getattr(e, "frames", ()) for e in step_entries):
        return None                                        # nothing animated: no sheet, as F19
    start_entry = entries[-n - 1] if len(entries) > n else None
    items, actions = chrono_items(step_entries, start_entry)
    keep = chrono_select(items, CHRONO_MAX_PANELS)
    rows, labels = [], []
    for i in keep:
        grid = _sheet_rows(items[i][1])                    # noqa: F821 -- F19, same cell namespace
        if not grid:
            _CHRONO_STATS["unavailable"] += 1
            return None                                    # all-or-none
        rows.append(grid)
        labels.append(items[i][0])
    rendered = _sheet_render(rows, labels)                 # noqa: F821
    if rendered is None:
        _CHRONO_STATS["unavailable"] += 1
        return None
    url, png_bytes = _ch_border(rendered, len(labels) - 1)   # the final board is always kept, always last
    line = chrono_line(SHEET_LINE_PREFIX, actions, labels, len(keep), len(items),  # noqa: F821
                       rendered["scale"], items[0][2] == "start")
    reference = _sheet_reference_pixels(current_frame)     # noqa: F821
    meta = {"shown": len(keep), "total": len(items), "labels": labels, "line": line, "actions": len(actions),
            "end_box": rendered["panels"][-1]["box_xyxy"],
            "boxes": [panel["box_xyxy"] for panel in rendered["panels"]],
            "scale": rendered["scale"], "canvas": rendered["canvas"], "pixels": rendered["pixels"],
            "png_bytes": png_bytes, "est_tokens": _sheet_tokens(rendered["pixels"], reference),  # noqa: F821
            "truncated": len(keep) < len(items)}
    _CHRONO_STATS["sheets"] += 1
    _CHRONO_STATS["multi_action"] += len(actions) > 1
    _CHRONO_STATS["truncated"] += meta["truncated"]
    try:
        print("AGENTFIX_EVENT chrono game=%s actions=%d panels=%d/%d canvas=%dx%d est_tokens=%d"
              % (getattr(agent, "_agentfix_state", "?"), len(actions), len(keep), len(items),
                 rendered["canvas"][0], rendered["canvas"][1], meta["est_tokens"]), flush=True)
    except Exception:
        pass
    return line, {"type": "image_url", "image_url": {"url": url}}, meta


def install_chrono(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F23_chrono", False)
    report["F23_chrono_enabled"] = _ch_on("AGENTFIX_CHRONO")
    if not _ch_on("AGENTFIX_CHRONO"):
        return report
    ns = globals()
    if getattr(ns.get("_sheet_build"), "_chrono", False):
        report["F23_chrono"] = True
        report["note_chrono"] = "already installed"
        return report
    needed = ("_sheet_build", "_sheet_rows", "_sheet_render", "_sheet_tokens", "_sheet_reference_pixels",
              "_SHEET_GLYPHS", "SHEET_LINE_PREFIX")
    missing = [name for name in needed if name not in ns]
    if missing or not getattr(ta_mod, "_agentfix_sheet_installed", False):
        report["chrono_error"] = f"F19 not installed or missing {missing}"
        return report                                      # F19 (or nothing) stays in charge
    fallback = ns["_sheet_build"]

    def _sheet_build_chrono(agent, current_frame):
        try:
            return _chrono_sheet_build(agent, current_frame)
        except Exception as exc:
            _CHRONO_STATS["errors"] += 1
            if _CHRONO_STATS["errors"] <= 5:
                try:
                    print(f"AGENTFIX_EVENT chrono_error {type(exc).__name__}: {exc}", flush=True)
                except Exception:
                    pass
            return fallback(agent, current_frame)          # F19's own sheet for this turn

    _sheet_build_chrono._chrono = True
    ns["_SHEET_GLYPHS"].update(_CHRONO_GLYPHS)
    ns["_sheet_build"] = _sheet_build_chrono
    report["F23_chrono"] = True
    report["chrono_max_panels"] = CHRONO_MAX_PANELS
    report["chrono_stats"] = _CHRONO_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
