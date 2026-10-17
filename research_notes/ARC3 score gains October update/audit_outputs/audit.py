"""Stream request logs; dedupe messages; inventory prompt text the model saw; regex-census the model's reasoning.

Read-only. Usage: python -I audit.py OUTDIR log1.jsonl [log2.jsonl ...]
"""
import json, re, sys, os, hashlib, collections

OUT = sys.argv[1]
LOGS = sys.argv[2:]
os.makedirs(OUT, exist_ok=True)

CATS = {
    "prompt_ref": r"\b(system prompt|the prompt|instructions?|user message|opener|reminder|the harness|harness|docs|documentation|the note)\b.{0,40}\b(says?|said|states?|stated|mentions?|tells?|told|warns?|indicates?|claims?|reports?|explains?)\b",
    "history_sem": r"history\[-1\]|history\[-2\]|history\[-3\]|previous_frame|last_transition|before_frame",
    "history_conf": r"previous_frame (is|was) (None|the same|identical|equal)|(same|identical) (as|to) (the )?current_frame|history\[-1\]\.frame (is|was|=) ?(the )?(previous|before|old)|compar\w+ (current_frame|it) (to|with) history\[-1\]",
    "flags": r"game_over|GAME OVER|[Gg]ame over|level_completed|run_complete",
    "flag_conf": r"(game.?over).{0,60}\b(won|win|solved|complete[ds]?|finish(ed)?)\b|\b(won|win|solved|finished)\b.{0,40}game.?over",
    "hud": r"\b(HUD|timer|budget|countdown|remaining.steps|step.?bar|energy bar|life bar|lives|moves left|steps left)\b",
    "gameplay_changed": r"gameplay_changed|board_changed",
    "coords": r"\b(x, ?y\)|\(x ?, ?y|row/col|col/row|transpos\w*|swapp?ed (the )?(row|col|x|y)\w*|(rows?|cols?|coordinates) (were |are )?(swapped|reversed|mixed up|flipped)|mixed up (the )?(rows?|cols?|coordinates)|off by one|off-by-one)",
    "retained": r"retained (function|helper)s?|function_retention|was not retained|not retained|stale (function|helper|definition)s?|(old|previous|retained) (function|helper)s? (is|are|was|were) (wrong|stale|outdated|buggy|incorrect)",
    "pinned": r"Rule for level|General lesson|LESSONS FROM OTHER GAMES|lessons? from other games|solved.level|(my|the) (earlier|previous|pinned|recorded|stored) rule|rule (for|from) level \d|from the lessons|lesson (says|suggests)",
    "diff_img": r"diff image|dimmed|navy|difference image|diff picture",
    "guards": r"StaleState\w*|TerminalState\w*|no-op guard|stale.state guard|batch (was )?(stopped|halted)|guard",
    "animation": r"last_animation|animation|transient",
    "error_ack": r"\b(confus\w*|contradict\w*|inconsisten\w*|misread\w*|I was wrong|that was wrong|was wrong|misunderst\w*|my mistake|I misinterpret\w*|wrong assumption|bug in my)\b",
    "undo": r"\bUNDO\b",
    "indexing": r"current_frame\.(step|level)|0-indexed|1-indexed|zero-based|one-based|off by one level",
    "reset": r"\bRESET\b|auto(matic)?[- ]?reset",
    "win_word": r"\bWIN\b",
    "for_reference": r"[Ff]or reference|earlier this turn|reminder",
    "image_vs_text": r"image (shows|suggests|looks).{0,80}\b(but|however|whereas)\b|\b(image|picture)\b.{0,40}\b(misleading|wrong|inaccurate|differs?|disagree\w*|mismatch\w*)\b|\b(ascii|segmentation)\b.{0,60}\b(image|picture)\b.{0,30}\b(differ\w*|disagree\w*|mismatch\w*)",
    "timer_identify": r"(is|be|looks like|probably|likely) (a|the) (timer|budget|step counter|countdown|move counter)",
    "level_numbering": r"level (\d) \(0-indexed\)|current_frame\.level (is|=|==) ?\d|level index",
}
CRX = {k: re.compile(v, re.I if k not in ("undo", "win_word") else 0) for k, v in CATS.items()}
EXCERPT_CATS = ["prompt_ref", "history_conf", "flag_conf", "coords", "retained", "pinned", "diff_img", "error_ack",
                "image_vs_text", "for_reference", "indexing", "win_word", "guards", "gameplay_changed", "level_numbering"]
MAX_EX = 40

STATE = re.compile(r"Current state: step (\d+), level (\d+)")
ERR = re.compile(r"\b(\w+(?:Error|Exception))\b: ?(.{0,160})")


def h(s):
    return hashlib.md5(s.encode("utf-8", "replace")).hexdigest()


def norm_line(s):
    s = re.sub(r"\d+", "#", s)
    s = re.sub(r"(MOUSE\(row=#, col=#\)|UP|DOWN|LEFT|RIGHT|SPACE|UNDO|RESET)(, (MOUSE\(row=#, col=#\)|UP|DOWN|LEFT|RIGHT|SPACE|UNDO|RESET))+", "<ACTS>", s)
    return s.strip()[:400]


def text_of(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(x.get("text") or "" for x in c if isinstance(x, dict) and x.get("type") == "text")
    return ""


summary = {}
for path in LOGS:
    tag = os.path.basename(os.path.dirname(path)).replace("franzen_", "")[:24] + "/" + os.path.basename(path).split("_requests")[0]
    seen = set()
    sysvars = collections.OrderedDict()
    user_lines = collections.Counter()
    user_line_example = {}
    n_req = 0
    asst = []  # (level, step, reasoning, content)
    tool_stats = collections.Counter()
    err_kinds = collections.Counter()
    name_missing = collections.Counter()
    tool_msgs_examples = collections.defaultdict(list)
    cur_level = cur_step = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            n_req += 1
            try:
                d = json.loads(line)
            except Exception:
                tool_stats["bad_json"] += 1
                continue
            for m in d.get("messages") or []:
                role = m.get("role")
                if role == "system":
                    t = text_of(m.get("content"))
                    k = h(t)
                    if k not in sysvars:
                        sysvars[k] = (n_req, len(t), t)
                    continue
                if role == "assistant":
                    body = (m.get("reasoning_content") or "") + "␞" + text_of(m.get("content")) + "␞" + json.dumps(m.get("tool_calls") or [], sort_keys=True)
                elif role == "tool":
                    body = text_of(m.get("content")) + (m.get("tool_call_id") or "")
                else:
                    body = text_of(m.get("content")) + str(m.get("_arc3_control") or "")
                k = h(role + body)
                if k in seen:
                    continue
                seen.add(k)
                if role == "user":
                    t = text_of(m.get("content"))
                    s = STATE.search(t)
                    if s:
                        cur_step, cur_level = int(s.group(1)), int(s.group(2))
                    for ln in t.split("\n"):
                        if not ln.strip():
                            continue
                        nl = norm_line(ln)
                        user_lines[nl] += 1
                        user_line_example.setdefault(nl, ln[:600])
                elif role == "assistant":
                    code = ""
                    for tc in m.get("tool_calls") or []:
                        try:
                            code += json.loads(tc["function"]["arguments"]).get("code", "")
                        except Exception:
                            pass
                    asst.append((cur_level, cur_step, m.get("reasoning_content") or "", text_of(m.get("content")), code))
                elif role == "tool":
                    t = text_of(m.get("content"))
                    tool_stats["tool_results"] += 1
                    try:
                        tj = json.loads(t)
                    except Exception:
                        tj = {}
                    rc = tj.get("returncode") if isinstance(tj, dict) else None
                    if rc not in (0, None):
                        tool_stats["nonzero_rc"] += 1
                    blob = t
                    for em in ERR.finditer(blob):
                        err_kinds[em.group(1)] += 1
                        if em.group(1) == "NameError":
                            nm = re.search(r"name '(\w+)'", em.group(2))
                            if nm:
                                name_missing[nm.group(1)] += 1
                        if len(tool_msgs_examples[em.group(1)]) < 4:
                            tool_msgs_examples[em.group(1)].append(em.group(0)[:300])
                    if isinstance(tj, dict):
                        for kk in tj:
                            tool_stats["key:" + kk] += 1
                        fr = tj.get("function_retention")
                        if fr:
                            tool_stats["retention_msgs"] += 1
                            if "not retained" in fr:
                                tool_stats["retention_rejections"] += 1
                                if len(tool_msgs_examples["retention_reject"]) < 6:
                                    tool_msgs_examples["retention_reject"].append(fr[:300])
                        for kk in tj:
                            if kk not in ("tool", "returncode", "stdout", "stderr", "function_retention"):
                                if len(tool_msgs_examples["key:" + kk]) < 3:
                                    tool_msgs_examples["key:" + kk].append(repr(tj[kk])[:400])
    # census
    counts = collections.Counter()
    by_level_timer = collections.Counter()
    excerpts = collections.defaultdict(list)
    for i, (lvl, step, rz, ct, code) in enumerate(asst):
        txt = rz + "\n" + ct
        for cat, rx in CRX.items():
            mt = rx.search(txt)
            if mt:
                counts[cat] += 1
                if cat == "timer_identify":
                    by_level_timer[lvl] += 1
                if cat in EXCERPT_CATS and len(excerpts[cat]) < MAX_EX:
                    a, b = max(0, mt.start() - 350), min(len(txt), mt.end() + 350)
                    excerpts[cat].append(f"[#{i} L{lvl} s{step}] ...{txt[a:b]}...")
        # code-level checks
        if re.search(r"history\[-1\]\.frame", code) and re.search(r"current_frame", code) and re.search(r"frame_diff\(\s*history\[-1\]\.frame\s*,\s*current_frame|frame_diff\(\s*current_frame\s*,\s*history\[-1\]", code):
            counts["code_diff_hist-1_vs_current"] += 1
        if re.search(r"\bboard_changed\b|\bgameplay_changed\b", code):
            counts["code_uses_changed_flags"] += 1
        if re.search(r"last_animation_(frames|timeline)", code):
            counts["code_uses_animation"] += 1
        if re.search(r"frame_diff\(", code):
            counts["code_uses_frame_diff"] += 1
        if re.search(r"\.ascii\b", code) and re.search(r"print\(\s*current_frame\.ascii\s*\)", code):
            counts["code_prints_full_ascii"] += 1
    nreason = sum(len(a[2]) for a in asst)
    summary[tag] = dict(requests=n_req, unique_assistant=len(asst), reasoning_chars=nreason, sys_variants=len(sysvars),
                        counts=dict(counts), tool=dict(tool_stats), errors=dict(err_kinds.most_common(15)),
                        name_missing=dict(name_missing.most_common(15)), timer_identify_by_level=dict(by_level_timer))
    safe = tag.replace("/", "__")
    with open(os.path.join(OUT, safe + "_excerpts.txt"), "w", encoding="utf-8") as fo:
        for cat in EXCERPT_CATS:
            fo.write(f"\n\n######## {cat} ({counts.get(cat,0)} of {len(asst)} unique assistant msgs) ########\n")
            for e in excerpts[cat]:
                fo.write(e.replace("\n", " ") + "\n---\n")
    with open(os.path.join(OUT, safe + "_userlines.txt"), "w", encoding="utf-8") as fo:
        for nl, c in user_lines.most_common():
            fo.write(f"{c:5d} | {user_line_example[nl]}\n")
    with open(os.path.join(OUT, safe + "_system_last.txt"), "w", encoding="utf-8") as fo:
        last = list(sysvars.values())
        fo.write(f"variants={len(last)} lens={[x[1] for x in last][:50]} first_req={[x[0] for x in last][:50]}\n")
        if last:
            longest = max(last, key=lambda x: x[1])
            fo.write(longest[2])
    with open(os.path.join(OUT, safe + "_toolmsgs.txt"), "w", encoding="utf-8") as fo:
        for k, v in tool_msgs_examples.items():
            fo.write(f"== {k}\n" + "\n".join(v) + "\n")
    print(tag, json.dumps(summary[tag]))
    sys.stdout.flush()

json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
