"""Second pass: opener co-occurrences + the model's next reaction; tool errors parsed properly; carry-over refs.
Usage: python -I audit2.py OUTFILE log1 [log2 ...]"""
import json, re, sys, os, hashlib, collections
sys.stdout.reconfigure(encoding="utf-8")
OUT = sys.argv[1]; LOGS = sys.argv[2:]
fo = open(OUT, "w", encoding="utf-8")

def text_of(c):
    if isinstance(c, str): return c
    if isinstance(c, list): return "\n".join(x.get("text") or "" for x in c if isinstance(x, dict) and x.get("type") == "text")
    return ""
def nimg(c):
    return sum(1 for x in c if isinstance(x, dict) and x.get("type") == "image_url") if isinstance(c, list) else 0

OPENER_TYPES = {
    "noaction": re.compile(r"executed NO actions"),
    "noaction+diff": None,
    "guard_noop": re.compile(r"stopped by the no-op guard|the sequence was stopped before"),
    "guard+notnoop": None,
    "not_a_noop": re.compile(r"it was not a no-op"),
    "levelup": re.compile(r"You have completed the previous level"),
    "reminder_levelup": re.compile(r"Reminder: the earlier sequence this turn completed the level"),
    "gameover": re.compile(r"GAME OVER|game over", re.I),
    "noexchange": re.compile(r"produced no tool call"),
    "anim_any": re.compile(r"animated over \d+ frames"),
    "levelup+anim": None,
}
CARRY = re.compile(r"(Rule for level \d|as (in|on) level \d|like (in |on )?level \d|same (as|mechanics?|rule|goal) (as |in |on )?(the )?(previous|last|earlier|level \d)|(previous|last|earlier) level'?s? (rule|mechanic|goal|plan)|lessons? from other games|General lesson|from the lessons|the lesson)", re.I)
WINRX = re.compile(r"\bWIN\b")
GUARD_DISPUTE = re.compile(r"(guard|no-op|NO-OP|stopped).{0,200}\b(but|however|actually|yet)\b.{0,120}\b(moved|changed|did (move|change|something)|was not|wasn't|false|wrong|edge|border)\b", re.I | re.S)
DIFF_RX = re.compile(r"diff image|navy|dimmed", re.I)
STALE_RX = re.compile(r"(\b(old|stale|earlier|previous) (diff|image|outcome|result|message|feedback)\b|already (considered|seen|handled|executed)|not (a )?new|nothing new)", re.I)

grand = collections.Counter()
for path in LOGS:
    tag = os.path.basename(os.path.dirname(path))[:30] + "/" + os.path.basename(path).split("_requests")[0]
    seen = set(); seq = []  # ordered unique messages: (role, text, extra)
    defined_vars = set(); defined_funcs = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try: d = json.loads(line)
            except Exception: continue
            for m in d.get("messages") or []:
                role = m.get("role")
                if role == "system": continue
                if role == "assistant":
                    code = ""
                    for tc in m.get("tool_calls") or []:
                        try: code += json.loads(tc["function"]["arguments"]).get("code", "")
                        except Exception: pass
                    body = (m.get("reasoning_content") or "") + "\x1e" + text_of(m.get("content")) + "\x1e" + code
                    item = ("assistant", (m.get("reasoning_content") or "") + "\n" + text_of(m.get("content")), code)
                else:
                    body = text_of(m.get("content")) + (m.get("tool_call_id") or "") + str(nimg(m.get("content")))
                    item = (role, text_of(m.get("content")), nimg(m.get("content")))
                k = hashlib.md5((role + body).encode("utf-8", "replace")).hexdigest()
                if k in seen: continue
                seen.add(k); seq.append(item)
    c = collections.Counter(); ex = collections.defaultdict(list)
    errs = collections.Counter(); nm_kind = collections.Counter(); nm_names = collections.Counter(); keyerr = collections.Counter()
    level = None
    def nxt(i):
        for j in range(i + 1, min(i + 4, len(seq))):
            if seq[j][0] == "assistant": return seq[j]
        return None
    for i, (role, t, extra) in enumerate(seq):
        if role == "user":
            s = re.search(r"Current state: step (\d+), level (\d+)", t)
            if s: level = int(s.group(2))
            c["openers"] += 1
            types = [k for k, rx in OPENER_TYPES.items() if rx is not None and rx.search(t)]
            has_diff = "Diff image" in t
            if "noaction" in types and has_diff: types.append("noaction+diff")
            if "guard_noop" in types and "not_a_noop" in types: types.append("guard+notnoop")
            if "levelup" in types and "anim_any" in types: types.append("levelup+anim")
            if has_diff: c["opener_with_diff"] += 1
            c["images_in_openers"] += extra if isinstance(extra, int) else 0
            for ty in types:
                c["op:" + ty] += 1
                a = nxt(i)
                if a and len(ex[ty]) < 5:
                    ex[ty].append((t[:900], a[1][:900]))
                if a and ty in ("noaction+diff", "noaction") and STALE_RX.search(a[1]):
                    c["react_stale_after_" + ty] += 1
        elif role == "assistant":
            c["asst"] += 1
            if CARRY.search(t):
                c["carry_ref"] += 1
                if level and level >= 2 and len(ex["carry"]) < 12:
                    mm = CARRY.search(t); ex["carry"].append((f"L{level}", t[max(0, mm.start() - 400): mm.end() + 400]))
            if WINRX.search(t):
                c["WIN_word"] += 1
                if len(ex["WIN"]) < 4:
                    mm = WINRX.search(t); ex["WIN"].append(("", t[max(0, mm.start() - 250): mm.end() + 250]))
            if GUARD_DISPUTE.search(t):
                c["guard_dispute"] += 1
                if len(ex["guard_dispute"]) < 6:
                    mm = GUARD_DISPUTE.search(t); ex["guard_dispute"].append((f"L{level}", t[max(0, mm.start() - 200): mm.end() + 300]))
            if DIFF_RX.search(t):
                c["diff_ref"] += 1
                if len(ex["diff_ref"]) < 8:
                    mm = DIFF_RX.search(t); ex["diff_ref"].append((f"L{level}", t[max(0, mm.start() - 300): mm.end() + 300]))
            code = extra or ""
            for mm in re.finditer(r"(?m)^(\w+)\s*=", code): defined_vars.add(mm.group(1))
            for mm in re.finditer(r"(?m)^def (\w+)", code): defined_funcs.add(mm.group(1))
            for pat, lab in [(r"last_action_call_result\[['\"](board_changed|gameplay_changed)", "lacr_idx"),
                             (r"\.get\(['\"](board_changed|gameplay_changed)", "get"),
                             (r"(?<![\w'\".\[])(board_changed|gameplay_changed)(?![\w'\"])", "bare_name")]:
                if re.search(pat, code): c["changed_flag_access:" + lab] += 1
        elif role == "tool":
            try: tj = json.loads(t)
            except Exception: tj = {}
            blob = ""
            if isinstance(tj, dict):
                blob = str(tj.get("stdout") or "") + "\n" + str(tj.get("stderr") or "") + "\n" + str(tj.get("error") or "")
            for mm in re.finditer(r"\b(\w+(?:Error|Exception))\b: ?(.{0,200})", blob):
                errs[mm.group(1)] += 1
                if mm.group(1) == "NameError":
                    n = re.search(r"name '(\w+)'", mm.group(2))
                    if n:
                        nm_names[n.group(1)] += 1
                        nm_kind["func_defined_earlier" if n.group(1) in defined_funcs else ("var_defined_earlier" if n.group(1) in defined_vars else "never_defined")] += 1
                if mm.group(1) == "KeyError":
                    keyerr[mm.group(2)[:40]] += 1
                if len(ex["err:" + mm.group(1)]) < 3:
                    ex["err:" + mm.group(1)].append(("", mm.group(0)[:400]))
    for k, v in c.items(): grand[k] += v
    fo.write(f"\n\n################ {tag}\n{dict(c)}\nerrors={dict(errs)}\nNameError kinds={dict(nm_kind)} names={dict(nm_names.most_common(12))}\nKeyErrors={dict(keyerr.most_common(8))}\n")
    for ty, lst in ex.items():
        fo.write(f"\n--- {ty}\n")
        for a, b in lst:
            fo.write("  >> " + a.replace("\n", " | ")[:900] + "\n  << " + b.replace("\n", " ")[:900] + "\n")
    print(tag, dict(c), "errors", dict(errs), "NameErr", dict(nm_kind), dict(nm_names.most_common(6)), "KeyErr", dict(keyerr.most_common(4)))
    sys.stdout.flush()
print("GRAND", dict(grand))
fo.write("\nGRAND " + json.dumps(dict(grand)))
