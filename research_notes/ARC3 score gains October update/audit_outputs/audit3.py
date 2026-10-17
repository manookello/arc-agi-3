"""Third pass: targeted hypotheses. Usage: python -I audit3.py OUTFILE log1 [...]"""
import json, re, sys, os, hashlib, collections
sys.stdout.reconfigure(encoding="utf-8")
OUT = sys.argv[1]; LOGS = sys.argv[2:]
fo = open(OUT, "w", encoding="utf-8")
def text_of(c):
    if isinstance(c, str): return c
    if isinstance(c, list): return "\n".join(x.get("text") or "" for x in c if isinstance(x, dict) and x.get("type") == "text")
    return ""
R = {
 "noop_boardchanged_conflate": (re.compile(r"no-?op|NO-OP", re.I), re.compile(r"board_changed")),
 "step_index": (re.compile(r"(0-indexed|zero-indexed|off.by.one|1-indexed|one-indexed|\.step\b).{0,100}\bstep|\bstep\b.{0,100}(0-indexed|zero-indexed|off.by.one|1-indexed|one-indexed)", re.I | re.S), None),
 "death_without_flag": (re.compile(r"without (a |any )?(game_over|GAME_OVER|game over)|game_over\W{0,3}(was |is |=|==)\s*False|no game_over|game_over flag (was|is) (not|never)|(died|death|dies|killed|respawn\w*|reset).{0,80}(but|yet|though).{0,40}(game_over|GAME_OVER|NOT_FINISHED)", re.I | re.S), None),
 "ascii_rule_conflict": (re.compile(r"(instruction|prompt|rule|told|guidance)s? (says|said|say|tells?|is|was)?.{0,30}(not|n't|never) (to )?(scan|print|use)\b.{0,60}(ascii|whole board|full board)|don't scan the whole board|never print full board", re.I | re.S), None),
 "boundary_struggle": (re.compile(r"boundary (is|gives|only|list|corner|polygon|has only)|from the boundary|boundary\[\d\]|corner points", re.I), None),
 "overlap_rule": (re.compile(r"overlap", re.I), None),
 "retained_stale": (re.compile(r"(retained|helper|my) (function|helper)s?.{0,60}(wrong|stale|buggy|bug|outdated|incorrect|assum)", re.I | re.S), None),
 "diff_image_misread": (re.compile(r"diff image.{0,200}(but|however|wait|hmm|actually|not)", re.I | re.S), None),
}
grand = collections.Counter()
for path in LOGS:
    tag = os.path.basename(os.path.dirname(path))[:30] + "/" + os.path.basename(path).split("_requests")[0]
    seen = set(); level = None
    c = collections.Counter(); ex = collections.defaultdict(list)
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
                    t = (m.get("reasoning_content") or "") + "\n" + text_of(m.get("content"))
                    body = t + "\x1e" + code
                else:
                    t = text_of(m.get("content")); code = ""; body = t + (m.get("tool_call_id") or "")
                k = hashlib.md5((role + body).encode("utf-8", "replace")).hexdigest()
                if k in seen: continue
                seen.add(k)
                if role == "user":
                    s = re.search(r"Current state: step (\d+), level (\d+)", t)
                    if s: level = int(s.group(2))
                elif role == "tool":
                    c["tool"] += 1
                    for key in ("gameplay_changed", "board_changed", "no_op"):
                        if key in t: c["toolres_has:" + key] += 1
                    if "IndexError" in t and "boundary" in t: c["IndexError_boundary"] += 1
                elif role == "assistant":
                    c["asst"] += 1
                    if re.search(r"\[\s*['\"]boundary['\"]\s*\]", code): c["code_reads_boundary"] += 1
                    if re.search(r"(min|max)\([^)]*boundary", code) or re.search(r"for \w+(, ?\w+)? in [^\n]*\[['\"]boundary['\"]\][^\n]*\n[^\n]*(min|max)", code): c["code_bbox_from_boundary"] += 1
                    if re.search(r"\.ascii\.split\(", code) and re.search(r"range\(\s*(64|len\(\w+\))\s*\)", code): c["code_full_ascii_scan"] += 1
                    for name, (rx1, rx2) in R.items():
                        mt = rx1.search(t)
                        if mt and (rx2 is None or rx2.search(t)):
                            if name == "overlap_rule" and not ("cn04" in tag): continue
                            c[name] += 1
                            if len(ex[name]) < 5:
                                ex[name].append(f"L{level}: ..." + t[max(0, mt.start() - 300): mt.end() + 400].replace("\n", " ") + "...")
    for k2, v in c.items(): grand[k2] += v
    print(tag, dict(c)); sys.stdout.flush()
    fo.write(f"\n\n######## {tag}\n{dict(c)}\n")
    for name, lst in ex.items():
        fo.write(f"\n--- {name}\n" + "\n".join("  * " + x for x in lst) + "\n")
print("GRAND", dict(grand))
