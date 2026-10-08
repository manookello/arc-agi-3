"""agentfix_tools: F28, board helpers preloaded into every `python` tool call, for the SHIPPED Duck agent.

Applied from the kernel cell after the other installs (build_notebook.py inlines this file verbatim):

    _rep.update(install_tools(_ta, _an, _solv, _rep) or {})

WHY (run archive README, "Phase 4 -- sandbox helpers")
  Every tool call is a fresh sandbox process, so anything the model computed last turn is gone and gets
  rewritten. In `sheet_memory_v1` tool code is 15.2% of everything the model writes (856k of 5.65M chars):
  65% of calls re-parse `.ascii`, 34% diff two frames, 13% derive a tile lattice (wa30 28 calls, lp85 17,
  ft09 15), and the searches it writes are state-space BFS with hand-rolled path reconstruction (wa30's
  push/carry search, m0r0's two-body search) -- wa30's reconstruction was wrong. Deep levels are lost to
  the clock (CLOCK, 10.96 public points in the target list), so every rewritten helper is tokens not spent
  on the game. These helpers are the four things the model writes most, done once and correctly.

WHAT
  The sandbox bootstrap gains four functions, registered in the tool's globals next to `action`:
    changes(before=previous_frame, after=current_frame, border=2)
        what changed: cell count, bounding box, 8-connected regions with colour transitions (`B>R 12`).
    tiles(frame=current_frame, pitch=None, origin=None, at=None)
        a repeating tile lattice (colour edges that recur every p pixels), shown as one character per tile
        read at one pixel per tile; `.rows` is the table, `.pixel(i, j)` / `.tile(r, c)` map both ways.
    search(start, step, goal, limit=200000)
        breadth-first search over any hashable states: `step(state)` yields `(action, next_state)`.
    path(grid, start, goal, passable)
        `search` on a grid of strings with U/D/L/R moves through cells whose character is in `passable`.
  One line is appended to the system addendum naming them. Nothing about any game is described: the
  helpers compute from the board the model already has.

Env switches
  AGENTFIX_TOOLS=0   master switch, OFF unless set; 0 -> nothing here is patched.

Fail-safe: any anchor miss, compile error or failed self-test leaves the stock sandbox and prompt in place
(and F28 reports False, which the kernel cell asserts). Idempotent.
"""
import os as _tl_os

_tl_on = lambda k, d="0": _tl_os.environ.get(k, d).strip() not in ("0", "", "false", "False")

# The helper source, pasted into the sandbox bootstrap (column 0, before `def main():`). It runs in the
# child with normal builtins; only the model's code runs under the restricted ones.
TOOLS_SANDBOX_SOURCE = r'''
# ---- agentfix_tools (F28): board helpers preloaded into every python tool call ----
import math as _tl_math
from collections import Counter as _tl_Counter, deque as _tl_deque


class _TlView:
    """A helper's answer: print() it for a compact summary; its fields are attributes and keys."""

    def __init__(self, text, **fields):
        self._text = text
        self._fields = fields
        for key, value in fields.items():
            setattr(self, key, value)

    def __getitem__(self, key):
        return self._fields[key]

    def get(self, key, default=None):
        return self._fields.get(key, default)

    def keys(self):
        return list(self._fields)

    def __str__(self):
        return self._text

    __repr__ = __str__


class _TlTiles(_TlView):
    def pixel(self, i, j):
        """The board pixel (row, col) whose character stands for tile (i, j)."""
        r0, c0 = self._fields["origin"]
        ph, pw = self._fields["pitch"]
        dr, dc = self._fields["at"]
        return (r0 + int(i) * ph + dr, c0 + int(j) * pw + dc)

    def tile(self, row, col):
        """The tile (i, j) that contains board pixel (row, col)."""
        r0, c0 = self._fields["origin"]
        ph, pw = self._fields["pitch"]
        return ((int(row) - r0) // ph, (int(col) - c0) // pw)


def _tl_lines(board):
    """A frame, history entry, transition, ascii string, tiles() answer or list of rows -> list of row strings."""
    if board is None:
        return []
    if isinstance(board, _TlView):
        return [str(row) for row in (board.get("rows") or [])]
    if isinstance(board, str):
        return [line for line in board.split("\n") if line]
    if isinstance(board, (list, tuple)):
        return [row if isinstance(row, str) else "".join(str(v) for v in row) for row in board]
    if not hasattr(board, "ascii") and hasattr(board, "frame"):
        board = board.frame
    return [line for line in str(getattr(board, "ascii", "") or "").split("\n") if line]


def _tl_changes(before, after, border=2, top=8):
    a, b = _tl_lines(before), _tl_lines(after)
    if not a or not b:
        what = "no previous frame yet" if not a else "no current frame"
        return _TlView("changes: " + what, count=None, bbox=None, regions=[], cells=[])
    border = max(0, int(border))
    h = min(len(a), len(b))
    w = min(min(len(x) for x in a), min(len(x) for x in b))
    cells = [(r, c, a[r][c], b[r][c]) for r in range(border, h - border) for c in range(border, w - border)
             if a[r][c] != b[r][c]]
    note = f"outer {border} rows/cols ignored" if border else "whole board"
    if (len(a), len(a[0])) != (len(b), len(b[0])):
        note += f"; shapes differ {len(a)}x{len(a[0])} vs {len(b)}x{len(b[0])}"
    if not cells:
        return _TlView(f"changes: none ({note})", count=0, bbox=None, regions=[], cells=[])
    where = {(r, c): (x, y) for r, c, x, y in cells}
    seen, regions = set(), []
    for start in where:
        if start in seen:
            continue
        seen.add(start)
        todo, members = [start], []
        while todo:
            r, c = todo.pop()
            members.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    n = (r + dr, c + dc)
                    if n in where and n not in seen:
                        seen.add(n)
                        todo.append(n)
        rs = [r for r, _ in members]
        cs = [c for _, c in members]
        colors = _tl_Counter(where[m][0] + ">" + where[m][1] for m in members).most_common()
        regions.append({"bbox": (min(rs), min(cs), max(rs), max(cs)), "count": len(members), "colors": colors})
    regions.sort(key=lambda g: (-g["count"], g["bbox"]))
    rs = [cell[0] for cell in cells]
    cs = [cell[1] for cell in cells]
    bbox = (min(rs), min(cs), max(rs), max(cs))
    top = max(1, int(top))
    out = [f"changes: {len(cells)} cells in {len(regions)} region(s), rows {bbox[0]}-{bbox[2]} "
           f"cols {bbox[1]}-{bbox[3]} ({note})"]
    for g in regions[:top]:
        r0, c0, r1, c1 = g["bbox"]
        shown = ", ".join(f"{k} {v}" for k, v in g["colors"][:4]) + (" ..." if len(g["colors"]) > 4 else "")
        out.append(f"  rows {r0}-{r1} cols {c0}-{c1}: {g['count']} cells, {shown}")
    if len(regions) > top:
        out.append(f"  +{len(regions) - top} smaller region(s)")
    return _TlView("\n".join(out), count=len(cells), bbox=bbox, regions=regions, cells=cells)


def _tl_edges(lines):
    """Per row of `lines`, the set of columns c where the colour changes between c-1 and c."""
    width = min((len(x) for x in lines), default=0)
    return [set(c for c in range(1, width) if row[c] != row[c - 1]) for row in lines], width


def _tl_scores(edges, width, pmin=3, pmax=16):
    """For each pitch p, the share of colour edges that recur exactly p pixels later; and the edge count."""
    scores, total = {}, 0
    for p in range(pmin, min(pmax, width // 2) + 1):
        hit = tot = 0
        for es in edges:
            for c in es:
                if c + p < width:
                    tot += 1
                    hit += (c + p) in es
        scores[p] = hit / tot if tot else 0.0
        total = max(total, tot)
    return scores, total


def _tl_pick(scores):
    """The best-recurring pitch, reduced to its smallest divisor that recurs nearly as well (12 -> 6)."""
    best_p = max(scores, key=lambda q: (scores[q], -q))
    best = scores[best_p]
    return min(d for d in scores if best_p % d == 0 and scores[d] >= 0.8 * best), best


def _tl_phase(edges, p, recurring):
    """Most common edge position mod p (the lattice phase) and the span of the edges counted."""
    counts, lo, hi = [0] * p, 10 ** 9, -1
    for es in edges:
        for c in es:
            if not recurring or (c + p) in es or (c - p) in es:
                counts[c % p] += 1
                lo, hi = min(lo, c), max(hi, c)
    return max(range(p), key=lambda k: (counts[k], -k)), lo, hi


def _tl_corners(lines):
    """Top-left corners of the 4-connected same-colour objects of >= 2 pixels that do not touch the frame
    edge (backgrounds and HUD bars do). One vote per object, not per pixel."""
    height, width = len(lines), min(len(x) for x in lines)
    seen = [[False] * width for _ in range(height)]
    found = []
    for r in range(height):
        for c in range(width):
            if seen[r][c]:
                continue
            ch, seen[r][c] = lines[r][c], True
            todo, size, left, edge = [(r, c)], 0, c, False
            while todo:
                y, x = todo.pop()
                size, left = size + 1, min(left, x)
                edge = edge or y in (0, height - 1) or x in (0, width - 1)
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < height and 0 <= nx < width and not seen[ny][nx] and lines[ny][nx] == ch:
                        seen[ny][nx] = True
                        todo.append((ny, nx))
            if size >= 2 and not edge:
                found.append((r, left))
    return found


def _tl_tiles(frame, pitch=None, origin=None, at=None):
    lines = _tl_lines(frame)
    none = lambda why: _TlTiles("tiles: " + why, rows=[], pitch=None, origin=None, at=None, shape=(0, 0))
    if not lines:
        return none("no frame")
    height, width = len(lines), min(len(x) for x in lines)
    lines = [x[:width] for x in lines]
    columns = ["".join(x[c] for x in lines) for c in range(width)]
    edges_r, _ = _tl_edges(columns)                    # row positions, one set per column
    edges_c, _ = _tl_edges(lines)                      # column positions, one set per row
    auto = pitch is None
    if auto:
        if origin is not None:
            return none("origin= needs pitch= as well")
        (s_r, n_r), (s_c, n_c) = _tl_scores(edges_r, height), _tl_scores(edges_c, width)
        if not s_r or not s_c or min(n_r, n_c) < 16:
            return none("too few colour edges to see a lattice; pass pitch=<pixels>")
        (ph, best_r), (pw, best_c) = _tl_pick(s_r), _tl_pick(s_c)
        if min(best_r, best_c) < 0.75:
            cand = lambda s: ", ".join(f"{q} ({v:.2f})" for q, v in sorted(s.items(), key=lambda kv: -kv[1])[:3])
            return none("no clear lattice on this frame (edges recur below 0.75); pass the pitch you have seen "
                        "objects move by or repeat at: tiles(pitch=p). Pitches by edge recurrence: rows "
                        + cand(s_r) + "; cols " + cand(s_c))
        (o_r, lo_r, hi_r), (o_c, lo_c, hi_c) = _tl_phase(edges_r, ph, True), _tl_phase(edges_c, pw, True)
        r0, c0 = lo_r - ((lo_r - o_r) % ph), lo_c - ((lo_c - o_c) % pw)
        r0, c0 = (r0 + ph if r0 < 0 else r0), (c0 + pw if c0 < 0 else c0)
        r_end, c_end = hi_r, hi_c
        how = f"auto: edges recur every {ph} rows ({best_r:.2f}) and {pw} cols ({best_c:.2f})"
    else:
        ph, pw = (int(pitch[0]), int(pitch[1])) if isinstance(pitch, (tuple, list)) else (int(pitch), int(pitch))
        if min(ph, pw) < 1:
            return none("pitch must be >= 1")
        if origin is None:                             # phase: where most objects' top-left corners fall
            corners = _tl_corners(lines)
            vote = lambda values, p: max(range(p), key=lambda k: (sum(1 for v in values if v % p == k), -k))
            r0, c0 = vote([r for r, _ in corners], ph), vote([c for _, c in corners], pw)
        else:
            r0, c0 = int(origin[0]), int(origin[1])
        r_end, c_end = height - 1, width - 1
        how = ("the given pitch and origin" if origin is not None else
               "the given pitch; origin voted by object corners -- pass origin=(row, col) of a tile's top-left pixel if it is off")
    nr = len([k for k in range(height) if r0 + k * ph + ph // 2 <= r_end and r0 + k * ph < height])
    nc = len([k for k in range(width) if c0 + k * pw + pw // 2 <= c_end and c0 + k * pw < width])
    if nr < 1 or nc < 1:
        return none(f"pitch {ph}x{pw} from ({r0},{c0}) leaves no whole tile on the board")
    if at is None:
        # the pixel that tells tiles apart best (highest colour entropy across tiles), nearest the centre
        scored = []
        for dr in range(ph):
            for dc in range(pw):
                cnt = _tl_Counter(lines[r][c] for r in (r0 + i * ph + dr for i in range(nr)) if r < height
                                  for c in (c0 + j * pw + dc for j in range(nc)) if c < width)
                n = sum(cnt.values())
                ent = -sum(v / n * _tl_math.log(v / n) for v in cnt.values()) if n else 0.0
                scored.append((ent, abs(dr - (ph - 1) / 2) + abs(dc - (pw - 1) / 2), dr, dc))
        top = max(s[0] for s in scored)
        dr, dc = min((s[1], s[2], s[3]) for s in scored if s[0] >= 0.9 * top - 1e-9)[1:]
    else:
        dr, dc = int(at[0]), int(at[1])
    rows = []
    for i in range(nr):
        r = r0 + i * ph + dr
        rows.append("".join(lines[r][c0 + j * pw + dc] if 0 <= r < height and 0 <= c0 + j * pw + dc < width else "?"
                            for j in range(nc)))
    head = (f"tiles: {nr} rows x {nc} cols of {ph}x{pw}-pixel tiles from ({r0},{c0}); tile (i,j) covers rows "
            f"{r0}+{ph}i..{r0 + ph - 1}+{ph}i, cols {c0}+{pw}j..{c0 + pw - 1}+{pw}j and is shown by "
            f"pixel(i,j) = ({r0 + dr}+{ph}i, {c0 + dc}+{pw}j)")
    body = ["     " + "".join(str(j % 10) for j in range(nc))] + [f"{i:>4} {row}" for i, row in enumerate(rows)]
    return _TlTiles("\n".join([head, *body, f"({how})"]), rows=rows, pitch=(ph, pw), origin=(r0, c0), at=(dr, dc),
                    shape=(nr, nc))


def _tl_search(start, step, goal, limit=200000):
    """Shortest list of actions from `start` to a state where goal(state) is true (or state == goal)."""
    is_goal = goal if callable(goal) else (lambda state: state == goal)
    if is_goal(start):
        return []
    parent = {start: None}
    queue = _tl_deque([start])
    while queue:
        state = queue.popleft()
        for act, nxt in step(state):
            if nxt in parent:
                continue
            parent[nxt] = (state, act)
            if is_goal(nxt):
                moves = []
                while parent[nxt] is not None:
                    nxt, act = parent[nxt]
                    moves.append(act)
                return moves[::-1]
            if len(parent) >= int(limit):
                raise RuntimeError(f"search stopped after {len(parent)} states without reaching the goal "
                                   f"(raise limit= or shrink the state)")
            queue.append(nxt)
    return None


def _tl_path(grid, start, goal, passable=None, limit=200000):
    """Shortest U/D/L/R moves on a grid of strings through cells whose character is in `passable`."""
    rows = _tl_lines(grid)
    if passable is None:
        raise ValueError("path(grid, start, goal, passable): passable is the string of characters that can be "
                         "walked on, or a function(row, col, ch) -> bool")
    ok = passable if callable(passable) else (lambda r, c, ch: ch in str(passable))
    if isinstance(goal, str):
        is_goal = lambda s: rows[s[0]][s[1]] == goal
    elif isinstance(goal, (set, frozenset, list)):
        targets = {tuple(g) for g in goal}
        is_goal = lambda s: s in targets
    else:
        target = tuple(goal)
        is_goal = lambda s: s == target

    def step(s):
        r, c = s
        for name, dr, dc in (("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < len(rows) and 0 <= nc < len(rows[nr]) and (is_goal((nr, nc)) or ok(nr, nc, rows[nr][nc])):
                yield name, (nr, nc)

    return _tl_search(tuple(start), step, is_goal, limit)


def _tools_install(g):
    def changes(before=None, after=None, border=2, top=8):
        return _tl_changes(g.get("previous_frame") if before is None else before,
                           g.get("current_frame") if after is None else after, border, top)

    def tiles(frame=None, pitch=None, origin=None, at=None):
        return _tl_tiles(g.get("current_frame") if frame is None else frame, pitch, origin, at)

    g["changes"], g["tiles"], g["search"], g["path"] = changes, tiles, _tl_search, _tl_path
# ---- end agentfix_tools ----
'''

TOOLS_NOTE = (
    "- Preloaded helpers (no import needed): `print(changes())` summarises what the last action changed (cell "
    "count, bounding box, changed regions with colour transitions like `B>R 12`); `changes(a, b)` compares any two "
    "frames; the outer 2 rows/cols are ignored unless `border=0`. `t = tiles(pitch=p)` reads `current_frame` as a "
    "table of p x p-pixel tiles, p being the distance objects move per step or repeat at (`tiles()` alone guesses p "
    "only when the lattice is obvious and otherwise lists candidates; the origin is guessed unless you pass "
    "`origin=(row, col)`): `print(t)` shows one character per tile, `t.rows` is that table as strings, `t.pixel(i, j)` "
    "is the board (row, col) each character was read from and `t.tile(row, col)` the reverse. "
    "`search(start, step, goal)` is a breadth-first search over hashable states: `step(state)` yields "
    "`(action, next_state)` pairs, `goal` is a state or a function, and it returns the shortest action list or None. "
    "`path(grid, start, goal, passable)` is the same on a grid of strings (e.g. `t.rows`) with 'U'/'D'/'L'/'R' moves "
    "through cells whose character is in `passable`.\n"
)

_TOOLS_SB_EDITS = (
    ("\ndef main():\n", "\n" + TOOLS_SANDBOX_SOURCE + "\n\ndef main():\n"),
    ('    runtime_globals["action"] = action\n',
     '    runtime_globals["action"] = action\n    _tools_install(runtime_globals)\n'),
)
_TOOLS_STATS = {"errors": 0}


def tools_patch_sandbox_source(source):
    """The sandbox bootstrap with the helpers pasted in. Raises if an anchor is not found exactly once."""
    text = str(source)
    if "_tools_install(runtime_globals)" in text:
        return text                                   # already patched
    for old, new in _TOOLS_SB_EDITS:
        found = text.count(old)
        if found != 1:
            raise RuntimeError(f"anchor found {found} times, expected 1: {old.strip()!r}")
        text = text.replace(old, new)
    compile(text, "<sandbox>", "exec")                # never ship an unparsable child program
    return text


def tools_namespace(color_chars=""):
    """The helpers exactly as the sandbox defines them, in a fresh namespace (self-test and validator)."""
    ns = {"__name__": "_agentfix_tools_selftest", "COLOR_CHARS": color_chars}
    exec(compile(TOOLS_SANDBOX_SOURCE, "<agentfix_tools>", "exec"), ns)
    g = {}
    ns["_tools_install"](g)
    return ns, g


def tools_selftest():
    """A 5x5 lattice of 4-pixel tiles with a 1-pixel gutter, one object moved; raises on any wrong answer."""
    _, g = tools_namespace()
    board = [["B"] * 26 for _ in range(26)]
    for i in range(5):
        for j in range(5):
            for r in range(4):
                for c in range(4):
                    board[1 + 5 * i + r][1 + 5 * j + c] = "W"
    after = [row[:] for row in board]
    for r in range(2, 4):
        for c in range(2, 4):
            board[r][c] = "R"                          # tile (0,0) holds a red 2x2 ...
            after[5 + r][c] = "R"                      # ... which moves to tile (1,0)
    before_s, after_s = ["".join(x) for x in board], ["".join(x) for x in after]
    t = g["tiles"](after_s)
    assert t["pitch"] == (5, 5) and t["shape"] == (5, 5), str(t)
    assert t.rows[1][0] == "R" and t.rows[0][0] == "W" and t.rows[4][4] == "W", str(t)
    assert after_s[t.pixel(1, 0)[0]][t.pixel(1, 0)[1]] == "R" and t.tile(*t.pixel(2, 1)) == (2, 1), str(t)
    given = g["tiles"](after_s, pitch=5)                # phase voted by the tiles' corners
    assert given["origin"] == (1, 1) and given.rows == t.rows, str(given)
    assert g["tiles"](after_s, pitch=5, origin=(6, 6))["shape"] == (4, 4)
    d = g["changes"](before_s, after_s, border=0)
    assert d["count"] == 8 and len(d["regions"]) == 2 and d["bbox"] == (2, 2, 8, 3), str(d)
    assert g["path"](t, (0, 0), (2, 2), "W") == ["R", "D", "D", "R"]      # around the red tile at (1,0)
    assert g["path"](["WBW", "WBW", "WWW"], (0, 0), (0, 2), "W") == ["D", "D", "R", "R", "U", "U"]
    assert g["path"](["WBW", "BBW", "WWW"], (0, 0), (2, 2), "W") is None
    step = lambda s: [("inc", s + 1), ("dbl", s * 2)] if s < 100 else []
    assert g["search"](1, step, 10) == ["inc", "dbl", "inc", "dbl"]
    return True


def _tl_error(where, exc):
    _TOOLS_STATS["errors"] += 1
    if _TOOLS_STATS["errors"] <= 5:
        try:
            print(f"AGENTFIX_EVENT tools_error where={where} {type(exc).__name__}: {exc}", flush=True)
        except Exception:
            pass


def install_tools(ta_mod, an_mod, solv_mod, report):
    report = report if isinstance(report, dict) else {}
    report.setdefault("F28_tools", False)
    report["F28_tools_enabled"] = _tl_on("AGENTFIX_TOOLS")
    if not _tl_on("AGENTFIX_TOOLS"):
        return report
    if getattr(ta_mod, "_agentfix_tools_installed", False):
        report["F28_tools"] = True
        return report
    import sys
    sb_mod = sys.modules.get("inference.agent.python_tool_sandbox")
    try:
        if sb_mod is None:
            import inference.agent.python_tool_sandbox as sb_mod      # noqa: F811
        tools_selftest()
        patched = tools_patch_sandbox_source(sb_mod._SANDBOX_BOOTSTRAP)
        addendum = ta_mod.STRUCTURED_RUNTIME_STATE_ADDENDUM
        if not isinstance(addendum, str):
            raise TypeError(f"system addendum is {type(addendum).__name__}, not str")
    except Exception as exc:                          # nothing patched yet -> stock sandbox and prompt
        _tl_error("install", exc)
        report["tools_error"] = f"{type(exc).__name__}: {exc}"
        return report
    # both or neither: helpers the prompt never names are dead weight, a named helper that is missing is worse
    sb_mod._SANDBOX_BOOTSTRAP = patched
    if TOOLS_NOTE not in addendum:
        ta_mod.STRUCTURED_RUNTIME_STATE_ADDENDUM = addendum + TOOLS_NOTE
    ta_mod._agentfix_tools_installed = True
    report["F28_tools"] = True
    report["tools_bootstrap_chars"] = len(patched)
    report["tools_stats"] = _TOOLS_STATS
    try:
        ta_mod._agentfix_report = dict(report)
    except Exception:
        pass
    return report
