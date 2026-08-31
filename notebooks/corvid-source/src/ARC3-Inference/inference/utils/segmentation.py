"""Connected-component segmentation of a single frame layer.

This module is intentionally self-contained -- standard library only, no project
imports, no ``from __future__`` import -- so its source can be spliced verbatim into
the Python-tool sandbox bootstrap, where project packages are not importable.
"""

import hashlib

_ORTH = ((-1, 0), (1, 0), (0, -1), (0, 1))
# clockwise Moore-neighbour offsets, starting at NW
_CW = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
_CW_INDEX = {off: i for i, off in enumerate(_CW)}


def _trace_outer_contour(cells, start):
    """Moore-neighbour trace of a 4-connected component's outer perimeter, clockwise."""
    if len(cells) == 1:
        return [start]

    contour = [start]
    b = start
    prev = (start[0], start[1] - 1)  # W neighbour: outside the component since start is reading-order-min
    second = None
    for _ in range(8 * len(cells) + 16):
        idx = _CW_INDEX[(prev[0] - b[0], prev[1] - b[1])]
        nxt = None
        for k in range(1, 9):
            off = _CW[(idx + k) % 8]
            cand = (b[0] + off[0], b[1] + off[1])
            if cand in cells:
                nxt = cand
                back = _CW[(idx + k - 1) % 8]
                new_prev = (b[0] + back[0], b[1] + back[1])
                break
        if nxt is None:
            break
        if second is None:
            second = nxt
        elif b == start and nxt == second:  # Jacob's stopping criterion
            break
        contour.append(nxt)
        prev, b = new_prev, nxt

    if len(contour) > 1 and contour[-1] == contour[0]:
        contour.pop()
    return contour


def _corner_points(contour):
    """Reduce a traced contour loop to only the points where its direction changes."""
    if len(contour) <= 2:
        return list(contour)
    m = len(contour)
    corners = []
    for i in range(m):
        prev, cur, nxt = contour[i - 1], contour[i], contour[(i + 1) % m]
        d_in = (cur[0] - prev[0], cur[1] - prev[1])
        d_out = (nxt[0] - cur[0], nxt[1] - cur[1])
        if d_in != d_out:
            corners.append(cur)
    return corners


def _object_hash(cells, color):
    """Translation-invariant signature of an object: its color plus its cell shape,
    normalized so the top-left of its bounding box is the origin. Same shape + color
    => same hash regardless of position, so objects can be matched across frames."""
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    norm = sorted((r - min_r, c - min_c) for r, c in cells)
    payload = repr((color, norm)).encode()
    return hashlib.sha1(payload).hexdigest()[:16]


def segment_layer(layer, color_chars):
    """Segment one frame layer into connected-component nodes.

    Pass a single layer (if the frame has multiple) and ``color_chars``, the ARC
    color-symbol mapping (indexed by integer color value -> single-char label). The
    layer is partitioned into 4-connected components of equal integer value via flood
    fill, and each component becomes a node. Nodes are ordered by their
    top-most-left-most cell -- unique within a 64x64 layer -- and that order is the
    node ``id``.

    Each node is a dict with:
      - ``id``: index in the top-left ordering.
      - ``color``: the component's ARC color character (looked up in ``color_chars``).
      - ``hash``: a translation-invariant signature of the object -- its color plus its
        cell shape normalized to a top-left origin -- so the same shape gets the same
        hash regardless of position (lets objects be matched across frames, or when
        several similar objects appear in one frame).
      - ``pixels``: number of cells in the component.
      - ``boundary``: the component's outer perimeter as an ordered, clockwise list of
        ``[row, col]`` corner points -- a Moore-neighbour trace reduced to only the
        vertices where the contour changes direction (enclosed holes are not traced).
      - ``children``: ids of components directly enclosed by this node. A is a child of
        B only if B is the innermost component that fully surrounds A (every path from A
        to the grid edge crosses B), which yields a clean nesting tree.

    Returns a dict with:
      - ``nodes``: list of the node dicts above, in id order.
      - ``adjacency_list``: sorted list of ``[i, j]`` id pairs for components that share
        a 4-connected edge (includes parent/child pairs, since they physically touch).
    """
    height = len(layer)
    width = len(layer[0]) if height else 0

    # connected components, 4-connectivity. Reading-order scan => component ids are
    # already ordered by top-most-left-most cell (each layer is 64x64, so it is unique).
    comp_id = [[-1] * width for _ in range(height)]
    components = []  # each: {"value": int, "cells": set[(r, c)], "start": (r, c)}
    for sr in range(height):
        for sc in range(width):
            if comp_id[sr][sc] != -1:
                continue
            value = layer[sr][sc]
            cid = len(components)
            cells = set()
            stack = [(sr, sc)]
            comp_id[sr][sc] = cid
            while stack:
                r, c = stack.pop()
                cells.add((r, c))
                for dr, dc in _ORTH:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < height and 0 <= nc < width and comp_id[nr][nc] == -1 and layer[nr][nc] == value:
                        comp_id[nr][nc] = cid
                        stack.append((nr, nc))
            components.append({"value": int(value), "cells": cells, "start": (sr, sc)})

    n = len(components)

    # adjacency between components: any two components with 4-adjacent cells
    adj_pairs = set()
    for r in range(height):
        for c in range(width):
            cid = comp_id[r][c]
            if r + 1 < height and comp_id[r + 1][c] != cid:
                other = comp_id[r + 1][c]
                adj_pairs.add((min(cid, other), max(cid, other)))
            if c + 1 < width and comp_id[r][c + 1] != cid:
                other = comp_id[r][c + 1]
                adj_pairs.add((min(cid, other), max(cid, other)))
    adjacency_list = sorted([a, b] for a, b in adj_pairs)

    # containment: for each component b, flood-fill its complement inward from the grid
    # border; any component whose cells are never reached is enclosed by b.
    enclosers = [set() for _ in range(n)]
    for b in range(n):
        reached = [[False] * width for _ in range(height)]
        stack = []
        for r in range(height):
            for c in (0, width - 1):
                if comp_id[r][c] != b and not reached[r][c]:
                    reached[r][c] = True
                    stack.append((r, c))
        for c in range(width):
            for r in (0, height - 1):
                if comp_id[r][c] != b and not reached[r][c]:
                    reached[r][c] = True
                    stack.append((r, c))
        while stack:
            r, c = stack.pop()
            for dr, dc in _ORTH:
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width and not reached[nr][nc] and comp_id[nr][nc] != b:
                    reached[nr][nc] = True
                    stack.append((nr, nc))
        for a in range(n):
            if a == b:
                continue
            ar, ac = components[a]["start"]
            if not reached[ar][ac]:
                enclosers[a].add(b)

    # parent = innermost encloser. enclosers are transitive, so along a nesting chain the
    # innermost component is the one that is itself most deeply enclosed.
    children = [[] for _ in range(n)]
    for a in range(n):
        if enclosers[a]:
            parent = max(enclosers[a], key=lambda e: (len(enclosers[e]), -e))
            children[parent].append(a)
    for child_list in children:
        child_list.sort()

    nodes = []
    for cid in range(n):
        comp = components[cid]
        color = color_chars[max(0, min(15, comp["value"]))]
        boundary = _corner_points(_trace_outer_contour(comp["cells"], comp["start"]))
        nodes.append(
            {
                "id": cid,
                "color": color,
                "hash": _object_hash(comp["cells"], color),
                "pixels": len(comp["cells"]),
                "boundary": [[r, c] for r, c in boundary],
                "children": children[cid],
            }
        )

    return {"nodes": nodes, "adjacency_list": adjacency_list}


def _anchor(node):
    """Top-left of the node's bounding box.

    Under a pure translation every cell shifts by the same offset, so this anchor shifts
    by exactly that offset. `boundary` holds the outer contour's corner points, whose
    min row/col is the bounding box, so no `cells` field is needed."""
    pts = node.get("cells") or node.get("boundary") or []
    if not pts:
        return (0, 0)
    return (min(p[0] for p in pts), min(p[1] for p in pts))


# Matching is O(prev*cur) inside one hash bucket; a board of alternating single cells
# would put thousands of same-shape objects in one. Past this many pairs, fall back to
# pairing in segmentation order, which is still a correct 1:1 assignment.
_MAX_MATCH_PAIRS = 4096


def track_objects(prev_nodes, cur_nodes):
    """Match objects across two frames so a move is reported as a move.

    Comparing SETS of shape hashes cannot work: _object_hash is translation-invariant, so
    an object that merely moved is in both sets and reads as no change at all. Match
    instances within a hash bucket, nearest anchor first, so an object is paired with the
    instance of itself that moved least."""
    prev_by, cur_by = {}, {}
    for node in prev_nodes:
        prev_by.setdefault(node["hash"], []).append(node)
    for node in cur_nodes:
        cur_by.setdefault(node["hash"], []).append(node)

    moved, added, removed, still = [], [], [], 0
    for shape, previous in prev_by.items():
        current = cur_by.get(shape, [])
        if not current:
            removed.extend(previous)
            continue
        if len(previous) * len(current) > _MAX_MATCH_PAIRS:
            pairs = [(i, i) for i in range(min(len(previous), len(current)))]
        else:
            cand = sorted(
                (abs(_anchor(p)[0] - _anchor(c)[0]) + abs(_anchor(p)[1] - _anchor(c)[1]), i, j)
                for i, p in enumerate(previous) for j, c in enumerate(current))
            used_p, used_c, pairs = set(), set(), []
            for _, i, j in cand:
                if i in used_p or j in used_c:
                    continue
                used_p.add(i)
                used_c.add(j)
                pairs.append((i, j))
        mp = set(i for i, _ in pairs)
        mc = set(j for _, j in pairs)
        for i, j in pairs:
            (br, bc), (ar, ac) = _anchor(previous[i]), _anchor(current[j])
            if (br, bc) == (ar, ac):
                still += 1
            else:
                moved.append((previous[i], current[j], ar - br, ac - bc))
        removed.extend(p for i, p in enumerate(previous) if i not in mp)
        added.extend(c for j, c in enumerate(current) if j not in mc)
    for shape, current in cur_by.items():
        if shape not in prev_by:
            added.extend(current)
    return {"moved": moved, "added": added, "removed": removed, "still": still}


def motion_text(prev_seg, cur_seg, color_chars=None, limit=6):
    """One compact line naming what moved, appeared and vanished.

    Deliberately short. Prefill is already ~84% of this run's token work, so a channel
    that dumps the whole board would cost more than the reasoning it saves. The largest
    object is dropped as background: its hash changes on any single-cell change elsewhere,
    which would report a spurious move every turn."""
    def _fg(seg):
        nodes = (seg or {}).get("nodes") or []
        if not nodes:
            return []
        bg = max(nodes, key=lambda n: n["pixels"])["hash"]
        return [n for n in nodes if n["hash"] != bg]

    t = track_objects(_fg(prev_seg), _fg(cur_seg))
    parts = []
    for before, _after, dr, dc in t["moved"][:limit]:
        r, c = _anchor(before)
        parts.append("%sx%d (%d,%d) [%+d,%+d]"
                     % (before["color"], before["pixels"], r, c, dr, dc))
    if len(t["moved"]) > limit:
        parts.append("+%d more moved" % (len(t["moved"]) - limit))
    for label, group in (("appeared", t["added"]), ("vanished", t["removed"])):
        if group:
            parts.append("%s %d" % (label, len(group)))
    return "; ".join(parts)
