"""Index scheduling: hand a free stream to the waiting game with the best expected score per token.

kaggle_submission_franzen lever `schedidx`. Franzen's gate gives a freed slot to the waiting game with the highest
priority_value(): (what this level banks + a fixed continuation value) x a heuristic chance that decays with the
tokens already spent on the level. This lever replaces that value, at the gate only, with a Gittins-style index:
the best expected score per token over horizons of 20k-320k tokens, given the level being played, the game's level
count and the tokens spent on this level. It is computed offline (scheduler_replay.py --table-out) from the level
costs of our logged Franzen-stack runs, pooled by level number with no game identity, as the 110 unseen games
require. Horizons that cannot finish before the run's deadline are dropped, which takes the place of the tail fade.

Unchanged: games that have not started still outrank every resumed game (the untrimmed band), handover still
happens only at evictions, and the server-side request priority keeps its bands.

Not adopted after replay (scheduler_replay.py --ideas, 2026-10-05): scaling by the game's own pace (-1.7 / -2.1
score at 50 / 100 in flight) and taking a slot back from a collapsed game before its eviction (-0.1 to -1.3).

Inert unless ARC3_PRIORITY_INDEX is on; tool_agent.py calls install() at import when it is.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import threading
from pathlib import Path
from typing import Any

TABLE_FILE = "priority_index_table.json"
# score per token is ~1e-4..1e-3; as an integer priority that is ~100..1000, the same range priority_value()
# produces, far below the 500k endgame offset and the 1M bands
SCALE = 1e6
# tokens one admitted stream generates per second (measured 662 tok/s at 8.6 running in the 2-pass rerun)
DEFAULT_STREAM_TPS = 75.0

_LOCK = threading.Lock()
STATS = {"priced": 0, "horizon_capped": 0, "errors": 0, "last_error": ""}
# the counters live in this process only, so the run's log carries them: one line per LOG_EVERY prices
LOG_EVERY = 500


def _bump(key: str) -> int:
    with _LOCK:
        STATS[key] += 1
        return STATS[key]


class IndexTable:
    def __init__(self, data: dict[str, Any]):
        self.horizons = [float(h) for h in data["horizons"]]
        self.buckets = [float(b) for b in data["buckets"]]
        self.rate = {tuple(int(x) for x in key.split(",")): [float(r) for r in rates]
                     for key, rates in data["rate"].items()}
        bad = [k for k, r in self.rate.items() if len(r) != len(self.horizons) or not all(math.isfinite(x) and x >= 0 for x in r)]
        if bad or not self.rate:
            raise ValueError(f"priority index table is malformed ({len(bad)} bad cells)")

    def value(self, level: int, total_levels: int, tokens_on_level: float, horizon_left: float = math.inf) -> float:
        """Best expected score per token over the horizons that still fit before the deadline (the shortest
        always counts), interpolated in the tokens already spent on this level."""
        L = min(10, max(6, int(total_levels)))
        lvl = min(max(1, int(level)), L)
        usable = [k for k, h in enumerate(self.horizons) if h <= horizon_left] or [0]
        s = max(0.0, float(tokens_on_level))
        b = max(0, bisect.bisect_right(self.buckets, s) - 1)
        lo = max(self.rate[L, lvl, b][k] for k in usable)
        if b + 1 >= len(self.buckets):
            return lo
        hi = max(self.rate[L, lvl, b + 1][k] for k in usable)
        x = (s - self.buckets[b]) / (self.buckets[b + 1] - self.buckets[b])
        return lo + (hi - lo) * x


def load_table(path: Path | None = None) -> IndexTable:
    return IndexTable(json.loads((path or Path(__file__).with_name(TABLE_FILE)).read_text(encoding="utf-8")))


def install(gate_cls: type, log: Any = None) -> None:
    """Replace _PriorityGate._snapshot_priority. Idempotent per class. Any failure falls back to Franzen's value."""
    if getattr(gate_cls, "_priority_index_installed", False):
        return
    table = load_table()
    tps = float(os.environ.get("ARC3_PRIORITY_INDEX_STREAM_TPS", "") or DEFAULT_STREAM_TPS)
    inner = gate_cls._snapshot_priority

    def _snapshot_priority(self, snapshot, now):
        try:
            deadline = getattr(self, "_clock_deadline", None)
            horizon = math.inf if deadline is None else max(0.0, deadline - now) * tps
            if horizon < table.horizons[-1]:
                _bump("horizon_capped")
            total = getattr(snapshot, "total_levels", None) or 10
            value = table.value(snapshot.level, total, snapshot.tokens, horizon)
            if _bump("priced") % LOG_EVERY == 0 and log is not None:
                log.warning("priority index: %d priced, %d horizon-capped, %d fell back (%s)", STATS["priced"],
                            STATS["horizon_capped"], STATS["errors"], STATS["last_error"] or "no error")
            return max(1, int(value * SCALE))
        except Exception as exc:
            if _bump("errors") == 1 and log is not None:
                log.warning("priority index: first fallback to Franzen's value: %s: %s", type(exc).__name__, exc)
            STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return inner(self, snapshot, now)

    _snapshot_priority.__qualname__ = "priority_index._snapshot_priority"
    _snapshot_priority.__wrapped__ = inner
    gate_cls._snapshot_priority = _snapshot_priority
    gate_cls._priority_index_installed = True
    if log is not None:
        log.warning("priority index: installed (ARC3_PRIORITY_INDEX on, %d cells, %.0f tok/s per stream)",
                    len(table.rate), tps)
