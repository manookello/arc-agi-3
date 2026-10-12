"""Replay the priority gate over measured level costs, to compare scheduling policies before any GPU time.

    python kaggle_submission_franzen/level_costs.py --out costs.json
    python kaggle_submission_franzen/scheduler_replay.py costs.json [--sims 200]

The model. Each game-run hides a token cost per level, drawn from that game's own measured costs across our runs
(Kaplan-Meier over completed and censored levels; past the last observation the pooled-by-level curve takes over,
and where that runs out too, the level is unsolvable). The 10 streams generate tokens at one shared rate. A game
holds its slot until its context is evicted (the first after E0 generated tokens, then every E), and then hands
over: the slot goes to the waiting game with the highest priority. Games that have not started outrank every
resumed game, as Franzen's untrimmed band does. Each regime gets the per-game token share it measured (~178k), and
score is the benchmark's level-weighted sum without the efficiency term (cap efficiency measured 99.4%).

What it can say: how a policy redistributes a fixed token budget across games of these measured difficulties.
What it cannot: prefix-cache effects, or whether the model plays a level differently after waiting. Calibrate it
first: under Franzen's policy it must reproduce the regime gap we measured (25 in flight 109 levels, 50 in flight
104.5, 100 in flight 104.2).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

INF = float("inf")
SLOTS = 10
TOKENS_PER_ACTION = 800.0          # measured 808 in the 2-pass rerun
EXCLUDE = {"eval-compact"}         # compaction changed the model's tokens per level

# ------------------------------------------------------------------------------------------- cost model


class KM:
    """Kaplan-Meier survival of a level's token cost from (cost, completed) observations."""

    def __init__(self, obs: list[tuple[float, bool]]):
        obs = sorted(obs)
        self.times, self.surv = [], []
        at_risk, s = len(obs), 1.0
        i = 0
        while i < len(obs):
            t = obs[i][0]
            d = c = 0
            while i < len(obs) and obs[i][0] == t:
                d += obs[i][1]
                c += not obs[i][1]
                i += 1
            if d:
                s *= 1.0 - d / at_risk
                self.times.append(t)
                self.surv.append(s)
            at_risk -= d + c
        self.last = max((o[0] for o in obs), default=0.0)
        self.n = len(obs)

    def survival(self, t: float) -> float:
        k = bisect.bisect_right(self.times, t)
        return 1.0 if k == 0 else self.surv[k - 1]

    def sample_above(self, rng: random.Random, floor: float = 0.0) -> float:
        """A cost > floor, or INF when the curve ends above zero (the caller decides what INF means)."""
        s0 = self.survival(floor)
        if s0 <= 0.0:
            return INF
        u = rng.random() * s0                     # survival value to hit, uniform on (0, s0)
        for t, s in zip(self.times, self.surv):
            if t > floor and s <= u:
                return t
        return INF


def load(source: Path | dict) -> tuple[dict, dict, dict]:
    """`level_costs.py --out` JSON, or the same dict from level_costs.collect()."""
    data = json.loads(source.read_text(encoding="utf-8")) if isinstance(source, Path) else source
    per_game: dict[tuple[str, int], list] = defaultdict(list)
    pooled: dict[int, list] = defaultdict(list)
    levels_of: dict[str, int] = {}
    for run in data.values():
        if run["regime"] in EXCLUDE:
            continue
        for g in run["game_runs"]:
            levels_of[g["game"]] = g["levels"]
            for lvl, cost in enumerate(g["costs"], 1):
                per_game[g["game"], lvl].append((cost, True))
            if g["censored"] is not None:
                per_game[g["game"], g["done"] + 1].append((g["censored"], False))
    for (game, lvl), obs in per_game.items():
        pooled[lvl].extend(obs)
    return per_game, pooled, levels_of


class CostModel:
    def __init__(self, per_game: dict, pooled_obs: dict):
        self.game = {k: KM(v) for k, v in per_game.items()}
        self.pooled = {k: KM(v) for k, v in pooled_obs.items()}

    def sample(self, rng: random.Random, game: str, lvl: int) -> float:
        km = self.game.get((game, lvl))
        if km is None:
            return self.pooled[min(lvl, max(self.pooled))].sample_above(rng)
        cost = km.sample_above(rng)
        if cost < INF:
            return cost
        # beyond this game's support: continue on the pooled curve above the last observation
        return self.pooled[min(lvl, max(self.pooled))].sample_above(rng, km.last)


# ------------------------------------------------------------------------------------------- policies


TAIL_REMAINING = {n: (8.0,) * (n - 3) + (7.0, 5.0, 0.0) for n in range(6, 11)}


def franzen(level: int, L: int, s: float, frac_left: float, token_scale: float = 62000.0,
            tail_scale: float = 1.0, fade: float = 0.2, **_) -> float:
    """priority_value() with the notebook's settings: normalized A, 'remaining' tail, tail fade over the last
    20% of the run, pace off. `level` is the 1-based level being played."""
    L6 = min(10, max(6, L))
    actions = s / TOKENS_PER_ACTION
    eff = (25.0 / (25.0 + actions)) ** 2
    a = level * eff * 55.0 / (L6 * (L6 + 1) / 2)
    tail = TAIL_REMAINING[L6][min(L6, level) - 1] * tail_scale
    if fade:
        tail *= min(1.0, max(0.0, frac_left / fade))
    chance = 0.25 * 0.5 ** ((actions / 115.0) ** 2) + 0.75 * 0.5 ** ((s / token_scale) ** 2)
    return (a + tail) * chance


class IndexTable:
    """Expected score per token over the best horizon, from pooled level costs (a Gittins-style index).

    index(L, level, s) = max over H of E[score gained in the next H tokens | on `level`, s spent] / H. Built only
    from the pooled curves, so it never sees game identity, as on the 110 unseen games."""

    HORIZONS = (20e3, 40e3, 80e3, 160e3, 320e3)
    BUCKETS = (0, 10e3, 20e3, 35e3, 50e3, 70e3, 95e3, 125e3, 160e3, 200e3, 260e3)

    def __init__(self, pooled: dict[int, KM], rng: random.Random, samples: int = 3000):
        # rate[L, level, bucket] = expected score per token for each horizon in HORIZONS
        self.rate: dict[tuple[int, int, int], list[float]] = {}
        for L in range(6, 11):
            w = [100.0 * i / (L * (L + 1) / 2) for i in range(1, L + 1)]
            for level in range(1, L + 1):
                for b, s in enumerate(self.BUCKETS):
                    draws = []
                    for _ in range(samples):
                        km = pooled[min(level, max(pooled))]
                        seq = [km.sample_above(rng, s) - s]
                        for nxt in range(level + 1, L + 1):
                            seq.append(pooled[min(nxt, max(pooled))].sample_above(rng))
                        draws.append(seq)
                    rates = []
                    for H in self.HORIZONS:
                        gain = 0.0
                        for seq in draws:
                            used = 0.0
                            for k, c in enumerate(seq):
                                used += c
                                if used > H:
                                    break
                                gain += w[level - 1 + k]
                        rates.append(gain / samples / H)
                    self.rate[L, level, b] = rates

    def value(self, level: int, L: int, s: float, h_left: float = INF) -> float:
        """Best score per token over the horizons that still fit in the time left (the shortest always counts)."""
        L6 = min(10, max(6, L))
        lvl = min(level, L6)
        usable = [k for k, H in enumerate(self.HORIZONS) if H <= h_left] or [0]
        b = bisect.bisect_right(self.BUCKETS, s) - 1
        lo = max(self.rate[L6, lvl, b][k] for k in usable)
        if b + 1 >= len(self.BUCKETS):
            return lo
        hi = max(self.rate[L6, lvl, b + 1][k] for k in usable)
        x = (s - self.BUCKETS[b]) / (self.BUCKETS[b + 1] - self.BUCKETS[b])
        return lo + (hi - lo) * x

    def __call__(self, level: int, L: int, s: float, frac_left: float = 1.0, h_left: float = INF, **_) -> float:
        return self.value(level, L, s, h_left)

    def to_json(self) -> dict:
        return {"method": "max over horizons H of E[score gained in the next H tokens] / H, Monte Carlo over "
                          "Kaplan-Meier level costs pooled by level number (kaggle_submission_franzen/scheduler_replay.py)",
                "horizons": list(self.HORIZONS), "buckets": list(self.BUCKETS),
                "rate": {f"{L},{lvl},{b}": [float(f"{x:.5g}") for x in r] for (L, lvl, b), r in self.rate.items()}}


class AbandonIndex(IndexTable):
    """Csaky's Gittins-style index (arena/gittins.py, 27 September): the best reward RATE over plans "play up to H
    tokens, giving up on a level once c tokens have been spent on it". Unlike IndexTable the denominator is the
    tokens the plan actually uses, so a game whose next level is uncertain is worth a bounded try, and a game that
    clears quickly keeps its value through heavier levels. c = INF is IndexTable's plan (never abandon), up to the
    denominator. Pooled curves only, as on the unseen games."""

    CAPS = (15e3, 30e3, 60e3, 120e3, INF)

    def __init__(self, pooled: dict[int, KM], rng: random.Random, samples: int = 3000):
        self.rate = {}
        for L in range(6, 11):
            w = [100.0 * i / (L * (L + 1) / 2) for i in range(1, L + 1)]
            for level in range(1, L + 1):
                for b, s in enumerate(self.BUCKETS):
                    draws = []
                    for _ in range(samples):
                        km = pooled[min(level, max(pooled))]
                        seq = [km.sample_above(rng, s) - s]
                        for nxt in range(level + 1, L + 1):
                            seq.append(pooled[min(nxt, max(pooled))].sample_above(rng))
                        draws.append(seq)
                    rates = []
                    for H in self.HORIZONS:
                        best = 0.0
                        for cap in self.CAPS:
                            gain = used_total = 0.0
                            for seq in draws:
                                used, spent0 = 0.0, s
                                for k, c in enumerate(seq):
                                    budget = min(H - used, cap - spent0) if cap < INF else H - used
                                    if budget <= 0:
                                        break
                                    if c <= budget:
                                        used += c
                                        gain += w[level - 1 + k]
                                        spent0 = 0.0
                                    else:
                                        used += budget
                                        break
                                used_total += max(used, 1.0)
                            best = max(best, gain / used_total)
                        rates.append(best)
                    self.rate[L, level, b] = rates


class FoldedIndex:
    """Cross-validated index: a game is ranked by a table built without its own fold of games."""

    def __init__(self, per_game: dict, games: list[str], folds: int, rng: random.Random, samples: int,
                 cap_horizon: bool = True, table_cls: type = IndexTable):
        names = sorted({g for g, _ in per_game})
        rng_order = names[:]
        random.Random(11).shuffle(rng_order)
        self.fold_of = {g: k % folds for k, g in enumerate(rng_order)}
        self.tables = []
        for k in range(folds):
            pooled: dict[int, list] = defaultdict(list)
            for (g, lvl), obs in per_game.items():
                if self.fold_of[g] != k:
                    pooled[lvl].extend(obs)
            self.tables.append(table_cls({l: KM(v) for l, v in pooled.items()}, rng, samples))
        self.games, self.cap = games, cap_horizon

    def __call__(self, level, L, s, frac_left=1.0, game=0, h_left=INF, **_):
        return self.tables[self.fold_of[self.games[game]]].value(level, L, s, h_left if self.cap else INF)


class Oracle:
    """Upper bound: knows every game's true remaining cost and ranks by the next level's score per token.
    No real scheduler can do this; if even the oracle gains little, scheduling is not the lever."""

    oracle = True

    def __init__(self, levels_of: dict, games: list[str]):
        self.levels_of, self.games, self.costs = levels_of, games, None

    def bind(self, costs):
        bound = Oracle(self.levels_of, self.games)
        bound.costs = costs
        return bound

    def __call__(self, level: int, L: int, s: float, frac_left: float = 1.0, game: int = 0, **_) -> float:
        remaining = self.costs[game][level - 1] - s
        if remaining == INF:
            return -1.0
        return (100.0 * level / (L * (L + 1) / 2)) / max(remaining, 1.0)


class Paced:
    """An index policy that reads the game's own pace, as Franzen's ProgressPace measures it (ARC3_PRIORITY_PACE):
    a game m times slower than the reference on its cleared levels is priced as if every cost were scaled by m,
    value(level, L, s / m, h_left / m) / m. m is 1 until a level is cleared."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, level, L, s, frac_left=1.0, h_left=INF, pace=1.0, **kw):
        return self.inner(level, L, s / pace, frac_left, h_left=h_left / pace, **kw) / pace


# Franzen's pace reference (priority_pace_reference.json, by level; fallback for deeper levels)
PACE_REFERENCE = {1: 27011.1, 2: 51072.9, 3: 48932.2, 4: 56352.3, 5: 55797.0, 6: 67264.1, 7: 40699.4, 8: 22696.3}
PACE_FALLBACK = 45925.0


class ProgressPace:
    """tool_agent.py's ProgressPace: an EMA of log(tokens used / reference) over cleared levels, shrunk by
    n / (n + 3) and clipped to [0.5, 2]."""

    def __init__(self):
        self.n, self.log_ratio = 0, 0.0

    def record(self, tokens: float, level: int) -> None:
        obs = math.log(max(1.0, tokens) / PACE_REFERENCE.get(level, PACE_FALLBACK))
        self.log_ratio = obs if self.n == 0 else 0.6 * self.log_ratio + 0.4 * obs
        self.n += 1

    def multiplier(self) -> float:
        conf = self.n / (self.n + 3.0)
        return math.exp(min(math.log(2.0), max(math.log(0.5), conf * self.log_ratio)))


class Signal:
    """The index, tilted by a noisy in-run predictor of the level's remaining cost: what a signal of a given AUC is
    worth. The predictor sees z = log(remaining) + sigma * eps (eps fixed per level attempt) and the value becomes
    index * exp(-beta * (z - log 20k)). sigma is calibrated (signal_sigma) to the AUC a real predictor reaches for
    "clears within the next 20k tokens" (signal_study.py: 0.613)."""

    oracle = True

    def __init__(self, inner, sigma: float, beta: float, seed: int = 99):
        self.inner, self.sigma, self.beta, self.rng = inner, sigma, beta, random.Random(seed)
        self.costs = self.eps = None

    def bind(self, costs):
        bound = Signal(self.inner, self.sigma, self.beta)
        bound.costs = costs
        bound.eps = [[self.rng.gauss(0.0, 1.0) for _ in row] for row in costs]
        return bound

    def __call__(self, level, L, s, frac_left=1.0, game=0, **kw):
        remaining = self.costs[game][level - 1] - s
        z = math.log(max(remaining, 1.0)) if remaining < INF else math.log(1e7)
        z += self.sigma * self.eps[game][level - 1]
        tilt = math.exp(max(-30.0, min(30.0, -self.beta * (z - math.log(20e3)))))
        return self.inner(level, L, s, frac_left, game=game, **kw) * tilt


def signal_auc(model: CostModel, per_game: dict, sigma: float, rng: random.Random, n: int = 4000) -> float:
    """AUC of the noisy predictor for "clears within the next 20k" at the study's checkpoints, over sampled attempts."""
    keys = sorted(per_game)
    pos, neg = [], []
    while len(pos) + len(neg) < n:
        game, level = keys[rng.randrange(len(keys))]
        cost = model.sample(rng, game, level)
        for cp in (10e3, 20e3, 40e3, 60e3, 90e3):
            if cost <= cp:
                break
            score = -((math.log(cost - cp) if cost < INF else math.log(1e7)) + sigma * rng.gauss(0.0, 1.0))
            (pos if cost <= cp + 20e3 else neg).append(score)
    # Mann-Whitney AUC
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def fair(level: int, L: int, s: float, frac_left: float = 1.0, total: float = 0.0, **_) -> float:
    """Least-served game first: an equal token split, ignoring progress."""
    return -total


# ------------------------------------------------------------------------------------------- simulator


def simulate(games: list[str], levels_of: dict, model: CostModel, policy, rng: random.Random,
             share: float = 178e3, e0: float = 50e3, e: float = 35e3, quantum: float = 1000.0,
             preempt: float = 0.0, min_tenure: float = 10e3, refill: float = 5e3, cost_scale: float = 1.0) -> dict:
    """preempt > 0: a running game whose value falls below `preempt` x the best waiting game's, after at least
    `min_tenure` tokens in its slot, hands the slot over early. Its prefix is then lost, so when it resumes it
    first burns `refill` tokens of stream time re-prefilling (an eviction would have cost that anyway)."""
    n = len(games)
    # cost_scale > 1: games harder than the public 25 the policies were fitted on (the hidden set scores ~0.6x)
    costs = [[model.sample(rng, g, lvl) * cost_scale for lvl in range(1, levels_of[g] + 1)] for g in games]
    if getattr(policy, "oracle", False):
        policy = policy.bind(costs)
    done = [0] * n
    s = [0.0] * n
    since = [0.0] * n
    total = [0.0] * n
    stall = [0.0] * n
    pace = [ProgressPace() for _ in range(n)]
    started = [False] * n
    finished = [False] * n
    steps = int(n * share / (SLOTS * quantum))    # wall clock in stream-quanta: each stream emits one per step
    running = list(range(min(SLOTS, n)))
    for i in running:
        started[i] = True
    fresh = list(range(len(running), n))           # dispatch order, as the untrimmed band's tie-break
    waiting: list[int] = []
    preemptions = 0

    def value(j: int, step: int) -> float:
        h_left = (steps - step) * quantum              # tokens one stream can still emit before the deadline
        return policy(done[j] + 1, levels_of[games[j]], s[j], 1.0 - step / steps, game=j, total=total[j],
                      h_left=h_left, pace=pace[j].multiplier())

    def fill(step: int) -> None:
        while len(running) < SLOTS and (fresh or waiting):
            if fresh:
                i = fresh.pop(0)
                started[i] = True
            else:
                i = max(waiting, key=lambda j: value(j, step))
                waiting.remove(i)
            running.append(i)

    for step in range(steps):
        for i in list(running):
            if stall[i] > 0:
                stall[i] -= quantum
                continue
            s[i] += quantum
            total[i] += quantum
            since[i] += quantum
            L = levels_of[games[i]]
            if s[i] >= costs[i][done[i]]:
                pace[i].record(costs[i][done[i]], done[i] + 1)
                done[i] += 1
                s[i] = 0.0
                if done[i] >= L:
                    finished[i] = True
                    running.remove(i)
                    continue
            if since[i] >= (e0 if total[i] <= e0 + quantum else e):
                since[i] = 0.0
                running.remove(i)
                waiting.append(i)
        if preempt and waiting and not fresh:
            best = max(value(j, step) for j in waiting)
            for i in list(running):
                if since[i] >= min_tenure and value(i, step) < preempt * best:
                    running.remove(i)
                    waiting.append(i)
                    since[i] = 0.0
                    stall[i] = refill
                    preemptions += 1
        fill(step)
    score = [100.0 * done[i] * (done[i] + 1) / (levels_of[g] * (levels_of[g] + 1)) for i, g in enumerate(games)]
    return {"levels": sum(done), "score": mean(score), "tokens": total, "done": done, "preemptions": preemptions}


def run_config(name, games, levels_of, model, policy, sims, seed, per_pass, base=None, **kw):
    """Every config replays the same cost draws (one rng, consumed only by the draws), so differences pair."""
    rng = random.Random(seed)
    lv, sc = [], []
    for _ in range(sims):
        r = simulate(games, levels_of, model, policy, rng, **kw)
        lv.append(r["levels"] / per_pass)
        sc.append(r["score"])
    line = f"  {name:44s} levels/pass {mean(lv):6.1f}   score {mean(sc):6.2f}"
    if base is not None:
        dl = [a - b for a, b in zip(lv, base[0])]
        ds = [a - b for a, b in zip(sc, base[1])]
        line += (f"   vs base: levels {mean(dl):+5.1f} (se {pstdev(dl) / len(dl) ** .5:.2f})"
                 f"  score {mean(ds):+5.2f} (se {pstdev(ds) / len(ds) ** .5:.2f}, wins {sum(d > 0 for d in ds)}/{len(ds)})")
    print(line)
    return lv, sc


TABLE_SEED, TABLE_SAMPLES = 7, 4000      # what levers/priority_index_table.json was generated with


def table_text(model: CostModel, seed: int = TABLE_SEED, samples: int = TABLE_SAMPLES) -> str:
    """The lever's table file: the full-data index, one cell per line so the patch that ships it diffs readably."""
    data = IndexTable(model.pooled, random.Random(seed), samples=samples).to_json()
    rate = data.pop("rate")
    text = (json.dumps(data)[:-1] + ', "rate": {\n'
            + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in rate.items()) + "\n}}\n")
    json.loads(text)
    return text


def refit(args, per_game: dict, model: CostModel, names: list[str], levels_of: dict, kw: dict) -> int:
    """Does the index gain from the runs logged since the table was generated? Both indexes are 5-fold by game, so
    they differ only in the data behind them. Two simulated worlds: every run, and the shipping config's own rerun4
    passes (sched+notes and notes), where the old data is out of sample."""
    import level_costs
    data = json.loads(args.costs.read_text(encoding="utf-8"))
    missing = sorted(set(level_costs.NEW_RUNS) - set(data))
    if missing:
        print(f"refit: {args.costs} lacks {missing}; build it with `level_costs.py --with-new`")
        return 1
    old_per_game = load({r: v for r, v in data.items() if r in level_costs.RUNS})[0]
    shipping = {r: v for r, v in data.items() if r in level_costs.NEW_RUNS and v["regime"] == "rerun4"}
    worlds = {"every run": model, "the shipping config's rerun4 passes": CostModel(*load(shipping)[:2])}
    passes_of = {r: len(v["game_runs"]) // 25 for r, v in data.items() if v["regime"] not in EXCLUDE}
    print("data: shipped table", sum(n for r, n in passes_of.items() if r in level_costs.RUNS), "passes; refit adds",
          sum(n for r, n in passes_of.items() if r in level_costs.NEW_RUNS))
    for wname, world in worlds.items():
        for passes in (2, 4):
            games = [g for g in names for _ in range(passes)]
            print(f"\nworld: {wname}, {25 * passes} in flight; paired against the index on the shipped data:")
            old = FoldedIndex(old_per_game, games, 5, random.Random(args.seed), args.samples)
            new = FoldedIndex(per_game, games, 5, random.Random(args.seed), args.samples)
            base = run_config("index, shipped data (5-fold by game)", games, levels_of, world, old, args.sims,
                              args.seed, passes, **kw)
            run_config("franzen (for scale)", games, levels_of, world, franzen, args.sims, args.seed, passes,
                       base=base, **kw)
            run_config("index, refit on every run (5-fold by game)", games, levels_of, world, new, args.sims,
                       args.seed, passes, base=base, **kw)
            b2 = run_config("index, shipped data, costs x2", games, levels_of, world, old, args.sims, args.seed,
                            passes, cost_scale=2.0, **kw)
            run_config("index, refit, costs x2", games, levels_of, world, new, args.sims, args.seed, passes,
                       base=b2, cost_scale=2.0, **kw)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("costs", type=Path)
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--seed", type=int, default=TABLE_SEED)
    parser.add_argument("--e0", type=float, default=50e3)
    parser.add_argument("--e", type=float, default=35e3)
    parser.add_argument("--samples", type=int, default=600, help="Monte Carlo draws per index-table cell")
    parser.add_argument("--table-out", type=Path, help="write the full-data index table as JSON")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--table-only", action="store_true", help="with --table-out: skip the policy comparison")
    parser.add_argument("--ideas", action="store_true", help="price the follow-ups (own pace, preemption)")
    parser.add_argument("--signal-value", action="store_true", help="points an in-run predictor of a given AUC buys")
    parser.add_argument("--harder", action="store_true", help="index vs Franzen when every level costs 1.5-3x more")
    parser.add_argument("--abandon", action="store_true",
                        help="Csaky's abandon-option Gittins index against the shipped index (2026-10-10)")
    parser.add_argument("--refit", action="store_true",
                        help="costs from `level_costs.py --with-new`: the index refit on NEW_RUNS too, against the "
                             "shipped data (2026-10-11)")
    args = parser.parse_args()
    per_game, pooled_obs, levels_of = load(args.costs)
    model = CostModel(per_game, pooled_obs)
    names = sorted(levels_of)
    kw = {"e0": args.e0, "e": args.e}
    if args.refit:
        return refit(args, per_game, model, names, levels_of, kw)
    print(f"calibration: Franzen's policy at 25 / 50 / 100 in flight (measured 109 / 104.5 / 104.2 levels per pass)")
    for passes in (() if args.skip_calibration else (1, 2, 4)):
        run_config(f"franzen, {25 * passes} in flight", [g for g in names for _ in range(passes)], levels_of, model,
                   franzen, args.sims, args.seed, passes, **kw)
    if args.abandon:
        # Csaky's arena idea: price a game by its best reward rate with the option to give up on a level
        for passes in (2, 4):
            games = [g for g in names for _ in range(passes)]
            print(f"\n{25 * passes} in flight; paired against the shipped index (5-fold by game):")
            idx = FoldedIndex(per_game, games, 5, random.Random(args.seed), args.samples)
            base = run_config("index (schedidx as shipped)", games, levels_of, model, idx, args.sims, args.seed,
                              passes, **kw)
            run_config("franzen (for scale)", games, levels_of, model, franzen, args.sims, args.seed, passes,
                       base=base, **kw)
            gidx = FoldedIndex(per_game, games, 5, random.Random(args.seed), args.samples, table_cls=AbandonIndex)
            run_config("abandon-option index (Csaky)", games, levels_of, model, gidx, args.sims, args.seed, passes,
                       base=base, **kw)
            run_config("abandon-option index + own pace", games, levels_of, model, Paced(gidx), args.sims, args.seed,
                       passes, base=base, **kw)
            for scale in (1.5, 2.0):
                b2 = run_config(f"index, costs x{scale}", games, levels_of, model, idx, args.sims, args.seed, passes,
                                cost_scale=scale, **kw)
                run_config(f"abandon-option index, costs x{scale}", games, levels_of, model, gidx, args.sims,
                           args.seed, passes, base=b2, cost_scale=scale, **kw)
            run_config("ORACLE", games, levels_of, model, Oracle(levels_of, games), args.sims, args.seed, passes,
                       base=base, **kw)
        return 0
    if args.harder:
        # transfer check: does the index (fitted on public costs) still beat Franzen's when every level costs more?
        for passes in (2, 4):
            games = [g for g in names for _ in range(passes)]
            idx = FoldedIndex(per_game, games, 5, random.Random(args.seed), args.samples)
            print(f"\n{25 * passes} in flight:")
            for scale in (1.0, 1.5, 2.0, 3.0):
                base = run_config(f"franzen, costs x{scale}", games, levels_of, model, franzen, args.sims, args.seed,
                                  passes, cost_scale=scale, **kw)
                run_config(f"index,   costs x{scale}", games, levels_of, model, idx, args.sims, args.seed, passes,
                           base=base, cost_scale=scale, **kw)
        return 0
    if args.signal_value:
        # what is an in-run predictor of a given AUC worth in points?
        rng = random.Random(args.seed)
        grid = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        aucs = {sg: signal_auc(model, per_game, sg, rng) for sg in grid}
        print("predictor noise sigma -> AUC for 'clears within the next 20k':",
              ", ".join(f"{sg}: {a:.3f}" for sg, a in aucs.items()))
        games = [g for g in names for _ in range(2)]
        idx = FoldedIndex(per_game, games, 5, random.Random(args.seed), args.samples)
        print("\n50 in flight; paired against the shipped index:")
        base = run_config("index (schedidx as shipped)", games, levels_of, model, idx, args.sims, args.seed, 2, **kw)
        for sg in grid:
            for beta in (0.5, 1.0):
                run_config(f"index x signal, AUC {aucs[sg]:.2f} (sigma {sg}), beta {beta}", games, levels_of, model,
                           Signal(idx, sg, beta), args.sims, args.seed, 2, base=base, **kw)
        return 0
    if args.ideas:
        # follow-ups to the shipped index: the game's own pace, and taking a slot back from a collapsed game
        for passes in (2, 4):
            games = [g for g in names for _ in range(passes)]
            print(f"\nfollow-ups at {25 * passes} in flight; paired against the shipped index (5-fold by game):")
            idx = FoldedIndex(per_game, games, 5, random.Random(args.seed), args.samples)
            base = run_config("index (schedidx as shipped)", games, levels_of, model, idx, args.sims, args.seed,
                              passes, **kw)
            run_config("franzen (for scale)", games, levels_of, model, franzen, args.sims, args.seed, passes,
                       base=base, **kw)
            run_config("index + own pace", games, levels_of, model, Paced(idx), args.sims, args.seed, passes,
                       base=base, **kw)
            for r in (0.3, 0.5):
                run_config(f"index + preempt below {r} x best waiter", games, levels_of, model, idx, args.sims,
                           args.seed, passes, base=base, preempt=r, **kw)
                run_config(f"index + own pace + preempt {r}", games, levels_of, model, Paced(idx), args.sims,
                           args.seed, passes, base=base, preempt=r, **kw)
            run_config("ORACLE", games, levels_of, model, Oracle(levels_of, games), args.sims, args.seed, passes,
                       base=base, **kw)
        return 0
    if args.table_only:
        passes_list = ()
    else:
        passes_list = ((2, "the rerun profile"), (4, "Franzen's 4-pass, closest to the rerun's ~110"))
    for passes, label in passes_list:
        games = [g for g in names for _ in range(passes)]
        print(f"\npolicies at {25 * passes} in flight ({label}); same cost draws, paired against Franzen's:")
        base = run_config("franzen (notebook settings)", games, levels_of, model, franzen, args.sims, args.seed,
                          passes, **kw)
        policies = {
            "fair share (least tokens first)": fair,
            "franzen, no tail": lambda *a, **k: franzen(*a, tail_scale=0.0, **k),
            "index, in-sample (optimistic)": IndexTable(model.pooled, random.Random(args.seed), samples=args.samples),
            "index, 5-fold by game, no horizon cap": FoldedIndex(per_game, games, 5, random.Random(args.seed),
                                                                 args.samples, cap_horizon=False),
            "index, 5-fold by game": FoldedIndex(per_game, games, 5, random.Random(args.seed), args.samples),
            "ORACLE (true remaining cost)": Oracle(levels_of, games),
        }
        for name, pol in policies.items():
            run_config(name, games, levels_of, model, pol, args.sims, args.seed, passes, base=base, **kw)
    if args.table_out:
        args.table_out.write_bytes(table_text(model, args.seed, args.samples * 4).encode("ascii"))
        print(f"wrote {args.table_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
