"""Which in-run signals predict that the current level clears soon? Allocation headroom, measured offline.

    python kaggle_submission_franzen/signal_study.py

The stream gate already knows (level count, level, tokens spent on the level). The replay's oracle, which knows each
level's true remaining cost, is still +5.5 to +6.6 points over that index, so a signal is only worth building if it
predicts clearing BEYOND those three. For every level attempt in the archived Franzen-stack runs, at checkpoints of
10k / 20k / 40k / 60k / 90k tokens into the level, it computes the signals from the action history so far and asks:
did the level clear within the next 20k tokens? Attempts the run cut off inside that window are dropped (censored).

Reports each signal's own AUC at each checkpoint, then a game-grouped 5-fold logistic regression: base features
(level, level count, tokens on level) vs base + signals. Only the cross-validated AUC gain counts.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

TRACES = Path(__file__).resolve().parent.parent / "data" / "run_traces"
RUNS = ["franzen_own_v3_4pass", "franzen_solvedmem_truth_rerun_v1", "franzen_solvedmem_truth_sched_rerun_v1",
        "franzen_solvedmem_truth_sched_assay_rerun_v1", "franzen_baseline_eval_v1", "franzen_solvedmem_eval_v1",
        "franzen_solvedmem_eval_v2"]
CHECKPOINTS = (10e3, 20e3, 40e3, 60e3, 90e3)
WINDOW = 20e3
PACE_REF = {1: 27011.1, 2: 51072.9, 3: 48932.2, 4: 56352.3, 5: 55797.0, 6: 67264.1, 7: 40699.4, 8: 22696.3}


FRAME_SIGNALS = ("change_rate", "recent_change_rate", "novel_rate", "recent_novel_rate", "distinct_states",
                 "since_novel", "game_overs")


def frame_signals(frames: list[list[int]], upto: int) -> dict[str, float]:
    """Board facts of one level attempt's first `upto` actions (frame_features.py: changed, novel, game over)."""
    f = frames[:upto]
    if not f:
        return {k: 0.0 for k in FRAME_SIGNALS}
    recent = f[-10:]
    last_novel = max((i for i, r in enumerate(f) if r[1]), default=-1)
    return {
        "change_rate": sum(r[0] for r in f) / len(f),
        "recent_change_rate": sum(r[0] for r in recent) / len(recent),
        "novel_rate": sum(r[1] for r in f) / len(f),
        "recent_novel_rate": sum(r[1] for r in recent) / len(recent),
        "distinct_states": sum(r[1] for r in f),
        "since_novel": len(f) - 1 - last_novel,
        "game_overs": sum(r[2] for r in f),
    }


def signals(acts: list[dict], toks: list[int], upto: int, prior_ratio: float) -> dict[str, float]:
    """Features of one level attempt from its first `upto` actions."""
    a, t = acts[:upto], toks[:upto]
    turns = [i for i, x in enumerate(t) if x > 0]
    n_turns = max(1, len(turns))
    per_turn = []                                   # actions issued by each turn
    for k, start in enumerate(turns):
        end = turns[k + 1] if k + 1 < len(turns) else len(a)
        per_turn.append(end - start)
    recent = per_turn[-3:] or [len(a)]
    recent_tok = [t[i] for i in turns[-3:]] or [0]
    first_tok = [t[i] for i in turns[:3]] or [0]
    ids = [x["id"] for x in a]
    clicks = [json.dumps(x.get("data") or {}, sort_keys=True) for x in a if x["id"] == "ACTION6"]
    keys = [x["id"] + json.dumps(x.get("data") or {}, sort_keys=True) for x in a]
    repeats = sum(1 for i in range(1, len(keys)) if keys[i] == keys[i - 1])
    return {
        "turns": len(turns),
        "actions": len(a),
        "actions_per_turn": len(a) / n_turns,
        "recent_actions_per_turn": sum(recent) / len(recent),
        "last_turn_actions": recent[-1],
        "recent_tokens_per_turn": sum(recent_tok) / len(recent_tok),
        "token_trend": (sum(recent_tok) / len(recent_tok)) / max(1.0, sum(first_tok) / len(first_tok)),
        "click_share": len(clicks) / max(1, len(a)),
        "distinct_click_share": len(set(clicks)) / max(1, len(clicks)),
        "repeat_share": repeats / max(1, len(a) - 1),
        "resets": ids.count("RESET"),
        "undos": ids.count("ACTION7"),
        "distinct_action_types": len(set(ids)),
        "prior_pace_log": prior_ratio,
    }


def collect() -> list[dict]:
    rows = []
    for run in RUNS:
        path = TRACES / run / "benchmark.json"
        if not path.is_file():
            continue
        ff_path = TRACES / run / "frame_features.json"
        frames_all = json.loads(ff_path.read_text(encoding="utf-8")) if ff_path.is_file() else None
        for gi, gr in enumerate(json.loads(path.read_text(encoding="utf-8"))["game_runs"]):
            game, done, L = gr["game_id"][:4], gr["levels_completed"], gr["number_of_levels"]
            hist = gr["history"]
            frames_run = frames_all[gi] if frames_all is not None else None
            i, logs = 0, []
            for lvl in range(min(done + 1, L)):
                n = gr["actions_per_level"][lvl]
                acts = [h["action"] for h in hist[i:i + n]]
                toks = [int(h.get("generated_tokens") or 0) for h in hist[i:i + n]]
                frames = frames_run[i:i + n] if frames_run is not None else None
                i += n
                total = sum(toks)
                cleared = lvl < done
                prior = sum(logs) / len(logs) if logs else 0.0
                cum = np.cumsum(toks) if toks else np.array([0])
                for cp in CHECKPOINTS:
                    if total < cp and cleared:
                        continue                         # cleared before this checkpoint
                    if total < cp:
                        continue                         # stopped before reaching it
                    upto = int(np.searchsorted(cum, cp, side="left")) + 1
                    pos = cleared and total <= cp + WINDOW
                    if not cleared and total < cp + WINDOW:
                        continue                         # run ended inside the window: censored
                    row = {"run": run, "game": game, "level": lvl + 1, "L": L, "cp": cp, "y": int(pos),
                           "has_frames": frames is not None, **signals(acts, toks, upto, prior)}
                    if frames is not None:
                        row.update(frame_signals(frames, upto))
                    rows.append(row)
                if cleared:
                    logs.append(math.log(max(1.0, total) / PACE_REF.get(lvl + 1, 45925.0)))
    return rows


def cv_auc(rows: list[dict], feats: list[str]) -> tuple[float, list]:
    y = np.array([r["y"] for r in rows])
    groups = np.array([r["game"] for r in rows])
    X = np.array([[r[f] for f in feats] for r in rows], dtype=float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    preds = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        preds[te] = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    coefs = sorted(zip(feats, LogisticRegression(max_iter=2000).fit(X, y).coef_[0]), key=lambda kv: -abs(kv[1]))
    return roc_auc_score(y, preds), coefs


def main() -> int:
    rows = collect()
    framed = [r for r in rows if r["has_frames"]]
    if framed:
        for r in framed:
            r["log_cp"] = math.log(r["cp"])
        hist_names = [k for k in rows[0] if k not in {"run", "game", "level", "L", "cp", "y", "has_frames", "log_cp"}
                      and k not in FRAME_SIGNALS]
        print(f"runs with board facts: {sorted({r['run'] for r in framed})}; observations {len(framed)}, "
              f"positives {sum(r['y'] for r in framed)}")
        print(f"\n{'board signal':26s} " + " ".join(f"{int(cp / 1e3):>4d}k" for cp in CHECKPOINTS))
        for name in FRAME_SIGNALS:
            line = []
            for cp in CHECKPOINTS:
                sub = [r for r in framed if r["cp"] == cp]
                ys = [r["y"] for r in sub]
                line.append(f"{roc_auc_score(ys, [r[name] for r in sub]):5.2f}" if len(set(ys)) > 1 else "   - ")
            print(f"{name:26s} " + " ".join(line))
        base = ["level", "L", "log_cp"]
        for label, feats in (("base", base), ("base + history signals", base + hist_names),
                             ("base + board signals", base + list(FRAME_SIGNALS)),
                             ("base + history + board signals", base + hist_names + list(FRAME_SIGNALS))):
            auc, coefs = cv_auc(framed, feats)
            print(f"5-fold by game on these runs, {label:34s} AUC {auc:.3f}")
        print("  strongest: " + ", ".join(f"{k} {v:+.2f}" for k, v in coefs[:8]))
        print()
    rows = [{k: v for k, v in r.items() if k not in FRAME_SIGNALS} for r in rows]
    names = [k for k in rows[0] if k not in {"run", "game", "level", "L", "cp", "y", "has_frames", "log_cp"}]
    print(f"checkpoint observations: {len(rows)}; positives (cleared within the next 20k) {sum(r['y'] for r in rows)}")
    print(f"\n{'signal':26s} " + " ".join(f"{int(cp / 1e3):>4d}k" for cp in CHECKPOINTS) + "   (AUC; <0.5 = higher means LESS likely)")
    for name in ["level", "L"] + names:
        line = []
        for cp in CHECKPOINTS:
            sub = [r for r in rows if r["cp"] == cp]
            ys = [r["y"] for r in sub]
            if len(set(ys)) < 2:
                line.append("   - ")
                continue
            line.append(f"{roc_auc_score(ys, [r[name] for r in sub]):5.2f}")
        print(f"{name:26s} " + " ".join(line))
    for r in rows:
        r["log_cp"] = math.log(r["cp"])
    base = ["level", "L", "log_cp"]
    full = base + names
    y = np.array([r["y"] for r in rows])
    groups = np.array([r["game"] for r in rows])
    for label, feats in (("base: level, level count, tokens on level", base), ("base + all signals", full)):
        X = np.array([[r[f] for f in feats] for r in rows], dtype=float)
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        preds = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
            preds[te] = m.predict_proba(X[te])[:, 1]
        print(f"\n5-fold by game, {label:44s} AUC {roc_auc_score(y, preds):.3f}")
        if feats is full:
            m = LogisticRegression(max_iter=2000).fit(X, y)
            coefs = sorted(zip(feats, m.coef_[0]), key=lambda kv: -abs(kv[1]))
            print("  strongest standardized coefficients: " + ", ".join(f"{k} {v:+.2f}" for k, v in coefs[:8]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
