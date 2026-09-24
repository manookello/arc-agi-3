"""Does replaying an archived action sequence reproduce the archived boards?

Usage: `python tools/engine_replay_check.py RUN [RUN ...] [--games ls20,vc33] [--limit N]`

TTT_DESIGN.md's gate G0 scores a proposed action by executing it in the offline engine from an archived
state. That only works if the engine is deterministic: RESET, then the archived actions in order, must
land on the archived boards. This checks exactly that, per game-run, before anything is built on it.

A mismatch is reported at the first action where the replayed board differs from the recorded one.
A game whose local environment version differs from the archived one (the hash in the file name) is
reported as such, not as nondeterminism.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

_MOUSE = re.compile(r"row=(\d+),\s*col=(\d+)")


def events(path: Path):
    for line in path.open(encoding="utf-8", errors="replace"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") in ("initial", "action") and isinstance(e.get("board"), list):
            yield e


def check(arcade, path: Path) -> dict:
    from agent.avo.env import ActionRejected, ArcEnvAdapter

    stem = path.name.removesuffix("_events.jsonl")
    game_version = stem.rpartition("_p")[0]           # e.g. vc33-5430563c
    code = game_version.split("-")[0]
    env = ArcEnvAdapter(arcade, code, seed=0)
    local_version = getattr(env, "game_id", "") or ""
    out = {"run": stem, "actions": 0, "matched": 0, "first_mismatch": None,
           # The adapter reports the short code; a full id is compared on its hash.
           "version": "same" if local_version in ("", code, game_version) else f"local {local_version}"}
    for e in events(path):
        if e["type"] == "initial":
            if env.observe().grid != e["board"]:
                out["first_mismatch"] = "initial board"
                return out
            continue
        name = e.get("action_name") or ""
        kwargs = {}
        if name == "ACTION6":
            m = _MOUSE.search(e.get("action_display") or "")
            if not m:
                out["first_mismatch"] = f"action {e['action_num']}: unparsed {e.get('action_display')}"
                return out
            kwargs = {"x": int(m.group(2)), "y": int(m.group(1))}
        try:
            obs = env.act(name, **kwargs)
        except ActionRejected as exc:
            out["first_mismatch"] = f"action {e['action_num']}: rejected ({exc})"
            return out
        out["actions"] += 1
        if obs.grid != e["board"]:
            out["first_mismatch"] = f"action {e['action_num']} ({name}{kwargs or ''})"
            return out
        out["matched"] += 1
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--games", help="comma-separated game codes to include")
    parser.add_argument("--limit", type=int, default=0, help="max game-runs per run dir")
    args = parser.parse_args()
    wanted = set(args.games.split(",")) if args.games else None

    import arc_agi
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                            environments_dir=str(REPO / "data" / "environment_files"))
    total = clean = 0
    for run in args.runs:
        artifacts = run / "artifacts" if (run / "artifacts").is_dir() else run
        paths = sorted(artifacts.glob("*_events.jsonl"))
        if wanted:
            paths = [p for p in paths if p.name.split("-")[0] in wanted]
        if args.limit:
            paths = paths[: args.limit]
        print(f"=== {run.name}: {len(paths)} game-runs")
        for p in paths:
            try:
                r = check(arcade, p)
            except Exception as exc:                      # a broken game must not stop the sweep
                r = {"run": p.name, "actions": 0, "matched": 0, "version": "?",
                     "first_mismatch": f"crashed: {type(exc).__name__}: {exc}"[:90]}
            total += 1
            clean += r["first_mismatch"] is None
            print("  %-22s %4d/%-4d reproduced  %-10s %s"
                  % (r["run"], r["matched"], r["actions"], r["version"],
                     "OK" if r["first_mismatch"] is None else "MISMATCH at " + r["first_mismatch"]))
    print(f"\n{clean}/{total} game-runs reproduce exactly")
    return 0 if total and clean == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
