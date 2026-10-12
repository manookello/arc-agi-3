"""Harvest the 'General lesson:' lines the model wrote in a notes-lever run, from its per-game request logs.

    python kaggle_submission_franzen/harvest_lessons.py RUN_DIR KERNEL_REF     # needs KAGGLE_API_TOKEN set
    python kaggle_submission_franzen/harvest_lessons.py data/run_traces/franzen_solvedmem_truth_notes_rerun4_v1 \
        nancyadhiambo/franzen-solvedmem-truth-notes-rerun4

The `_solved_levels.json` artifacts keep only a count of lessons (`lessons_added`), not their text. The text is in
the assistant messages of each game-run's `<game>_p<pass>_requests.jsonl` (~60 MB each, ~6 GB for a rerun4 run), so
this downloads the missing logs into RUN_DIR/_requests_tmp in one call, extracts each one's lessons and deletes it. It
writes RUN_DIR/lessons.jsonl, one row per distinct lesson per game-run, and is resumable: game-runs already in it are
skipped.

A lesson is matched the way the lever matches it (solved_levels.find_lessons over content and stored reasoning).
`level` is the level named by the newest 'LEVEL N SOLVED' ask before the message, `in_content` says whether it
reached the visible reply, not just the reasoning.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "levers"))
from solved_levels import find_lessons, message_text  # noqa: E402

ASK_RE = re.compile(r"LEVEL (\d+) SOLVED")


def key_of(lesson: str) -> str:
    return re.sub(r"[^a-z0-9]", "", lesson.lower())


def lessons_in_log(path: Path) -> list[dict]:
    found: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            try:
                messages = json.loads(line).get("messages") or []
            except ValueError:
                continue
            level = None
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                if msg.get("role") == "user":
                    asks = ASK_RE.findall(message_text(msg))
                    if asks:
                        level = int(asks[-1])
                    continue
                if msg.get("role") != "assistant":
                    continue
                content = msg.get("content") if isinstance(msg.get("content"), str) else ""
                for lesson in find_lessons(message_text(msg)):
                    row = found.setdefault(key_of(lesson), {"lesson": lesson, "level": level, "first_request": index,
                                                            "in_content": False})
                    row["in_content"] = row["in_content"] or lesson in " ".join(content.split())
    return list(found.values())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("kernel")
    args = parser.parse_args()
    out_path = args.run_dir / "lessons.jsonl"
    done = set()
    if out_path.is_file():
        done = {json.loads(l)["game_run"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    names = sorted(p.name[:-len("_solved_levels.json")] for p in (args.run_dir / "artifacts").glob("*_solved_levels.json"))
    tmp = args.run_dir / "_requests_tmp"
    tmp.mkdir(exist_ok=True)
    for attempt in range(1, ATTEMPTS + 1):
        # whatever arrived whole is harvested first, so a broken connection only costs the file it broke
        for game_run in names:
            log = next(tmp.rglob(f"{game_run}_requests.jsonl"), None)
            if log is None or game_run in done:
                continue
            if not complete(log):
                log.unlink()
                continue
            rows = lessons_in_log(log)
            size = log.stat().st_size
            log.unlink()
            with out_path.open("a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps({"game_run": game_run, "game": game_run[:4], **row}, ensure_ascii=False) + "\n")
                if not rows:   # a marker row, so a resume skips game-runs that wrote no lesson
                    fh.write(json.dumps({"game_run": game_run, "game": game_run[:4], "lesson": None}) + "\n")
            done.add(game_run)
            print(f"[{len(done)}/{len(names)}] {game_run}: {len(rows)} lessons ({size / 1e6:.0f} MB)", flush=True)
        todo = [g for g in names if g not in done]
        if not todo:
            return 0
        # one call for every missing log: each `kernels output` call pages through the run's whole file listing
        # (~1,000 files), which costs ~1.5 min against ~12 s for the download itself
        print(f"attempt {attempt}: downloading {len(todo)} request logs", flush=True)
        pattern = "(" + "|".join(re.escape(g) for g in todo) + r")_requests\.jsonl$"
        result = subprocess.run(["kaggle", "kernels", "output", args.kernel, "-p", str(tmp), "--file-pattern", pattern],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            print(f"attempt {attempt}: download failed: {result.stderr.strip().splitlines()[-1:]}", flush=True)
    print(f"gave up after {ATTEMPTS} attempts; {len([g for g in names if g not in done])} game-runs left", flush=True)
    return 1


ATTEMPTS = 20


def complete(log: Path) -> bool:
    """A cut download ends mid-line: the last line must be whole JSON (one request is ~0.5 MB, so a cut that lands
    exactly on a line end is unlikely)."""
    with log.open("rb") as fh:
        fh.seek(0, 2)
        end = fh.tell()
        if end == 0:
            return False
        fh.seek(max(0, end - (16 << 20)))
        tail = fh.read()
    if not tail.endswith(b"\n"):
        return False
    last = tail.rstrip(b"\n").rsplit(b"\n", 1)[-1]
    try:
        json.loads(last)
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
