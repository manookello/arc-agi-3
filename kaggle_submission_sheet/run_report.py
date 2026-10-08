"""Read a sheetu12b run output and print its pre-registered gates.

    python kaggle_submission_sheet/run_report.py <run_dir> [<baseline_dir> ...] [--arm kvfp8|kvfp8-refresh]

<run_dir> is a downloaded Kaggle output (benchmark.json, score.json, vllm-openai-server.log,
artifacts/*_events.jsonl, and -- for our arms -- stdout.log). Baselines are the two upstream runs
archived at data/run_traces/sheetu12b_ours_0926 and sheetu12b_scott_0922. The gates are the ones
pre-registered in data/run_archive/README.md ("sheetu12b") before either arm was pushed.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

VLLM_RX = re.compile(r"prompt throughput: ([\d.]+).*generation throughput: ([\d.]+).*Running: (\d+).*"
                     r"Waiting: (\d+).*KV cache usage: ([\d.]+)%")
STEP_RX = re.compile(r"analysis_step=(\d+) \| action=(\d+) \| (\d\d):(\d\d):(\d\d)")
UPSTREAM_KV_TOKENS = 105_202
TERMINAL = {"won", "gave_up", "cancelled"}
NOTE = "Harness note: after"


def serving(run: Path) -> dict:
    log = run / "vllm-openai-server.log"
    out = {"kv_tokens": None, "kv_dtype": "auto", "block": None, "samples": 0}
    if not log.is_file():
        return out
    pre, gen, running, waiting, kv, acc = [], [], [], [], [], []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if "GPU KV cache size:" in line and out["kv_tokens"] is None:
            out["kv_tokens"] = int(re.search(r"GPU KV cache size: ([\d,]+)", line)[1].replace(",", ""))
        if "non-default args" in line and "'kv_cache_dtype': 'fp8'" in line:
            out["kv_dtype"] = "fp8"
        if "Setting attention block size to" in line and out["block"] is None:
            out["block"] = int(re.search(r"block size to (\d+)", line)[1])
        m = VLLM_RX.search(line)
        if m:
            p, g, r, w, k = (float(x) for x in m.groups())
            pre.append(p); gen.append(g); running.append(r); waiting.append(w); kv.append(k)
        m = re.search(r"Mean acceptance length: ([\d.]+)", line)
        if m:
            acc.append(float(m[1]))
    live = [i for i, r in enumerate(running) if r > 0]
    if live:
        out.update(
            samples=len(live),
            running=st.mean(running[i] for i in live),
            waiting=st.mean(waiting[i] for i in live),
            kv_pct=st.mean(kv[i] for i in live),
            gen_tok_s=st.mean(gen[i] for i in live),
            prefill_tok_s=st.mean(pre[i] for i in live),
            gen_tokens=10 * sum(gen),          # the logger samples every 10 s
            prefill_tokens=10 * sum(pre),
            mtp_acceptance=st.mean(acc) if acc else None,
        )
    status = run / "vllm-watchdog-status.json"
    events = run / "vllm-watchdog-events.jsonl"
    restarts = 0
    if events.is_file():                       # the watchdog_started line carries max_restart_attempts: not a restart
        for ln in events.read_text(encoding="utf-8").splitlines():
            try:
                restarts = max(restarts, int(json.loads(ln).get("restart_attempts") or 0))
            except Exception:
                continue
    if status.is_file():
        try:
            restarts = max(restarts, int(json.loads(status.read_text(encoding="utf-8")).get("restart_attempts", 0)))
        except Exception:
            pass
    out["watchdog_restarts"] = restarts
    return out


def games(run: Path) -> dict:
    bench = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    scores = json.loads((run / "score.json").read_text(encoding="utf-8"))
    rows = {}
    for r in bench["game_runs"]:
        gid = r["game_id"]
        rows[gid] = {"state": r.get("state"), "levels": int(r.get("levels_completed") or 0),
                     "actions": len(r.get("history") or []),
                     "score": float(scores["games"].get(gid, {}).get("score", 0.0))}
    return {"rows": rows, "overall": float(scores.get("score", 0.0)), "name": run.name}


def steps(run: Path) -> dict:
    """Per-level analysis-step accounting from the events' analysis transcripts."""
    done, tails, per_game, yields, turns, refreshes = [], [], {}, 0, 0, []
    for path in sorted((run / "artifacts").glob("*_events.jsonl")):
        gid = path.name.split("_p0")[0]
        seq, cleared = [], set()
        for line in path.open(encoding="utf-8"):
            e = json.loads(line)
            if e.get("type") == "action" and str(e.get("level_completed")) == "True":
                cleared.add(int(e.get("level") or 0) - 1)
            if e.get("type") != "analysis":
                continue
            text = e.get("transcript", "")
            m = STEP_RX.search(text[:300])
            if not m:
                continue
            turns += 1
            yields += "Yielded control to solver: turn_time_budget" in text
            level = int(e.get("level") or 0)
            seq.append((int(m[1]), level))
            if NOTE in text:
                refreshes.append((gid, int(m[1]), level))
        if not seq:
            continue
        per_game[gid] = max(s for s, _ in seq)
        start_step, cur = seq[0]
        for step, level in seq:
            if level > cur:
                done.append(step - start_step)
                cur, start_step = level, step
        tails.append(seq[-1][0] - start_step)
    after = sum(1 for gid, _, level in refreshes if level in _cleared_levels(run, gid))
    return {"done": done, "tails": tails, "steps_per_game": per_game, "yield_share": yields / max(1, turns),
            "refreshes": refreshes, "refresh_levels_cleared_after": after}


SECTION_RX = re.compile(r"^\[(TOOL CALL: python|TOOL RESULT: python|THINKING|ASSISTANT|USER PROMPT|SYSTEM PROMPT|"
                        r"MODEL RESPONSE META|ANALYZER STATUS)\]\s*$", re.M)
HELPER_RX = re.compile(r"(?<![\w.])(?<!def )(changes|tiles|search|path)\(")
# F28's target games: where memory v1's tool code hand-built tile lattices and state-space searches
TOOLS_GAMES = ("wa30", "m0r0", "lp85", "g50t", "ft09", "tu93", "ls20", "cn04", "tr87")


def tool_code(run: Path) -> dict:
    """What the model writes, from the analysis transcripts (F22 keeps a sample of each game's steps):
    chars of thinking / reply / tool code, and tool calls that use F28's helpers."""
    out = {"think": 0, "reply": 0, "code": 0, "calls": 0, "helper_calls": 0, "helper_games": set(), "by_helper": {}}
    for path in sorted((run / "artifacts").glob("*_events.jsonl")):
        game = path.name[:4]
        for line in path.open(encoding="utf-8"):
            e = json.loads(line)
            if e.get("type") != "analysis":
                continue
            parts = SECTION_RX.split(e.get("transcript", ""))
            for name, body in zip(parts[1::2], parts[2::2]):
                if name == "THINKING":
                    out["think"] += len(body)
                elif name == "ASSISTANT":
                    out["reply"] += len(body)
                elif name == "TOOL CALL: python":
                    out["code"] += len(body)
                    out["calls"] += 1
                    used = set(HELPER_RX.findall(body))
                    if used:
                        out["helper_calls"] += 1
                        out["helper_games"].add(game)
                        for h in used:
                            out["by_helper"][h] = out["by_helper"].get(h, 0) + 1
    written = out["think"] + out["reply"] + out["code"]
    out["code_share"] = out["code"] / max(1, written)
    out["helper_share"] = out["helper_calls"] / max(1, out["calls"])
    out["helper_games"] = sorted(out["helper_games"])
    return out


def _cleared_levels(run: Path, gid: str) -> set:
    """Levels (as reported on analysis events, i.e. the level being played) that were later cleared."""
    bench = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    for r in bench["game_runs"]:
        if r["game_id"] == gid:
            return set(range(1, int(r.get("levels_completed") or 0) + 1))
    return set()


def _kv(line: str) -> dict:
    return dict(re.findall(r"(\w+)=(\S+)", line))


def stdout_events(run: Path) -> dict:
    """AGENTFIX_EVENT / AGENTFIX_TIMING lines from the tee'd stdout.log (the tee starts in the play cell,
    so lines printed by cells 3 and 10 are not in it)."""
    log = run / "stdout.log"
    if not log.is_file():
        return {"stdout": False}
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    chat = [_kv(ln) for ln in lines if ln.startswith("AGENTFIX_TIMING chat ")]
    turns = [_kv(ln) for ln in lines if ln.startswith("AGENTFIX_TIMING analyze ")]
    num = lambda rows, k: [float(r[k]) for r in rows if k in r and re.fullmatch(r"[\d.]+", r[k])]
    finish = {}
    for r in chat:
        finish[r.get("finish", "?")] = finish.get(r.get("finish", "?"), 0) + 1
    games_of = lambda prefix: {_kv(ln).get("game") for ln in lines if ln.startswith(prefix)} - {None}
    out = {"stdout": True,
           "refresh_events": sum(ln.startswith("AGENTFIX_EVENT refresh state=") for ln in lines),
           "refresh_errors": sum(ln.startswith("AGENTFIX_EVENT refresh_error") for ln in lines),
           "memory_carries": sum(ln.startswith("AGENTFIX_EVENT memory_carry ") for ln in lines),
           "memory_games": len(games_of("AGENTFIX_EVENT memory_carry ")),
           "memory_errors": sum(ln.startswith("AGENTFIX_EVENT memory_error") for ln in lines),
           "chrono_sheets": sum(ln.startswith("AGENTFIX_EVENT chrono game=") for ln in lines),
           "chrono_multi": sum(1 for ln in lines if ln.startswith("AGENTFIX_EVENT chrono game=")
                               and int(_kv(ln).get("actions", "0")) > 1),
           "chrono_errors": sum(ln.startswith("AGENTFIX_EVENT chrono_error") for ln in lines),
           "stall_naps": sum(ln.startswith("AGENTFIX_EVENT stall ") for ln in lines),
           "stall_games": len({_kv(ln).get("state") for ln in lines if ln.startswith("AGENTFIX_EVENT stall ")} - {None}),
           "stall_sleep_s": sum(float(_kv(ln).get("sleep", "0")) for ln in lines if ln.startswith("AGENTFIX_EVENT stall ")),
           "image_dedupes": sum(ln.startswith("AGENTFIX_EVENT images game=") for ln in lines),
           "image_errors": sum(ln.startswith("AGENTFIX_EVENT images_error") for ln in lines),
           "reentries": sum(ln.startswith("AGENTFIX_EVENT reentry ") for ln in lines),
           "noop_lines": sum(ln.startswith("AGENTFIX_EVENT noop game=") for ln in lines),
           "noop_games": len(games_of("AGENTFIX_EVENT noop game=")),
           "noop_errors": sum(ln.startswith("AGENTFIX_EVENT noop_error") for ln in lines),
           "idle_notes": sum(ln.startswith("AGENTFIX_EVENT idle game=") for ln in lines),
           "idle_games": len(games_of("AGENTFIX_EVENT idle game=")),
           "trim_events": [_kv(ln) for ln in lines if ln.startswith("AGENTFIX_EVENT trim ")],
           "chat_n": len(chat), "turn_n": len(turns), "finish": finish,
           "ptok": num(chat, "ptok"), "ctok": num(chat, "ctok"), "chat_dt": num(chat, "dt"),
           "turn_dt": num(turns, "dt"), "turn_chat": num(turns, "chat"), "turn_tool": num(turns, "tool")}
    return out


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def summarize(run: Path) -> dict:
    return {"serving": serving(run), "games": games(run), "steps": steps(run), "stdout": stdout_events(run),
            "code": tool_code(run)}


def show(name: str, s: dict) -> None:
    sv, g, sp = s["serving"], s["games"], s["steps"]
    rows = g["rows"].values()
    print(f"== {name}")
    if sv.get("samples"):
        print(f"  serving  kv={sv['kv_tokens']:,} tokens ({sv['kv_dtype']}, block {sv['block']})  running {sv['running']:.2f} / "
              f"waiting {sv['waiting']:.1f}  kv {sv['kv_pct']:.0f}%  gen {sv['gen_tok_s']:.0f} tok/s  prefill "
              f"{sv['prefill_tok_s']:.0f} tok/s  MTP {sv['mtp_acceptance'] or float('nan'):.2f}  watchdog restarts {sv['watchdog_restarts']}")
        print(f"           generated {sv['gen_tokens'] / 1e6:.2f}M tokens, prefilled {sv['prefill_tokens'] / 1e6:.1f}M")
    print(f"  games    levels {sum(r['levels'] for r in rows)} (beyond each game's first: "
          f"{sum(max(0, r['levels'] - 1) for r in rows)})  non-zero {sum(r['score'] > 0 for r in rows)}/{len(g['rows'])}  "
          f"actions {sum(r['actions'] for r in rows)}  overall {g['overall']:.2f}  states "
          f"{sorted({r['state'] for r in rows})}")
    spg = list(sp["steps_per_game"].values())
    within16 = sum(1 for x in sp["done"] if x <= 16)
    print(f"  steps    per game p50 {q(spg, .5)} max {max(spg) if spg else 0}  | clears within 16 steps "
          f"{within16}/{len(sp['done'])}  | stuck tails past 16: {sum(1 for x in sp['tails'] if x > 16)}/{len(sp['tails'])}  "
          f"| yielded turns {100 * sp['yield_share']:.0f}%")
    tc = s["code"]
    if tc["calls"]:
        print(f"  writing  tool code {100 * tc['code_share']:.1f}% of what the model wrote ({tc['calls']} sampled calls, "
              f"{tc['code'] / tc['calls']:.0f} chars each) | F28 helpers in {100 * tc['helper_share']:.0f}% of calls "
              f"{tc['by_helper'] or ''} on {len(tc['helper_games'])} games")
    so = s["stdout"]
    if sp["refreshes"] or so.get("refresh_events"):
        print(f"  refresh  prompts carrying the note {len(sp['refreshes'])} on {len({r[0] for r in sp['refreshes']})} games; "
              f"refreshed levels later cleared {sp['refresh_levels_cleared_after']}; events {so.get('refresh_events')}, "
              f"errors {so.get('refresh_errors')}")
    if so.get("memory_carries") or so.get("chrono_sheets"):
        print(f"  levers   memory carries {so.get('memory_carries')} on {so.get('memory_games')} games "
              f"(errors {so.get('memory_errors')}) | chrono sheets {so.get('chrono_sheets')} "
              f"({so.get('chrono_multi')} multi-action, errors {so.get('chrono_errors')})")
    if so.get("stall_naps") or so.get("image_dedupes") or so.get("reentries"):
        print(f"  levers   throttle naps {so.get('stall_naps')} on {so.get('stall_games')} games "
              f"({so.get('stall_sleep_s', 0) / 60:.0f} min slept) | duplicate boards dropped on {so.get('image_dedupes')} "
              f"requests (errors {so.get('image_errors')}) | re-entries slimmed {so.get('reentries')} "
              f"of {so.get('turn_n')} analyze calls")
    if so.get("chat_n"):
        p, c, d = so["ptok"], so["ctok"], so["chat_dt"]
        print(f"  requests {so['chat_n']} in {so['turn_n']} analyze calls | prompt tokens p50 {q(p, .5):.0f} p90 {q(p, .9):.0f} "
              f"max {max(p):.0f} | reply tokens p50 {q(c, .5):.0f} p90 {q(c, .9):.0f} max {max(c):.0f} | finish {so['finish']}")
        td, tc, tt = so["turn_dt"], so["turn_chat"], so["turn_tool"]
        print(f"           request wall p50 {q(d, .5):.0f}s p90 {q(d, .9):.0f}s | analyze call p50 {q(td, .5):.0f}s p90 {q(td, .9):.0f}s "
              f"| time in model {100 * sum(tc) / max(1e-9, sum(td)):.0f}%, in sandbox {100 * sum(tt) / max(1e-9, sum(td)):.0f}%")
        if so["trim_events"]:
            dropped = [float(t.get("dropped", 0)) for t in so["trim_events"]]
            print(f"  trimming {len(so['trim_events'])} requests trimmed history, messages dropped p50 {q(dropped, .5):.0f} "
                  f"max {max(dropped):.0f}")


def gates(arm: str, s: dict, bases: list[dict]) -> bool:
    sv, rows = s["serving"], s["games"]["rows"].values()
    base_gen = st.mean(b["serving"]["gen_tokens"] for b in bases) if bases else 1.84e6
    levels = sum(r["levels"] for r in rows)
    # health: the run is readable at all (the kv-fp8 lever that used to be gated here is gone -- this
    # model's QSA attention refuses an fp8 KV cache at init, sheetu12b-kvfp8 v1)
    checks = [
        ("KV dtype is bf16 (auto), as upstream", sv.get("kv_dtype") == "auto" and sv.get("kv_tokens") == UPSTREAM_KV_TOKENS,
         f"{sv.get('kv_dtype')} {sv.get('kv_tokens')}"),
        ("generated tokens within 15% of baseline", abs(sv.get("gen_tokens", 0) - base_gen) <= 0.15 * base_gen,
         f"{sv.get('gen_tokens', 0) / 1e6:.2f}M vs {base_gen / 1e6:.2f}M"),
        ("0 watchdog restarts", sv.get("watchdog_restarts", 1) == 0, f"{sv.get('watchdog_restarts')}"),
        ("0 crashed, all 25 finalized", len(rows) == 25 and all(r["state"] in TERMINAL for r in rows),
         f"{sorted({r['state'] for r in rows})}"),
    ]
    so = s["stdout"]
    beyond = sum(max(0, r["levels"] - 1) for r in rows)
    base_levels = [sum(r["levels"] for r in b["games"]["rows"].values()) for b in bases]
    base_beyond = [sum(max(0, r["levels"] - 1) for r in b["games"]["rows"].values()) for b in bases]
    timed = [b["stdout"] for b in bases if b["stdout"].get("chat_n")]
    checks.append(("stdout.log present with timing lines", bool(so.get("chat_n")), f"{so.get('chat_n')} requests"))
    if arm == "refresh":
        # counted from the events (the note in a game's prompt), not from stdout tags: v1's tags all read
        # "artifacts" because every game's state file sits in that one dir
        fired_games = len({r[0] for r in s["steps"]["refreshes"]})
        checks += [("refresh fired on >= 5 games", fired_games >= 5, f"{fired_games}"),
                   ("0 refresh module errors", so.get("refresh_errors", 1) == 0, f"{so.get('refresh_errors')}")]
    if arm == "memory":
        checks += [("action model carried on >= 5 games", (so.get("memory_games") or 0) >= 5,
                    f"{so.get('memory_carries')} carries on {so.get('memory_games')} games"),
                   ("0 memory module errors", so.get("memory_errors", 1) == 0, f"{so.get('memory_errors')}")]
    if arm == "chrono":
        checks += [("chronological sheets sent, some multi-action", (so.get("chrono_multi") or 0) >= 10,
                    f"{so.get('chrono_sheets')} sheets, {so.get('chrono_multi')} multi-action"),
                   ("0 chrono module errors", so.get("chrono_errors", 1) == 0, f"{so.get('chrono_errors')}")]
    if arm == "img1" and timed:
        ref = st.mean(q(t["ptok"], .5) for t in timed)
        checks.append(("prompt tokens p50 >= 400 below the timed baseline (one 768 px image)",
                       q(so.get("ptok", []), .5) <= ref - 400, f"{q(so.get('ptok', []), .5):.0f} vs {ref:.0f}"))
    stack = {"stack": ("throttle", "images", "reentry", "chrono"),
             "stack-mem": ("throttle", "images", "reentry", "chrono", "memory"),
             "stack-lite": ("throttle", "images", "chrono")}.get(arm, ())
    if "throttle" in stack:
        checks.append(("throttle napped stuck games on >= 5 games", (so.get("stall_games") or 0) >= 5,
                       f"{so.get('stall_naps')} naps on {so.get('stall_games')} games"))
    if "images" in stack:
        checks.append(("duplicate boards dropped, 0 errors", (so.get("image_dedupes") or 0) > 0 and so.get("image_errors", 1) == 0,
                       f"{so.get('image_dedupes')} requests, errors {so.get('image_errors')}"))
    if "reentry" in stack:
        share = (so.get("reentries") or 0) / max(1, so.get("turn_n") or 1)
        checks.append(("re-entries slimmed on 20-60% of analyze calls (yield share was 44%)", 0.2 <= share <= 0.6,
                       f"{100 * share:.0f}%"))
    if "chrono" in stack:
        checks.append(("chronological sheets, >= 10 multi-action, 0 errors",
                       (so.get("chrono_multi") or 0) >= 10 and so.get("chrono_errors", 1) == 0,
                       f"{so.get('chrono_sheets')} sheets, {so.get('chrono_multi')} multi-action, errors {so.get('chrono_errors')}"))
    if "memory" in stack:
        checks.append(("memory carried on >= 5 games, 0 errors",
                       (so.get("memory_games") or 0) >= 5 and so.get("memory_errors", 1) == 0,
                       f"{so.get('memory_carries')} carries on {so.get('memory_games')} games"))
    if arm == "mem-noop":
        checks.append(("no-op lines sent on >= 5 games, 0 errors", (so.get("noop_games") or 0) >= 5 and so.get("noop_errors", 1) == 0,
                       f"{so.get('noop_lines')} lines on {so.get('noop_games')} games, errors {so.get('noop_errors')}"))
    if arm == "mem-idle":
        checks.append(("idle notes sent on >= 5 games", (so.get("idle_games") or 0) >= 5,
                       f"{so.get('idle_notes')} notes on {so.get('idle_games')} games"))
    if arm == "mem-tools":                          # pre-registered 2026-09-28 (run archive README, Phase 4)
        tc = s["code"]
        checks.append(("F28 helpers used in >= 10% of tool calls on >= 5 games",
                       tc["helper_share"] >= 0.10 and len(tc["helper_games"]) >= 5,
                       f"{100 * tc['helper_share']:.0f}% of {tc['calls']} calls on {len(tc['helper_games'])} games {tc['by_helper']}"))
    if "memory" in {"mem-noop": ("memory",), "mem-idle": ("memory",), "mem-tools": ("memory",)}.get(arm, ()):
        checks.append(("memory carried on >= 5 games, 0 errors", (so.get("memory_games") or 0) >= 5 and so.get("memory_errors", 1) == 0,
                       f"{so.get('memory_carries')} carries on {so.get('memory_games')} games"))
    if arm == "seqs8":
        base_running = st.mean(b["serving"]["running"] for b in bases) if bases else 3.2
        checks.append(("running unchanged (max_num_seqs never bound at 16)", abs(sv.get("running", 0) - base_running) <= 0.3,
                       f"{sv.get('running', 0):.2f} vs {base_running:.2f}"))
    print(f"\n== gates ({arm})")
    for name, passed, detail in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail}")
    mech = all(p for _, p, _ in checks)
    print(f"  levels {levels}, beyond each game's first {beyond} (baselines {base_levels} / {base_beyond}; per-run sd 3.4 "
          f"measured on 9 family runs -- one run cannot show an effect under ~10 levels)"
          f"  | public-25 {s['games']['overall']:.2f} (target 17; control 10.35)")
    phase3 = arm in ("mem-noop", "mem-idle", "mem-tools")
    if arm == "mem-tools":
        ctl = next((b for b in bases if b["games"].get("name") == "sheet_memory_v1"), None)
        by_game = lambda summ: {gid.split("-")[0]: r["levels"] for gid, r in summ["games"]["rows"].items()}
        mine = by_game(s)
        ref = by_game(ctl) if ctl else {}
        print(f"  F28 target games {', '.join(TOOLS_GAMES)}: levels {sum(mine.get(g, 0) for g in TOOLS_GAMES)}"
              + (f" vs memory v1 {sum(ref.get(g, 0) for g in TOOLS_GAMES)}" if ref else "")
              + f" | tool-code share {100 * s['code']['code_share']:.1f}%"
              + (f" vs {100 * ctl['code']['code_share']:.1f}%" if ctl else ""))
    tl_path = Path(__file__).resolve().parent.parent / "data" / "run_traces" / "target_list.json"
    if tl_path.is_file():
        tl = json.loads(tl_path.read_text(encoding="utf-8"))
        best = tl["best_observed"]
        depth = {gid.split("-")[0]: r["levels"] for gid, r in s["games"]["rows"].items()}
        reliability = sum(min(depth.get(g, 0), b) for g, b in best.items()) / max(1, sum(best.values()))
        won = {}
        for t in tl["targets"]:
            cause = max(t["causes"], key=t["causes"].get) if t["causes"] else "?"
            hit = depth.get(t["game"], 0) >= t["level"]
            w = won.setdefault(cause, [0, 0])
            w[0] += hit
            w[1] += 1
        print(f"  reliability {100 * reliability:.0f}% of the {sum(best.values())} best-observed levels | target rows won by cause: "
              + ", ".join(f"{c} {h}/{n}" for c, (h, n) in sorted(won.items())))
    control = next((b for b in bases if b["games"].get("name") == "sheet_memory_v1"), None)
    if not mech:
        verdict = "NO VERDICT: mechanism or health failed -- the levels are not evidence"
    elif phase3:                                   # pre-registered 2026-09-28 (run archive README, Phase 3)
        ref = 45 if control is None else sum(r["levels"] for r in control["games"]["rows"].values())
        delta = levels - ref
        verdict = (f"KEEP ({delta:+d} levels vs the memory control)" if delta >= 4 else
                   f"REPEAT once before deciding ({delta:+d} vs memory)" if delta >= 1 else
                   f"KILL ({delta:+d} vs memory)")
    elif stack:                                    # pre-registered 2026-09-27 for the Milestone-2 submission
        verdict = ("SUBMIT" if levels >= 50 else
                   "REPEAT once; submit if the two-run mean >= 46" if levels >= 44 else
                   "FALL BACK to stack-lite" if arm != "stack-lite" else "DO NOT SUBMIT: below the control band")
    elif arm == "baseline":
        verdict = "control recorded"
    elif arm == "refresh":                         # its own rule, pre-registered before v1 was pushed
        verdict = "SUBMIT" if levels >= 41 else "KILL F20" if levels < 38 else "REPEAT once before deciding"
    elif arm == "memory" and base_beyond and beyond < min(base_beyond):
        verdict = "KILL F21: levels beyond the first fell below every control (levelmemory_v24's failure mode)"
    elif levels >= max(base_levels or [41]):
        verdict = "SUBMIT (at or above every control)"
    elif levels < min(base_levels or [41]) - 3:
        verdict = "KILL (more than 3 levels below every control)"
    else:
        verdict = "INSIDE THE NOISE BAND -- one repeat before deciding"
    print(f"  verdict: {verdict}")
    return mech


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("baselines", nargs="*")
    ap.add_argument("--arm", choices=["baseline", "refresh", "memory", "chrono", "img1", "seqs8",
                                      "stack", "stack-mem", "stack-lite", "mem-noop", "mem-idle", "mem-tools"])
    args = ap.parse_args()
    run = summarize(Path(args.run))
    bases = [summarize(Path(b)) for b in args.baselines]
    for b, s in zip(args.baselines, bases):
        show(Path(b).name, s)
    show(Path(args.run).name, run)
    if args.arm:
        gates(args.arm, run, bases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
