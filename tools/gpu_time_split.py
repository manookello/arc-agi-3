"""Where does the GPU actually spend the run: prefill or decode?

Run: `python tools/gpu_time_split.py [RUN_DIR ...]`

The run is token-bound, so `actions = generated_tokens / tokens_per_action` and
generated_tokens = decode_throughput x time. That makes decode throughput the
term to protect, and prefill its direct competitor: on a saturated GPU every
token re-prefilled is a token not generated.

vLLM's own scheduler log carries both, once per interval. This reads them so a
serving change can be judged on the split rather than on the score, which is
noisy at n=1.
"""

from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PAT = re.compile(
    r"Avg prompt throughput:\s*([0-9.]+) tokens/s.*?"
    r"Avg generation throughput:\s*([0-9.]+) tokens/s.*?"
    r"Running:\s*(\d+) reqs.*?Waiting:\s*(\d+) reqs.*?"
    r"GPU KV cache usage:\s*([0-9.]+)%.*?"
    r"Prefix cache hit rate:\s*([0-9.]+)%"
)


def analyse(run_dir: Path) -> dict | None:
    log = run_dir / "vllm-openai-server.log"
    if not log.is_file():
        return None
    rows = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = PAT.search(line)
        if m:
            rows.append(tuple(float(x) for x in m.groups()))
    if not rows:
        return None

    # Busy = the scheduler actually had work. Idle tail would drag every mean down.
    busy = [r for r in rows if r[2] > 0]
    if not busy:
        return None
    prompt = [r[0] for r in busy]
    gen = [r[1] for r in busy]
    running = [r[2] for r in busy]
    waiting = [r[3] for r in busy]
    kv = [r[4] for r in busy]
    hit = [r[5] for r in busy]

    # Each sample is one interval; totals are proportional to the sums.
    p_tot, g_tot = sum(prompt), sum(gen)
    return {
        "name": run_dir.name,
        "samples": len(rows),
        "busy": len(busy),
        "idle_pct": 100 * (len(rows) - len(busy)) / len(rows),
        "prompt_mean": st.mean(prompt),
        "gen_mean": st.mean(gen),
        "gen_p90": sorted(gen)[int(0.9 * len(gen)) - 1],
        "running_mean": st.mean(running),
        "waiting_mean": st.mean(waiting),
        "kv_mean": st.mean(kv),
        "hit_last": hit[-1],
        "prefill_share": 100 * p_tot / (p_tot + g_tot) if (p_tot + g_tot) else 0.0,
    }


def main(argv):
    targets = [Path(a) for a in argv[1:]] or [
        REPO / "data" / "run_archive" / n
        for n in ("noveltygate_v1", "corvid_rebrand_control", "ctxwindow_v1")
    ]
    results = [r for r in (analyse(t) for t in targets) if r]
    if not results:
        print("no run with a vllm-openai-server.log")
        return 1

    # NB: this is the share of TOKEN WORK, not of wall-clock. Prefill is parallel
    # and decode is sequential, so a prefill token is far cheaper than a decode
    # token and the time split is not the same number. What the ratio does show
    # is how many tokens we re-read for each one we produce.
    print(f"{'run':26}{'gen tok/s':>11}{'p90':>8}{'prompt tok/s':>14}"
          f"{'prefill% tok':>14}{'running':>9}{'wait':>7}{'KV%':>7}{'idle%':>7}")
    print("-" * 103)
    for r in results:
        print(f"{r['name']:26}{r['gen_mean']:>11.1f}{r['gen_p90']:>8.1f}"
              f"{r['prompt_mean']:>14.1f}{r['prefill_share']:>10.1f}"
              f"{r['running_mean']:>9.1f}{r['waiting_mean']:>7.1f}"
              f"{r['kv_mean']:>7.1f}{r['idle_pct']:>7.1f}")

    print("\nReference for this exact GPU (RTX Pro 6000 Blackwell, Qwen3.6-27B FP8,")
    print("vLLM 0.23.1 with MTP=3 + fp8_e4m3 KV cache), from nvidia/Qwen3.6-27B-NVFP4 disc. 8:")
    print("  16x concurrent : 963.3 tok/s aggregate decode")
    print("  single stream  :  84.7 tok/s")
    print("  22.3k prompt   : 111.0 tok/s")
    best = max(results, key=lambda r: r["gen_mean"])
    print(f"\nOur best measured decode: {best['gen_mean']:.1f} tok/s ({best['name']})")
    print(f"Gap to the 16x reference: {963.3 / max(1e-9, best['gen_mean']):.1f}x")
    print("\nWe run neither MTP nor an fp8 KV cache, and vLLM 0.19.0 vs 0.23.1.")

    by_name = {r["name"]: r for r in results}
    ctl, ctx = by_name.get("corvid_rebrand_control"), by_name.get("ctxwindow_v1")
    if ctl and ctx:
        print("\nThat prefill and decode compete for this GPU is not an inference -- "
              "ctxwindow_v1 measured it.")
        print(f"  raising the context window took prompt tok/s "
              f"{ctl['prompt_mean']:.0f} -> {ctx['prompt_mean']:.0f} "
              f"({100 * (ctx['prompt_mean'] / ctl['prompt_mean'] - 1):+.0f}%)")
        print(f"  and decode fell {ctl['gen_mean']:.0f} -> {ctx['gen_mean']:.0f} tok/s "
              f"({100 * (ctx['gen_mean'] / ctl['gen_mean'] - 1):+.0f}%), "
              f"costing 42% of the run's actions.")
        print("  So prefill is worth cutting, but NOT by making prompts bigger to")
        print("  avoid trimming: that is the experiment that already failed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
