"""CPU test of `sft_train_lib.run_training`'s control flow, with stand-in model, loss and encoder.

Run: `python kaggle_sft_pilot/_test_run_training.py` (needs torch; no GPU, no transformers, no peft).

The full SFT run spends 5-6 GPU-hours inside this loop. Its arithmetic -- accumulation windows, the
partial last window, skipped and OOM samples, the deadline and max-update stops, the warmup/cosine
schedule, eval cadence, checkpoint saves, token-weighted evaluation -- does not need a model to be
wrong, so it is checked here, where a bug costs seconds.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import sft_train_lib as lib  # noqa: E402

ok = fail = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    ok, fail = (ok + 1, fail) if cond else (ok, fail + 1)


class FakeWrapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(3))
        self.frozen = nn.Parameter(torch.ones(3), requires_grad=False)
        self.saved: list[str] = []

    def save_pretrained(self, path: str) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "adapter_model.safetensors").write_bytes(b"x")
        self.saved.append(target.name)


def samples(n: int) -> list[dict]:
    return [{"id": f"s{i}"} for i in range(n)]


def encoder(skip=()):
    def encode(sample):
        if sample["id"] in skip:
            return None
        return {"id": sample["id"], "n_tokens": 100, "n_target_tokens": 10}
    return encode


def loss_fn(model: FakeWrapped, oom=(), k_by_id=None):
    def target_loss(encoded):
        if encoded["id"] in oom:
            raise torch.cuda.OutOfMemoryError("fake OOM")
        k = (k_by_id or {}).get(encoded["id"], 10)
        return (model.w ** 2).sum() * (1.0 + int(encoded["id"][1:]) * 0.01), k
    return target_loss


def run(model, n, *, grad_accum, eval_every=0, skip=(), oom=(), deadline=None, max_updates=None, warmup=1):
    with tempfile.TemporaryDirectory() as tmp:
        result = lib.run_training(model, loss_fn(model, oom), samples(n), encoder(skip), samples(2),
                                  out_dir=Path(tmp), lr=0.1, grad_accum=grad_accum, warmup_updates=warmup,
                                  eval_every_updates=eval_every,
                                  deadline=deadline if deadline is not None else time.time() + 60,
                                  max_updates=max_updates, save_checkpoints=True)
        files = sorted(p.parent.name for p in Path(tmp).rglob("adapter_model.safetensors"))
    return result, files


print("=== accumulation, partial last window, eval cadence, checkpoints")
m = FakeWrapped()
before = m.w.detach().clone()
r, files = run(m, 10, grad_accum=4, eval_every=1)
check("10 samples at accum 4 -> 3 updates (2 full windows + the partial last one)", r["updates"] == 3, str(r["updates"]))
check("every sample trained", r["summary"]["trained_samples"] == 10)
check("an eval after every update", [e["update"] for e in r["evals"]] == [1, 2, 3], str([e["update"] for e in r["evals"]]))
check("a checkpoint per eval, named by update", files == ["update_00001", "update_00002", "update_00003"], str(files))
check("trainable weights moved, frozen ones did not",
      not torch.equal(m.w.detach(), before) and torch.equal(m.frozen.detach(), torch.ones(3)))
check("stop reason is a complete epoch", r["stop_reason"] == "epoch complete")

print("\n=== skipped and OOM samples")
r, _ = run(FakeWrapped(), 10, grad_accum=4, skip={"s3"})
check("a sample that fails to encode is skipped, not trained", r["summary"]["skipped"] == 1 and r["summary"]["trained_samples"] == 9)
check("9 trained at accum 4 -> 3 updates", r["updates"] == 3, str(r["updates"]))
r, _ = run(FakeWrapped(), 10, grad_accum=4, oom={"s1"})
check("an OOM is counted and its window dropped", r["summary"]["ooms"] == 1)
check("after the OOM, s2..s5 and s6..s9 form two full windows -> 2 updates", r["updates"] == 2, str(r["updates"]))

print("\n=== stops")
r, files = run(FakeWrapped(), 10, grad_accum=4, eval_every=1, deadline=time.time() - 1)
check("a passed deadline trains nothing and says why", r["stop_reason"] == "time budget" and r["updates"] == 0 and not files)
r, _ = run(FakeWrapped(), 20, grad_accum=2, max_updates=2)
check("max_updates stops the loop at 2 updates", r["stop_reason"] == "max updates" and r["updates"] == 2, f"{r['stop_reason']} {r['updates']}")
check("the rehearsal shape (4 samples, accum 2, max 2) trains exactly 4 samples",
      run(FakeWrapped(), 4, grad_accum=2, eval_every=1, max_updates=2)[0]["summary"]["trained_samples"] == 4)

print("\n=== v3 per-sample loss weighting")
# Read the gradient with a tensor hook rather than model.w.grad: run_training always closes with a
# partial-window update, which zeroes .grad, and AdamW's first step is scale-invariant so the
# parameter delta cannot see the weight either. The hook fires during backward, before both.


def grad_for(weight_map: dict) -> torch.Tensor:
    model = FakeWrapped()
    captured: list[torch.Tensor] = []
    model.w.register_hook(lambda g: captured.append(g.detach().clone()))

    def encode(sample):
        encoded = {"id": sample["id"], "n_tokens": 100, "n_target_tokens": 10}
        if sample["id"] in weight_map:
            encoded["weight"] = weight_map[sample["id"]]
        return encoded

    with tempfile.TemporaryDirectory() as tmp:
        lib.run_training(model, loss_fn(model), samples(1), encode, samples(2),
                         out_dir=Path(tmp), lr=0.1, grad_accum=4, warmup_updates=1,
                         eval_every_updates=0, deadline=time.time() + 60,
                         max_updates=None, save_checkpoints=False)
    return captured[0]


g_missing, g_one = grad_for({}), grad_for({"s0": 1.0})
g_half, g_zero = grad_for({"s0": 0.5}), grad_for({"s0": 0.0})
check("a sample with no weight key trains as weight 1.0 (v1/v2 corpora unchanged)",
      torch.allclose(g_missing, g_one), f"{g_missing.tolist()} vs {g_one.tolist()}")
check("weight 0.5 halves the gradient", torch.allclose(g_half, g_one * 0.5),
      f"{g_half.tolist()} vs {(g_one * 0.5).tolist()}")
check("weight 0.0 contributes no gradient", torch.allclose(g_zero, torch.zeros_like(g_zero)),
      str(g_zero.tolist()))
check("the weighted gradient is not clipped at this scale (so the test measures the weight)",
      float(g_one.norm()) < 1.0, f"norm {float(g_one.norm()):.3f}")

print("\n=== schedule")
mult = [lib.lr_multiplier(u, 100, 10) for u in range(101)]
check("warmup rises linearly to 1.0", abs(mult[0] - 0.1) < 1e-9 and abs(mult[9] - 1.0) < 1e-9)
check("cosine starts at 1.0 right after warmup", abs(mult[10] - 1.0) < 1e-9)
check("decays to the 0.1 floor by the last update", abs(mult[100] - 0.1) < 1e-9)
check("never increases after warmup", all(b <= a + 1e-12 for a, b in zip(mult[10:], mult[11:])))
r, _ = run(FakeWrapped(), 40, grad_accum=2, warmup=2)
lrs = [s["lr"] for s in r["steps"] if "lr" in s]
check("recorded lr peaks at the base rate and ends lower", abs(max(lrs) - 0.1) < 1e-9 and lrs[-1] < max(lrs), f"max {max(lrs)} last {lrs[-1]}")

print("\n=== evaluation weighting")
m = FakeWrapped()
k_by = {f"s{i}": (i + 1) * 5 for i in range(10)}
out = lib.evaluate(m, loss_fn(m, k_by_id=k_by), samples(10))
losses = [3.0 * (1.0 + i * 0.01) for i in range(10)]
weights = [(i + 1) * 5 for i in range(10)]
expected = round(sum(l * w for l, w in zip(losses, weights)) / sum(weights), 4)
expected8 = round(sum(l * w for l, w in zip(losses[:8], weights[:8])) / sum(weights[:8]), 4)
check("eval loss is target-token weighted", out["eval_loss"] == expected, f"{out['eval_loss']} vs {expected}")
check("first-8 subset matches the pilot's eval size", out["eval_loss_first8"] == expected8, f"{out['eval_loss_first8']} vs {expected8}")
check("evaluate leaves the model in train mode", m.training)

print(f"\n{ok} ok, {fail} failed")
sys.exit(1 if fail else 0)
