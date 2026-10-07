"""Validate the training probe before any GPU time.

    python kaggle_train_probe/_local_validate.py

What can be proven on this PC is proven here; what needs the card is what the probe is for.
  1. the notebook builds, every cell compiles (IPython-transformed), and the inlined sources equal the repo files
  2. kernel-metadata: GPU shape, internet off, Franzen's sources + the wheels dataset + the G0-F states kernel
  3. the wheel set is complete, and holds what the probe relies on (qwen4_exp; auto-round's experts interface and
     the triton backward; peft); unpacking it the way the notebook does yields importable package trees
  4. the rendering contract: render.py reproduces SGLang's logged prompt_tokens exactly on two games
  5. each reference id exists in the G0-F states and renders to the pinned length
  6. ref_capture.py end to end against a stub server, in both log-prob modes (served, and refused -> greedy only)
"""
from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import importlib.util  # noqa: E402

import pick_refs  # noqa: E402
import render  # noqa: E402

# Both this folder and kaggle_submission_franzen/ have a build_notebook.py, and ours imports Franzen's by that
# name; load ours under its own name so the import inside it resolves to Franzen's.
_spec = importlib.util.spec_from_file_location("train_probe_build", HERE / "build_notebook.py")
bn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bn)

STATES = REPO / "data/g0f/kaggle_states/states.jsonl"
LOGS = REPO / "data/run_traces/franzen_solvedmem_truth_sched_rerun_v2"
SCRATCH = HERE / "_validate_scratch"
failures: list[str] = []


def check(ok: bool, label: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + label)
    if not ok:
        failures.append(label)


def cells_and_meta():
    nb, meta = bn.build()
    from IPython.core.inputtransformer2 import TransformerManager

    tm = TransformerManager()
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        compile(tm.transform_cell("".join(cell["source"])), f"cell {i}", "exec")
    return nb, meta


def main() -> int:
    print("1. build + compile")
    nb, meta = cells_and_meta()
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    check(any("ref_capture.py" in c for c in code) and any("train_probe.py" in c for c in code), "probe cells present")
    const = next(c for c in code if c.startswith("PROBE_SOURCES = "))
    inlined = json.loads(const.split("\n", 1)[0][len("PROBE_SOURCES = "):])
    for name in ("render.py", "ref_capture.py", "train_probe.py"):
        check(inlined.get(name) == (HERE / name).read_text(encoding="utf-8"), f"inlined {name} == repo")
        compile(inlined[name], name, "exec")
    tp = inlined["train_probe.py"]
    check('device_map="auto"' not in tp and "device_map=None" in tp and '_parameters.pop("weight")' in tp,
          "v1 fix: load to host, then place by hand (n-gram table stays in host RAM)")
    check('ar_convert.infer_target_device = lambda device_map=None: "cuda"' in tp
          and tp.index("ar_convert.infer_target_device") < tp.index(".from_pretrained(")
          and "except (Exception, SystemExit)" in tp,
          "v2 fix: auto-round told the target is cuda before loading; its exit(-1) is caught per backend")
    on_disk = json.loads((HERE / "kernel-metadata.json").read_text()) if (HERE / "kernel-metadata.json").exists() else None
    check(on_disk == meta, "kernel-metadata.json is the current build (rerun build_notebook.py if not)")
    built = json.loads((HERE / "notebook.ipynb").read_text(encoding="utf-8")) if (HERE / "notebook.ipynb").exists() else None
    check(built is not None and built["cells"] == nb["cells"], "notebook.ipynb is the current build")

    print("2. metadata")
    check(meta["id"] == "nancyadhiambo/arc3-train-probe", f"id {meta['id']}")
    check(meta.get("enable_gpu") is True and meta.get("enable_internet") is False, "GPU on, internet off")
    check(meta.get("machine_shape") == "NvidiaRtxPro6000", f"machine {meta.get('machine_shape')}")
    check(bn.WHEELS_DATASET in meta["dataset_sources"], "wheels dataset attached")
    check({"dfranzen/pennyroyal-v253", "dfranzen/taaf-kaggle-source-bundle-copy"} <= set(meta["dataset_sources"]),
          "Franzen's datasets attached")
    check(any("intel-qwen3.8-flash-next-w4a16-autoround" in m for m in meta.get("model_sources", [])), "Intel model attached")
    check(meta.get("kernel_sources") == [bn.STATES_KERNEL], "G0-F states kernel attached")
    check(meta.get("competition_sources") == ["arc-prize-2026-arc-agi-3"], "competition source (unlocks the card)")

    print("3. wheels")
    wheels = sorted(p.name for p in bn.WHEELS_DIR.glob("*.whl"))
    for prefix in bn.REQUIRED_WHEELS:
        check(any(w.startswith(prefix) for w in wheels), f"wheel {prefix}*")
    site = SCRATCH / "train-site"
    shutil.rmtree(site, ignore_errors=True)
    site.mkdir(parents=True)
    for whl in bn.WHEELS_DIR.glob("*.whl"):
        with zipfile.ZipFile(whl) as zf:
            zf.extractall(site)
    for rel in ("transformers/models/qwen4_exp/modeling_qwen4_exp.py", "transformers/quantizers/quantizer_auto_round.py",
                "auto_round/modeling/fused_moe/moe_experts_interface.py", "auto_round_extension/triton/triton_utils/dequant.py",
                "peft/tuners/lora/layer.py", "accelerate/__init__.py", "tokenizers/__init__.py", "cpuinfo/__init__.py",
                "fla/ops/gated_delta_rule/__init__.py"):
        check((site / rel).is_file(), f"unpacked {rel}")
    dq = (site / "auto_round_extension/triton/triton_utils_zp/dequant.py").read_text(encoding="utf-8")
    check("def backward" in dq and "transpose=True" in dq, "auto-round tritonv2_zp QuantLinear has a backward (grad_input)")
    backend_py = (site / "auto_round/inference/backend.py").read_text(encoding="utf-8")
    check('GPTQ_FORMAT = ["auto_round:auto_gptq"]' in backend_py and 'BackendInfos["auto_round:tritonv2_zp"]' in backend_py,
          "tritonv2_zp reads the checkpoint's auto_round:auto_gptq packing")
    # v2 died here: device_map=None -> target "cpu" -> tritonv2_zp (cuda/xpu only) skipped -> exit(-1)
    tri = backend_py[backend_py.index('BackendInfos["auto_round:tritonv2_zp"]'):]
    check('device=["cuda", "xpu"]' in tri[:200] and "exit(-1)" in backend_py,
          "tritonv2_zp is CUDA/XPU-only, and a missing backend library is exit(-1)")
    conv = (site / "auto_round/inference/convert_model.py").read_text(encoding="utf-8")
    quant = (site / "transformers/quantizers/quantizer_auto_round.py").read_text(encoding="utf-8")
    check('if device_map is None:\n        return "cpu"' in conv
          and "        from auto_round.inference.convert_model import convert_hf_model, infer_target_device" in quant,
          "infer_target_device maps None to cpu and is imported at call time (so the module patch takes effect)")
    cfg = json.loads((render.TOKENIZER_DIR / "config.json").read_text(encoding="utf-8"))
    check((cfg.get("quantization_config") or {}).get("packing_format") == "auto_round:auto_gptq",
          "checkpoint packing is auto_round:auto_gptq")
    model_py = (site / "transformers/models/qwen4_exp/modeling_qwen4_exp.py").read_text(encoding="utf-8")
    check("_no_placement_params" in model_py and "supports_gradient_checkpointing = True" in model_py,
          "qwen4_exp keeps the n-gram table off-GPU and supports gradient checkpointing")
    shutil.rmtree(site, ignore_errors=True)

    print("4. rendering contract against SGLang's logged prompt_tokens")
    for game in ("wa30-ee6fef47", "sp80-589a99af"):
        path = LOGS / f"{game}_p0_requests.jsonl"
        if path.exists():
            res = render.check(path)
            check(res["pairs"] > 0 and res["exact"] == res["pairs"], f"{game}: {res['exact']}/{res['pairs']} exact")
        else:
            print(f"  skip  {game} (no local log)")

    print("5. reference states")
    lengths = pick_refs.lengths(STATES)
    for sid, want in bn.REF_IDS.items():
        check(lengths.get(sid) == want, f"{sid[-45:]}: {lengths.get(sid)} tokens (pinned {want})")

    print("6. ref_capture.py against a stub server")
    for refuse in (False, True):
        out = run_stub_capture(refuse)
        modes = {r.get("logprob_mode") for r in out}
        check(len(out) == len(bn.REF_IDS), f"refuse={refuse}: {len(out)} refs written")
        check(all(r["rendered_prompt_tokens"] == bn.REF_IDS[r["id"]] for r in out), f"refuse={refuse}: rendered lengths")
        check(all(r.get("served_prompt_tokens") == r["rendered_prompt_tokens"] for r in out),
              f"refuse={refuse}: chat-path prompt length recorded")
        check(all(len(r.get("output_ids") or []) == 5 for r in out), f"refuse={refuse}: greedy output ids")
        check(modes == ({"none"} if refuse else {"server"}), f"refuse={refuse}: logprob mode {modes}")
        check(refuse or all(len(r.get("output_logprobs") or []) == 5 for r in out), f"refuse={refuse}: log-probs")

    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"\n{'PASS' if not failures else 'FAIL'}: {len(failures)} failure(s)")
    for f in failures:
        print("  -", f)
    return 0 if not failures else 1


def run_stub_capture(refuse_logprobs: bool) -> list[dict]:
    """Serve /v1/models, /v1/chat/completions and /generate like SGLang; run ref_capture.py against it."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(render.TOKENIZER_DIR / "tokenizer.json"))
    template = render.load_template()

    class Stub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, {"data": [{"id": "flashnext"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/chat/completions":
                n = render.count_tokens(render.render(body, template), tok)[0]
                self.reply(200, {"choices": [{"message": {"content": ""}}], "usage": {"prompt_tokens": n}})
            elif self.path == "/generate":
                if body.get("return_logprob") and refuse_logprobs:
                    self.reply(400, {"error": "logprob not supported with speculative decoding"})
                    return
                ids = [101, 102, 103, 104, 105]
                meta = {"prompt_tokens": 1}
                if body.get("return_logprob"):
                    meta["output_token_logprobs"] = [[-0.1 * i, t, None] for i, t in enumerate(ids)]
                self.reply(200, {"text": "x", "output_ids": ids, "meta_info": meta})
            else:
                self.reply(404, {})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    states_root = Path(tempfile.mkdtemp(dir=SCRATCH))
    wanted = set(bn.REF_IDS)
    with STATES.open(encoding="utf-8") as src, (states_root / "states.jsonl").open("w", encoding="utf-8") as dst:
        for line in src:
            if json.loads(line)["id"] in wanted:
                dst.write(line)
    out = states_root / "refs.json"
    env = dict(os.environ, PROBE_DIR=str(HERE), PROBE_REFS=str(out), MODEL_DIR=str(render.TOKENIZER_DIR),
               PROBE_REF_IDS=json.dumps(list(bn.REF_IDS)), SERVER_ROOT=f"http://127.0.0.1:{server.server_address[1]}",
               SERVED_MODEL_NAME="flashnext", PROBE_STATES_ROOT=str(states_root), PROBE_GEN_TOKENS="5")
    run = subprocess.run([sys.executable, str(HERE / "ref_capture.py")], env=env, text=True, capture_output=True)
    server.shutdown()
    if run.returncode:
        print(run.stdout[-2000:], run.stderr[-3000:])
        return []
    return json.loads(out.read_text())


if __name__ == "__main__":
    raise SystemExit(main())
