"""Capture SGLang's own view of a few real harness requests, before SGLang is stopped for training.

For each chosen G0-F state (a real logged request of the `solvedmem-truth-sched` arm):
  1. the harness path: /v1/chat/completions with the logged messages/tools/kwargs and max_tokens=1, giving the
     prompt length SGLang counts;
  2. our rendering (render.py: the checkpoint's template + SGLang's tool serialization), counted the same way;
  3. native /generate on that rendered text plus the images, greedy, with per-token log-probs when the server
     returns them -- the reference the HF forward must reproduce.

Environment: MODEL_DIR, PROBE_REFS (output json), PROBE_REF_IDS (json list of state ids), SERVER_ROOT
(http://127.0.0.1:PORT), SERVED_MODEL_NAME, PROBE_DIR (where render.py was written).
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, os.environ["PROBE_DIR"])
import render  # noqa: E402

ROOT = os.environ["SERVER_ROOT"].rstrip("/")
MODEL = os.environ["SERVED_MODEL_NAME"]
MODEL_DIR = Path(os.environ["MODEL_DIR"])
REF_IDS = json.loads(os.environ["PROBE_REF_IDS"])
OUT = Path(os.environ["PROBE_REFS"])
GEN_TOKENS = int(os.environ.get("PROBE_GEN_TOKENS", "128"))


def post(path, payload, timeout=900):
    request = urllib.request.Request(ROOT + path, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def wait_ready(limit_s=1800):
    deadline = time.time() + limit_s
    while True:
        try:
            urllib.request.urlopen(f"{ROOT}/v1/models", timeout=10).read()
            return
        except Exception as exc:
            if time.time() > deadline:
                raise RuntimeError(f"server not ready: {exc}")
            time.sleep(10)


def images_of(request):
    return [p["image_url"]["url"] for m in request["messages"] if isinstance(m.get("content"), list)
            for p in m["content"] if p.get("type") == "image_url"]


def main():
    from tokenizers import Tokenizer

    wait_ready()
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    template = render.load_template(MODEL_DIR)
    wanted = set(REF_IDS)
    states = {}
    for path in Path(os.environ.get("PROBE_STATES_ROOT", "/kaggle/input")).rglob("states.jsonl"):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                state = json.loads(line)
                if state["id"] in wanted:
                    states[state["id"]] = state
    missing = wanted - set(states)
    if missing:
        raise SystemExit(f"ref_capture: states missing {sorted(missing)}")

    refs = []
    for sid in REF_IDS:
        request = states[sid]["request"]
        rec = {"id": sid}
        text = render.render(request, template)
        rec["text"], rec["images"] = text, images_of(request)
        rec["rendered_prompt_tokens"], _ = render.count_tokens(text, tok)
        try:
            chat = post("/v1/chat/completions", {
                "model": MODEL, "messages": request["messages"], "tools": request["tools"], "tool_choice": "auto",
                "chat_template_kwargs": request.get("chat_template_kwargs") or {}, "max_tokens": 1,
                "temperature": 0})
            rec["served_prompt_tokens"] = (chat.get("usage") or {}).get("prompt_tokens")
        except Exception as exc:
            rec["chat_error"] = repr(exc)[:300]
        payload = {"text": text, "image_data": rec["images"],
                   "sampling_params": {"temperature": 0, "max_new_tokens": GEN_TOKENS, "skip_special_tokens": False},
                   "return_logprob": True, "logprob_start_len": -1, "top_logprobs_num": 1}
        try:
            gen = post("/generate", payload)
            rec["logprob_mode"] = "server"
        except urllib.error.HTTPError as exc:
            # speculative decoding may refuse log-probs: keep the greedy tokens, compare by argmax only
            rec["logprob_refused"] = f"{exc.code}: {exc.read()[:300]!r}"
            payload.pop("return_logprob"), payload.pop("logprob_start_len"), payload.pop("top_logprobs_num")
            gen = post("/generate", payload)
            rec["logprob_mode"] = "none"
        gen = gen[0] if isinstance(gen, list) else gen
        meta = gen.get("meta_info") or {}
        rec["generate_prompt_tokens"] = meta.get("prompt_tokens")
        pairs = meta.get("output_token_logprobs") or []
        if pairs:
            rec["output_ids"] = [int(p[1]) for p in pairs]
            rec["output_logprobs"] = [float(p[0]) for p in pairs]
        elif gen.get("output_ids"):
            rec["output_ids"] = [int(i) for i in gen["output_ids"]]
        else:
            rec["output_ids"] = tok.encode(gen.get("text") or "", add_special_tokens=False).ids
            rec["logprob_mode"] = "retokenized"
        rec["output_text"] = (gen.get("text") or "")[:400]
        refs.append(rec)
        print(json.dumps({k: rec.get(k) for k in ("id", "rendered_prompt_tokens", "served_prompt_tokens",
                                                   "generate_prompt_tokens", "logprob_mode")}), flush=True)
    OUT.write_text(json.dumps(refs))


if __name__ == "__main__":
    main()
