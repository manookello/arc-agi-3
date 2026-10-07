"""Render a logged harness request into the exact token sequence the server prefilled.

The contract a fine-tune depends on: train on what the model sees at play time, token for token. This module
renders the logged OpenAI-style request (messages, tools, chat_template_kwargs) with the checkpoint's own
`chat_template.jinja`, the way SGLang does before tokenizing:

  * tool-call `arguments` arrive as JSON strings and are parsed to dicts (the template iterates `|items`);
  * every image becomes one `<|image_pad|>` in the text, which the processor expands to
    (h/16)*(w/16)/4 tokens -- 400 for the harness's 640x640 boards.

Pure stdlib + jinja2 + tokenizers, so it runs on the PC (no torch / transformers import) and inside the
training venv alike. `check` compares rendered counts against the `usage.prompt_tokens` SGLang logged.

    python kaggle_train_probe/render.py data/run_traces/<run>/<game>_p0_requests.jsonl
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import jinja2
import jinja2.ext

TOKENIZER_DIR = Path(__file__).resolve().parents[1] / "data" / "flashnext_tokenizer"
IMAGE_PAD = "<|image_pad|>"
PATCH, MERGE = 16, 2


def _raise(message):
    raise jinja2.exceptions.TemplateError(message)


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # transformers' chat-template `tojson` (not jinja's HTML-escaping default)
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def load_template(tokenizer_dir: Path = TOKENIZER_DIR) -> jinja2.Template:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    return env.from_string((tokenizer_dir / "chat_template.jinja").read_text(encoding="utf-8"))


def normalize(messages: list[dict]) -> list[dict]:
    """What the server does before templating: tool-call arguments become dicts."""
    out = copy.deepcopy(messages)
    for m in out:
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"])
                except json.JSONDecodeError:
                    pass
    return out


def sglang_tools(tools: list[dict] | None) -> list[dict] | None:
    """The tool list exactly as SGLang hands it to the template: `[Tool.model_dump() ...]`.

    Pennyroyal's protocol.py: `Function(description, name, parameters, strict=False, defer_loading)` drops
    `defer_loading` when None, but `Tool(type, function, defer_loading)` keeps it -- so every tool renders with
    `"strict": false` inside and `"defer_loading": null` outside, in that field order. Rendering the raw
    request tools instead comes out 11 tokens short on every request (checked against 34 logged requests).
    """
    if not tools:
        return tools
    out = []
    for tool in tools:
        fn = tool.get("function") or {}
        dumped = {"description": fn.get("description"), "name": fn.get("name"),
                  "parameters": fn.get("parameters"), "strict": bool(fn.get("strict", False))}
        if fn.get("defer_loading") is not None:
            dumped["defer_loading"] = fn["defer_loading"]
        out.append({"type": tool.get("type", "function"), "function": dumped,
                    "defer_loading": tool.get("defer_loading")})
    return out


def render(request: dict, template: jinja2.Template, add_generation_prompt: bool = True) -> str:
    kwargs = dict(request.get("chat_template_kwargs") or {})
    return template.render(messages=normalize(request["messages"]), tools=sglang_tools(request.get("tools")),
                           add_generation_prompt=add_generation_prompt, **kwargs)


def image_tokens(width: int = 640, height: int = 640) -> int:
    return (height // PATCH) * (width // PATCH) // (MERGE * MERGE)


def count_tokens(text: str, tokenizer, per_image: int = image_tokens()) -> tuple[int, int]:
    """(prompt tokens with each image expanded, number of images)."""
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    pad = tokenizer.token_to_id(IMAGE_PAD)
    images = sum(1 for i in ids if i == pad)
    return len(ids) + images * (per_image - 1), images


def check(path: Path, limit: int = 10**9) -> dict:
    """Pair each logged request with the next response event; compare rendered vs served prompt tokens."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    template = load_template()
    rows, pending = [], None
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            event = json.loads(line)
            if event.get("event") == "request":
                pending = event
            elif event.get("event") == "response" and pending is not None:
                served = (event.get("usage") or {}).get("prompt_tokens")
                n, images = count_tokens(render(pending, template), tok)
                rows.append({"served": served, "rendered": n, "images": images, "diff": None if served is None else n - served})
                pending = None
                if len(rows) >= limit:
                    break
    exact = sum(r["diff"] == 0 for r in rows)
    return {"pairs": len(rows), "exact": exact, "diffs": sorted({r["diff"] for r in rows}), "rows": rows}


if __name__ == "__main__":
    result = check(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 10**9)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    for r in result["rows"][:8]:
        print(r)
