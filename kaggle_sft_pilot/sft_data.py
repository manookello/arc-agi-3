"""Turn tools/build_sft_dataset.py samples into model inputs: chat template, board images, loss mask.

Shared by the Kaggle pilot (`train_pilot.py`) and the CPU check (`_local_validate.py`), so the mask
the GPU trains on is exactly the mask that was validated locally against the real Qwen3.8 tokenizer.

How a sample becomes tokens:

  1. Messages are converted to what Qwen3.8's chat template expects: `image_board` parts become
     `{"type": "image"}` placeholders (the board is rendered to a PIL image separately), and tool-call
     `arguments` are parsed from their JSON string into a dict -- the template iterates them with
     `arguments|items`, which fails on a string.
  2. The template is rendered with `enable_thinking=True, preserve_thinking=True` -- the serving
     configuration (vLLM runs `--default-chat-template-kwargs {"preserve_thinking": true}`, thinking
     on, default xhigh effort), so carried assistant turns keep their `<think>` blocks.
  3. Each `<|image_pad|>` is expanded to the number of vision tokens its board produces (64 for a
     64x64 board at 4x: 256x256 px, patch 16, 2x2 merge), exactly as the processor would.
  4. The loss mask covers what the model GENERATED for each target assistant turn: everything after
     `<|im_start|>assistant\\n<think>\\n` (the generation prompt) through `<|im_end|>` -- reasoning,
     `</think>`, any text, and the tool call.

Samples longer than `max_tokens` lose their OLDEST carried history first, the same end the harness
trims from; a sample whose own turn still does not fit is skipped.
"""

from __future__ import annotations

import json
import math
from typing import Any

# Copied from the harness's vision_context.py; _local_validate.py asserts they stay identical.
ARC_COLOR_MAP: dict[int, tuple[int, int, int]] = {
    0: (255, 255, 255), 1: (204, 204, 204), 2: (153, 153, 153), 3: (102, 102, 102),
    4: (51, 51, 51), 5: (0, 0, 0), 6: (229, 58, 163), 7: (255, 123, 204),
    8: (249, 60, 49), 9: (30, 147, 255), 10: (136, 216, 241), 11: (255, 220, 0),
    12: (255, 133, 27), 13: (146, 18, 49), 14: (79, 204, 48), 15: (163, 86, 214),
}
UPSCALE = 4
PATCH = 16
MERGE = 2
MIN_PIXELS = 65536
MAX_PIXELS = 16777216
IMAGE_PAD = "<|image_pad|>"
ASSISTANT_OPEN = "<|im_start|>assistant\n<think>\n"
ASSISTANT_START = "<|im_start|>assistant\n"
IM_END = "<|im_end|>"
TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": True}


def render_board(hex_rows: list[str], upscale: int = UPSCALE):
    from PIL import Image

    rows, cols = len(hex_rows), max(len(r) for r in hex_rows)
    image = Image.new("RGB", (cols, rows), ARC_COLOR_MAP[0])
    px = image.load()
    for r, row in enumerate(hex_rows):
        for c, ch in enumerate(row):
            px[c, r] = ARC_COLOR_MAP.get(int(ch, 16), ARC_COLOR_MAP[0])
    return image.resize((cols * upscale, rows * upscale), Image.Resampling.NEAREST)


def smart_resize(height: int, width: int, factor: int = PATCH * MERGE,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """Qwen2-VL's resize rule, so image token counts are known without running the processor."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def image_token_count(hex_rows: list[str], upscale: int = UPSCALE) -> int:
    h, w = smart_resize(len(hex_rows) * upscale, max(len(r) for r in hex_rows) * upscale)
    return (h // PATCH) * (w // PATCH) // (MERGE * MERGE)


def to_template(sample: dict) -> tuple[list[dict], list[list[str]], set[int]]:
    """(template messages, boards in image order, indices of target assistant messages)."""
    messages: list[dict] = []
    boards: list[list[str]] = []
    for m in sample["messages"]:
        role = m["role"]
        if role == "user" and isinstance(m["content"], list):
            parts = []
            for p in m["content"]:
                if p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
                elif p.get("type") == "image_board":
                    parts.append({"type": "image"})
                    boards.append(p["image_board"])
                else:
                    raise ValueError(f"{sample['id']}: unsupported user part {p.get('type')!r}")
            messages.append({"role": "user", "content": parts})
        elif role == "assistant":
            out: dict[str, Any] = {"role": "assistant", "content": m.get("content") or "",
                                   "reasoning_content": m.get("reasoning_content") or ""}
            if m.get("tool_calls"):
                out["tool_calls"] = [{"type": "function", "id": t["id"],
                                      "function": {"name": t["function"]["name"],
                                                   "arguments": json.loads(t["function"]["arguments"])}}
                                     for t in m["tool_calls"]]
            messages.append(out)
        else:
            messages.append(dict(m))
    return messages, boards, set(sample["loss_message_indices"])


def _drop_oldest_history(messages: list[dict], boards: list[list[str]], targets: set[int]) -> bool:
    """Remove the oldest carried turn (a user turn and everything up to the next user turn)."""
    image_turns = [i for i, m in enumerate(messages) if m["role"] == "user" and isinstance(m["content"], list)]
    current = image_turns[-1] if image_turns else None
    if current is None or current <= 1:
        return False
    end = 2
    while end < current and messages[end]["role"] != "user":
        end += 1
    removed = messages[1:end]
    removed_images = sum(1 for m in removed if m["role"] == "user" and isinstance(m["content"], list))
    del messages[1:end]
    del boards[:removed_images]
    shift = end - 1
    targets_shifted = {t - shift for t in targets}
    targets.clear()
    targets.update(targets_shifted)
    return True


def _encode_once(messages: list[dict], boards: list[list[str]], targets: set[int],
                 tools: list[dict], tokenizer) -> dict:
    text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                         add_generation_prompt=False, **TEMPLATE_KWARGS)
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    starts, cursor = [], 0
    while True:
        at = text.find(ASSISTANT_START, cursor)
        if at < 0:
            break
        starts.append(at)
        cursor = at + 1
    if len(starts) != len(assistant_indices):
        raise ValueError(f"rendered {len(starts)} assistant blocks for {len(assistant_indices)} messages")

    if text.count(IMAGE_PAD) != len(boards):
        raise ValueError(f"{text.count(IMAGE_PAD)} image placeholders for {len(boards)} boards")
    per_image = [image_token_count(b) for b in boards]
    pad_positions, cursor = [], 0
    while True:
        at = text.find(IMAGE_PAD, cursor)
        if at < 0:
            break
        pad_positions.append(at)
        cursor = at + len(IMAGE_PAD)

    def shifted(pos: int) -> int:
        return pos + sum((k - 1) * len(IMAGE_PAD) for p, k in zip(pad_positions, per_image) if p < pos)

    spans = []
    for ordinal, message_index in enumerate(assistant_indices):
        if message_index not in targets:
            continue
        s = starts[ordinal]
        if not text.startswith(ASSISTANT_OPEN, s):
            raise ValueError("target assistant block does not open with the thinking generation prompt")
        begin = s + len(ASSISTANT_OPEN)
        end = text.index(IM_END, begin) + len(IM_END)
        spans.append((shifted(begin), shifted(end), text[begin:end]))

    chunks = text.split(IMAGE_PAD)
    expanded = chunks[0] + "".join(IMAGE_PAD * k + chunk for k, chunk in zip(per_image, chunks[1:]))
    enc = tokenizer(expanded, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    mask = [False] * len(ids)
    straddles = 0
    for begin, end, _ in spans:
        for i, (a, b) in enumerate(offsets):
            if a >= begin and b <= end and b > a:
                mask[i] = True
            elif a < begin < b or a < end < b:
                straddles += 1
    # Deliberately not returned: the expanded text and per-token offsets. Each is several times the
    # size of the ids, and holding them for a whole corpus exhausted memory on the CPU check.
    return {"input_ids": ids, "mask": mask, "spans": spans, "boards": list(boards),
            "per_image_tokens": per_image, "n_tokens": len(ids), "n_target_tokens": sum(mask),
            "straddles": straddles}


def encode(sample: dict, tokenizer, max_tokens: int | None = None) -> dict | None:
    """Encode one sample, trimming oldest carried history to fit `max_tokens`. None if it cannot fit."""
    messages, boards, targets = to_template(sample)
    dropped = 0
    while True:
        result = _encode_once(messages, boards, targets, sample["tools"], tokenizer)
        if max_tokens is None or result["n_tokens"] <= max_tokens:
            result["history_turns_dropped"] = dropped
            return result
        if not _drop_oldest_history(messages, boards, targets):
            return None
        dropped += 1


def loss_positions(mask: list[bool]) -> list[int]:
    """Positions whose logits predict a target token: p such that token p+1 is in the mask."""
    return [p for p in range(len(mask) - 1) if mask[p + 1]]
