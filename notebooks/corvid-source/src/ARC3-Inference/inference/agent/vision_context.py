"""Optional multimodal context helpers for ARC analyzer prompts."""
from __future__ import annotations

import base64
import io
import os
from typing import Any

from PIL import Image

from inference.agent.runtime_state import Frame


ARC_COLOR_MAP: dict[int, tuple[int, int, int]] = {
    0: (255, 255, 255),
    1: (204, 204, 204),
    2: (153, 153, 153),
    3: (102, 102, 102),
    4: (51, 51, 51),
    5: (0, 0, 0),
    6: (229, 58, 163),
    7: (255, 123, 204),
    8: (249, 60, 49),
    9: (30, 147, 255),
    10: (136, 216, 241),
    11: (255, 220, 0),
    12: (255, 133, 27),
    13: (146, 18, 49),
    14: (79, 204, 48),
    15: (163, 86, 214),
}


def multimodal_context() -> str:
    return os.environ.get("MULTIMODAL_CONTEXT", "").strip().lower()


def current_grid_image_enabled() -> bool:
    return multimodal_context() == "current_grid"


def current_grid_image_upscale() -> int:
    raw = os.environ.get("MULTIMODAL_UPSCALE", "").strip()
    if not raw:
        return 16
    try:
        return max(1, int(raw))
    except ValueError:
        return 16


def frame_to_png_data_url(frame: Frame, *, upscale: int | None = None) -> str:
    rows = len(frame.grid)
    cols = max((len(row) for row in frame.grid), default=0)
    if rows <= 0 or cols <= 0:
        raise ValueError("Cannot render an empty grid as an image.")

    scale = current_grid_image_upscale() if upscale is None else max(1, int(upscale))
    image = Image.new("RGB", (cols, rows), ARC_COLOR_MAP[0])
    pixels = image.load()
    for row_idx, row in enumerate(frame.grid):
        for col_idx in range(cols):
            value = row[col_idx] if col_idx < len(row) else 0
            pixels[col_idx, row_idx] = ARC_COLOR_MAP.get(int(value), ARC_COLOR_MAP[0])
    if scale > 1:
        image = image.resize((cols * scale, rows * scale), Image.Resampling.NEAREST)
        # One-pixel grid lines between cells, as VISTA specifies. Drawn INTO
        # the upscaled image so the result stays exactly (cols*scale, rows*scale).
        #
        # By pasting solid strips -- NOT ImageDraw. v20 used ImageDraw and died
        # on `cannot import name '_Ink' from 'PIL._typing'`, once per game: the
        # analyzer runs with the vLLM site-packages overlay on PYTHONPATH and the
        # Pillow it finds there cannot satisfy that import. Every render raised,
        # every game took 0 actions, and the run was over in 12.6 seconds. `Image`
        # alone has always worked here; nothing else may be imported.
        #
        # Wrapped, because an image without grid lines beats no image at all.
        if scale >= 3:
            try:
                _w, _h = image.size
                _v = Image.new('RGB', (1, _h), (128, 128, 128))
                _hz = Image.new('RGB', (_w, 1), (128, 128, 128))
                for _x in range(scale - 1, _w, scale):
                    image.paste(_v, (_x, 0))
                for _y in range(scale - 1, _h, scale):
                    image.paste(_hz, (0, _y))
            except Exception:
                pass

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def current_grid_image_part(frame: Frame | None) -> dict[str, Any] | None:
    if frame is None or not current_grid_image_enabled():
        return None
    return {
        "type": "image_url",
        "image_url": {
            "url": frame_to_png_data_url(frame),
        },
    }
