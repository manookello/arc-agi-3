"""Render a board as a PNG, so the observation can travel as an image.

Why an image at all, when `observation.py` already renders an exact text grid:
**prefill is 84.1% of this run's token work**, and an image is cached far better
than the text that carries the same information. Measured on
`data/run_archive/motionchannel_v19/vllm-openai-server.log`, 795 samples:

    mean prompt throughput      2302.9 tok/s   (sum 1,830,843)
    mean generation throughput   434.3 tok/s   (sum   345,272)
    -> prefill is 84.1% of all token work

    MM (image) cache hit rate    90.3% mean, 93.1% final
    text prefix cache hit rate   42.3% mean, 33.7% final

A board sent as an image lands in a 93%-hit cache; the same board as text lands in
a 34%-hit cache, because the text prompt shifts every turn and invalidates the
prefix behind it. Six arms have attacked decode, window size and thinking budget;
none has attacked the 84%.

The renderer is a port of the Corvid arm's `agent/vision_context.py`, copied rather
than reinvented: that path is proven in production, since the v19 log shows a 93.1%
MM cache hit rate, so this exact palette and encoding are known to reach the model.
Nothing is imported from that tree -- AVO stays a standalone arm, and
`kaggle_submission_avo/_local_validate.py` enforces it. Two changes bring the
renderer to VISTA's configuration: 8x upscale instead of 4x (512x512), and
one-pixel grid lines between cells.

`tools/test_vision.py` byte-compares the palette against Corvid's, so the two arms
cannot silently drift apart.

**A caveat we cannot resolve locally.** Qwen3.8's vision tower is 27 blocks with a
2x2 merger, so one visual token covers roughly a 32x32 pixel span -- about 4x4
cells at 8x upscale. The encoder therefore does *not* see one cell per token, and
the model config is not in our bundle so the exact patch size is unconfirmed. This
is why the text board stays: if the encoder cannot resolve fine detail, the image
degrades the observation rather than blinding it.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from typing import Any, Optional, Sequence

logger = logging.getLogger("avo.vision")

# PIL ships in the Kaggle base image, not in our wheelhouse.
#
# `Image` ONLY. Do not add `ImageDraw` here: it imports `_Ink` from `PIL._typing`,
# which does not exist in the Pillow that ends up on the path once the vLLM
# site-packages overlay is prepended. Corvid v20 died on exactly that --
# `cannot import name '_Ink' from 'PIL._typing'`, once per game, every image
# render raising, 0 actions in 12.6 seconds. Grid lines are drawn by pasting
# solid strips instead, which is equally C-level and needs nothing but `Image`.
try:
    from PIL import Image

    _PIL_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - exercised only where PIL is absent
    Image = None  # type: ignore[assignment]
    _PIL_ERROR = repr(exc)


# The official ARC palette, byte-identical to Corvid's `ARC_COLOR_MAP`. Do not
# "improve" these: the agent's colour vocabulary has to match what the text grid
# and the replays use, or the two views disagree about what it is looking at.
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

# VISTA's configuration: "a nearest-neighbor upscaling (8x) of the official 64 by
# 64 frame with one-pixel grid lines between cells". 64 * 8 = 512.
#
# Both are env-tunable so an ablation does not need a rebuild -- the arm registry
# discipline in `tools/rebrand_corvid.py` exists because undeclared levers are how
# runs get wasted, and the same applies here.
DEFAULT_UPSCALE = int(os.getenv("AVO_IMAGE_UPSCALE", "8"))
GRID_LINES = os.getenv("AVO_IMAGE_GRID_LINES", "1").strip().lower() not in ("0", "false", "no")

# Mid grey. No choice is unambiguous -- all 16 palette entries are in use and four
# of them are greys -- but the lines only need to be legible as a *lattice*, and a
# cell keeps 7 of its 8 pixels, so the interior still carries the colour.
GRID_LINE_RGB = (128, 128, 128)

# What one image costs the context estimator.
#
# `model_vllm._estimate_tokens` measures `len(json.dumps(payload)) // 3`, which is
# fine for text and wrong for base64. Measured over 40 real boards from the v19
# ar25 events file, a rendered board is a 3,994-4,510 byte data URL (median
# 4,094), so the naive estimate reads **~1,361 tokens** for an image whose true
# cost is ~256 at patch 16 or ~334 at patch 14 through the 2x2 merger.
#
# That 3.4x overstatement does not blow the window on one turn, but across an
# 8-turn segment it is 10,888 phantom tokens against a 28,672 budget -- 38% of the
# context spent on cost that is not there, forcing `_fit()` to discard and reseed
# the transcript early and repeatedly. The agent would lose its own history
# mid-segment, and the run would read as a failed hypothesis rather than a bug.
#
# 400 is a deliberate slight over-estimate: overshooting costs a few hundred
# tokens of a 28k budget, undershooting risks a request the server rejects.
IMAGE_TOKEN_COST = int(os.getenv("AVO_IMAGE_TOKEN_COST", "400"))


def available() -> bool:
    """Whether images can be rendered at all in this environment."""
    return Image is not None


def render_png_data_url(
    grid: Sequence[Sequence[int]],
    *,
    upscale: Optional[int] = None,
    grid_lines: Optional[bool] = None,
) -> Optional[str]:
    """A `data:image/png;base64,...` URL for one board, or None if unavailable.

    Returns None rather than raising: a missing PIL or a malformed grid must
    degrade the run to text-only observation, never end it.
    """
    if Image is None:
        return None
    rows = len(grid)
    cols = max((len(row) for row in grid), default=0)
    if rows <= 0 or cols <= 0:
        return None

    scale = max(1, int(DEFAULT_UPSCALE if upscale is None else upscale))
    lines = GRID_LINES if grid_lines is None else grid_lines

    try:
        image = Image.new("RGB", (cols, rows), ARC_COLOR_MAP[0])
        pixels = image.load()
        for row_idx, row in enumerate(grid):
            for col_idx in range(cols):
                value = row[col_idx] if col_idx < len(row) else 0
                pixels[col_idx, row_idx] = ARC_COLOR_MAP.get(int(value), ARC_COLOR_MAP[0])

        if scale > 1:
            # NEAREST, never a smoothing filter: an interpolated ARC board invents
            # colours that are not in the palette and blurs the cell boundaries
            # the agent has to reason about.
            image = image.resize((cols * scale, rows * scale), Image.Resampling.NEAREST)

            if lines and scale >= 3:
                # Drawn *into* the upscaled image rather than inserted between
                # cells, so the result stays exactly (cols*scale, rows*scale) --
                # 512x512 for a 64x64 board at 8x, as VISTA specifies.
                #
                # By pasting solid strips, not a pixel loop and not ImageDraw. A
                # pixel loop wrote ~66k pixels one call at a time and cost 49 ms
                # of a 60 ms render, and 25 games render concurrently on one box.
                # ImageDraw is the obvious alternative and it is the one that
                # killed Corvid v20 -- see the import note above.
                #
                # Wrapped, because an image without grid lines is worth far more
                # than no image at all: a failure here must degrade the picture,
                # never lose it.
                try:
                    width, height = image.size
                    v = Image.new("RGB", (1, height), GRID_LINE_RGB)
                    h = Image.new("RGB", (width, 1), GRID_LINE_RGB)
                    for x in range(scale - 1, width, scale):
                        image.paste(v, (x, 0))
                    for y in range(scale - 1, height, scale):
                        image.paste(h, (0, y))
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning("grid lines skipped: %r", exc)

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("board image render failed: %r", exc)
        return None

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def image_part(grid: Sequence[Sequence[int]], **kwargs: Any) -> Optional[dict]:
    """One OpenAI content part for a board, or None if it could not be rendered."""
    url = render_png_data_url(grid, **kwargs)
    if url is None:
        return None
    return {"type": "image_url", "image_url": {"url": url}}


def describe() -> str:
    """One line for the run log, so a text-only run is never mistaken for a
    vision run when the results are read back months later."""
    if Image is None:
        return f"vision: DISABLED (PIL unavailable: {_PIL_ERROR})"
    return (
        f"vision: {DEFAULT_UPSCALE}x upscale, grid_lines={GRID_LINES}, "
        f"est {IMAGE_TOKEN_COST} tok/image"
    )
