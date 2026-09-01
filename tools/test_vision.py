"""Does the board image render correctly, and does it survive the context estimator?

Run: `python tools/test_vision.py`. No GPU, no LLM, no network.

Two independent things are under test, and the second is the dangerous one:

  * **the render** -- a 64x64 board must become exactly 512x512 with grid lines and
    an unaltered ARC palette. If the palette drifts from Corvid's, the image and the
    text grid disagree about what the agent is looking at.

  * **the cost estimate** -- `model_vllm._estimate_tokens` measures
    `len(json.dumps(payload)) // 3`. A rendered board is a ~4.1 KB base64 data URL
    (3,994-4,510 bytes over 40 real v19 boards), which that formula reads as ~1,361
    tokens against a true ~256-400. Across an 8-turn segment the 3.4x overstatement
    is 10,888 phantom tokens of a 28,672 budget, so `_fit()` reseeds early and
    repeatedly and the agent loses its own history mid-segment. The run then reads
    as a failed hypothesis rather than a bug -- the same shape that already cost
    two GPU runs (`mtp-spec` patched a frozen file; `motion-channel` computed a
    field that a whitelist dropped).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from agent.avo import vision                                    # noqa: E402
from agent.avo.model_vllm import (                              # noqa: E402
    CONTEXT_WINDOW,
    REPLY_RESERVE_TOKENS,
    _estimate_tokens,
    _strip_images,
    _user_message,
)

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


def board(size=64, fill=0):
    return [[fill] * size for _ in range(size)]


# --------------------------------------------------------------------------
print("=== the palette must match Corvid's byte for byte")
# The image path is proven in production only because it is Corvid's exact
# renderer; a drifted palette silently invalidates that provenance.
CORVID = (REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference"
          / "inference" / "agent" / "vision_context.py")
if CORVID.is_file():
    ns: dict = {}
    src = CORVID.read_text(encoding="utf-8")
    # Execute only the palette literal; the module imports PIL and Frame.
    start = src.index("ARC_COLOR_MAP")
    end = src.index("}", start) + 1
    exec(compile(src[start:end], str(CORVID), "exec"), ns)       # noqa: S102
    chk("ARC_COLOR_MAP is identical to Corvid's",
        ns["ARC_COLOR_MAP"] == vision.ARC_COLOR_MAP,
        f"{len(vision.ARC_COLOR_MAP)} entries")
else:
    print("  [skip] corvid-source not present")

chk("all 16 ARC colours are defined", sorted(vision.ARC_COLOR_MAP) == list(range(16)))

# --------------------------------------------------------------------------
print("\n=== the render")
if not vision.available():
    print("  [skip] PIL is unavailable in this environment; render tests skipped.")
    print(f"         {vision.describe()}")
else:
    from PIL import Image                                        # noqa: E402
    import base64
    import io

    def decode(url):
        assert url.startswith("data:image/png;base64,"), url[:40]
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))

    url = vision.render_png_data_url(board())
    chk("a 64x64 board renders", url is not None)
    img = decode(url)
    chk("it is exactly 512x512 at the default 8x", img.size == (512, 512), str(img.size))
    chk("the data URL is a PNG", url.startswith("data:image/png;base64,"))

    px = img.load()
    chk("cell interiors keep the palette colour",
        px[3, 3] == vision.ARC_COLOR_MAP[0], str(px[3, 3]))
    chk("grid lines are drawn at the cell boundary",
        px[7, 3] == vision.GRID_LINE_RGB, str(px[7, 3]))
    chk("...on both axes", px[3, 7] == vision.GRID_LINE_RGB, str(px[3, 7]))

    # Colours must survive the upscale exactly -- NEAREST, never interpolation.
    g = board()
    g[10][20] = 9          # blue
    g[10][21] = 11         # yellow
    img2 = decode(vision.render_png_data_url(g))
    p2 = img2.load()
    chk("a single cell lands at the right pixels and keeps its exact colour",
        p2[20 * 8 + 2, 10 * 8 + 2] == vision.ARC_COLOR_MAP[9], str(p2[162, 82]))
    chk("its neighbour is a different exact colour (no blending)",
        p2[21 * 8 + 2, 10 * 8 + 2] == vision.ARC_COLOR_MAP[11], str(p2[170, 82]))

    chk("grid lines can be turned off",
        decode(vision.render_png_data_url(g, grid_lines=False)).load()[7, 3]
        == vision.ARC_COLOR_MAP[0])

    # The image is content-addressed by the server's MM cache (93.1% hit rate in
    # v19), so identical boards MUST produce byte-identical URLs.
    chk("the same board renders byte-identically (MM cache depends on this)",
        vision.render_png_data_url(g) == vision.render_png_data_url(g))
    chk("a different board renders differently",
        vision.render_png_data_url(g) != vision.render_png_data_url(board()))

print("\n=== degenerate inputs return None rather than raising")
for label, arg in (("empty grid", []), ("empty rows", [[], []])):
    try:
        chk(f"{label} -> None", vision.render_png_data_url(arg) is None)
    except Exception as exc:  # noqa: BLE001
        chk(f"{label} -> None", False, repr(exc))

# --------------------------------------------------------------------------
print("\n=== the cost estimate (the run-killer)")
# A *structured* board, not a blank one: a uniform grid compresses to almost
# nothing and would understate the payload. This is roughly the entropy of a real
# ARC board, which measures 3,994-4,510 bytes as a data URL.
busy = board()
for r in range(64):
    for c in range(64):
        busy[r][c] = (r * 7 + c * 3 + (r // 5) * 11) % 16
url = (vision.render_png_data_url(busy) if vision.available()
       else "data:image/png;base64," + "A" * 4_000)
msg = _user_message("hello", url)

chk("an image message is content-parts, not a bare string",
    isinstance(msg["content"], list), type(msg["content"]).__name__)
chk("the text comes first", msg["content"][0]["type"] == "text")
chk("the image comes LAST (prefix-cache ordering)", msg["content"][-1]["type"] == "image_url")
chk("no image -> plain string content", isinstance(_user_message("hi")["content"], str))

stripped, n = _strip_images(msg)
chk("_strip_images finds the image", n == 1, f"n={n}")
chk("...and removes the base64 payload",
    len(json.dumps(stripped)) < 500, f"{len(json.dumps(stripped))} chars")

raw_chars = len(json.dumps(msg))
naive = raw_chars // 3
est = _estimate_tokens([msg])
chk("the raw payload is big enough to matter", raw_chars > 3_000, f"{raw_chars:,} chars")
chk("the naive formula would badly overstate it",
    naive > 2 * vision.IMAGE_TOKEN_COST,
    f"naive {naive:,} vs true ~256-400 ({naive / vision.IMAGE_TOKEN_COST:.1f}x the constant)")
chk("the estimate does NOT scale with the base64 length",
    est < naive // 2, f"est={est} vs naive {naive:,}")
# The contract, stated as the property that actually matters: the estimate must be
# INVARIANT to how large the image happens to compress to. A blank board and a
# maximally noisy one differ by ~1.9 KB of base64 and must cost the same.
if vision.available():
    blank_msg = _user_message("hello", vision.render_png_data_url(board()))
    blank_chars, busy_chars = len(json.dumps(blank_msg)), raw_chars
    chk("the two test images really do differ in size",
        abs(busy_chars - blank_chars) > 1_000, f"{blank_chars:,} vs {busy_chars:,} chars")
    chk("the estimate is INVARIANT to image size",
        _estimate_tokens([blank_msg]) == est,
        f"{_estimate_tokens([blank_msg])} vs {est}")
# A second image turn must add the constant plus only its small structural JSON --
# never another 1,839 tokens of base64.
delta = _estimate_tokens([msg, msg]) - est
chk("a second image adds the constant, not its base64 length",
    vision.IMAGE_TOKEN_COST <= delta <= vision.IMAGE_TOKEN_COST + 100,
    f"delta={delta} (constant={vision.IMAGE_TOKEN_COST}, naive would be {naive:,})")

budget = CONTEXT_WINDOW - REPLY_RESERVE_TOKENS
chk("one image message fits the window (so _fit does not reseed every turn)",
    est <= budget, f"{est} <= {budget}")

# Eight image-carrying turns is a whole segment; if that trips the window, the
# transcript is discarded mid-segment and the agent loses its own history.
many = [_user_message("turn", url) for _ in range(8)]
chk("eight image turns still fit", _estimate_tokens(many) <= budget,
    f"{_estimate_tokens(many)} <= {budget}")

chk("text is still measured by length",
    _estimate_tokens([_user_message("x" * 30_000)]) > 5_000)

# --------------------------------------------------------------------------
print("\n=== the prompt must match what the harness actually sends")
from agent.avo.model_claude import system_prompt as claude_prompt   # noqa: E402
from agent.avo.model_vllm import system_prompt as vllm_prompt       # noqa: E402

for name, fn in (("claude", claude_prompt), ("vllm", vllm_prompt)):
    for wm in (True, False):
        for vis in (True, False):
            text = fn(world_model=wm, vision=vis)
            # An unfilled placeholder ships a literal brace to the model.
            chk(f"{name}(wm={wm},vision={vis}) has no unfilled placeholder",
                "{" not in text.replace("{}", ""),
                next((ln.strip() for ln in text.splitlines() if "{" in ln), ""))
            chk(f"{name}(wm={wm},vision={vis}) mentions the image only when vision is on",
                ("An image of the same board" in text) == vis)
            chk(f"{name}(wm={wm},vision={vis}) mentions world_model.py only when wm is on",
                ("world_model.py" in text) == wm)

# The vc33 failure, as an instruction: the model derived the mechanic in ~7
# actions, then coin-flipped between two goal hypotheses that both needed 3
# clicks and happened to be right.
chk("the goal-discrimination instruction is present in every variant",
    all("tell them apart" in fn(world_model=wm, vision=vis)
        for fn in (claude_prompt, vllm_prompt) for wm in (True, False) for vis in (True, False)))
chk("the vLLM prompt still carries the shell clause",
    "`shell` tool" in vllm_prompt(vision=True))
# A capability the prompt does not mention is a capability that does not exist.
chk("the prompt tells the agent about inspect/read_pixels",
    all("wmlib.inspect" in fn(world_model=wm) and "read_pixels" in fn(world_model=wm)
        for fn in (claude_prompt, vllm_prompt) for wm in (True, False)))

print(f"\n{vision.describe()}")
print(f"{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
