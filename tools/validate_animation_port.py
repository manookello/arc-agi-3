"""CPU-only gate for the animation-awareness port, run before the dataset/kernel push.

The GPU is on the Track C probe, so there is no behavioural offline run available before this
draw. These checks are what stands between us and a wasted draw, so they are deliberately
paranoid about the two failure modes that have actually cost us runs:

  * a config change that silently alters the SHIPPED baseline (v16: 1.48 -> 1.15), and
  * a prompt that contradicts the runtime (world-model v1 got 0/25 adoption because the prompt
    said three times that the grid was not exposed).

Run: python tools/validate_animation_port.py
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks/taaf-source/src/ARC3-Inference"
sys.path.insert(0, str(SRC))

# The prompt renders a multimodal block only when this is set; omitting it made a previous
# format gate fail against code that was actually correct.
os.environ.setdefault("MULTIMODAL_CONTEXT", "current_grid")

fails: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f"  -- {detail}" if detail and not cond else ""))
    if not cond:
        fails.append(label)


# --- 1. the mechanism itself, on fabricated frames ------------------------------------
from inference.utils.animation import (  # noqa: E402
    describe_animation,
    normalize_frames,
    pick_animation,
    summarize_animation,
)

print("mechanism (fabricated frames)")

FLAT = [[0] * 8 for _ in range(8)]


def grid(mark: list[tuple[int, int]]) -> list[list[int]]:
    g = [row[:] for row in FLAT]
    for r, c in mark:
        g[r][c] = 4
    return g


# Type 1 (ft09/sb26): first and last frame identical, everything happens in between. This is
# the case that reads as a no-op to anything looking only at the final frame.
type1 = normalize_frames([grid([]), grid([(2, 3), (2, 4), (3, 3)]), grid([])])
s1 = summarize_animation(type1, board_changed=False)
check("type-1 detected", bool(s1), "summarize_animation returned None")
if s1:
    check("type-1 board_unchanged", s1.get("board_unchanged") is True, str(s1))
    check("type-1 transient pixels counted", int(s1.get("transient_pixels") or 0) == 3, str(s1))
    check("type-1 bbox points at the region", s1.get("transient_bbox") == [2, 3, 3, 4], str(s1))

# Type 2 (r11l/sk48): pure motion interpolation, the final frame differs and carries everything.
type2 = normalize_frames([grid([]), grid([(1, 1)]), grid([(5, 5)])])
s2 = summarize_animation(type2, board_changed=True)
check("type-2 not flagged board_unchanged", bool(s2) and s2.get("board_unchanged") is False, str(s2))

# The ordinary action: one frame, and it must cost zero tokens.
check("single frame yields None", summarize_animation(normalize_frames([grid([])]), board_changed=False) is None)
check("empty yields None", summarize_animation(normalize_frames([]), board_changed=False) is None)

# A batch reports ONE animation block; it must be the most informative, not the last.
check("pick_animation prefers most transient",
      (pick_animation([s2, s1, None]) or {}).get("transient_pixels") == 3)
check("pick_animation of nothing is None", pick_animation([None, None]) is None)

# --- 2. prose rendering ---------------------------------------------------------------
print("\nprose rendering")
line1 = describe_animation(s1)
check("silent when there was no animation", describe_animation(None) == "")
check("type-1 prose states it was NOT a no-op", "not a no-op" in line1, line1)
check("type-1 prose gives the region", "rows 2-3" in line1 and "cols 3-4" in line1, line1)
# We ship stage 1 only. Advertising a retrieval tool we did not build is the world-model-v1
# failure verbatim, so no rendered text may reference one.
for bad in ("animation(", "call `animation", "Use animation"):
    check(f"prose does not advertise a tool we did not ship ({bad!r})",
          bad not in line1 and bad not in describe_animation(s2), line1)

# --- 3. the SHIPPED prompt must be untouched ------------------------------------------
# Stage 1 rides in the runtime observation text, not the system prompt, so the prompt must be
# byte-identical with the flag on and off. That keeps the prefix cache intact (a previous change
# that rewrote sent messages collapsed prefix hit 63% -> 35% and lost 20% of actions) and makes a
# disappointing draw attributable to the mechanism rather than to prompt drift.
print("\nshipped prompt")
from inference.agent.tool_agent import _build_system_prompt  # noqa: E402

os.environ["LOCAL_ANALYZER_ANIMATION"] = "0"
prompt_off = _build_system_prompt(tool_output_tokens=1024)
os.environ["LOCAL_ANALYZER_ANIMATION"] = "1"
prompt_on = _build_system_prompt(tool_output_tokens=1024)
check("system prompt byte-identical with the flag on", prompt_off == prompt_on,
      f"off={len(prompt_off)} on={len(prompt_on)} chars")
check("prompt does not mention an animation() tool", "animation(" not in prompt_on)

# --- 4. the edits are actually wired in ------------------------------------------------
# solver.py cannot be imported here (taaf.diagnostics needs imageio, absent locally), so parse
# it instead of trusting that the edit landed.
print("\nwiring")
solver_src = (SRC / "inference/framework/solver.py").read_text(encoding="utf-8")
agent_src = (SRC / "inference/agent/tool_agent.py").read_text(encoding="utf-8")
for name, src in (("solver.py", solver_src), ("tool_agent.py", agent_src)):
    try:
        ast.parse(src)
        check(f"{name} parses", True)
    except SyntaxError as exc:
        check(f"{name} parses", False, str(exc))

check("solver defaults the flag OFF",
      '_ANIMATION_ENABLED = _env_int("LOCAL_ANALYZER_ANIMATION", 0)' in solver_src)
check("solver gates the summary on the flag", "if _ANIMATION_ENABLED" in solver_src)
check("solver puts animation in the payload", '"animation": animation_summary,' in solver_src)
check("solver collapses batches with pick_animation",
      'final_payload["animation"] = pick_animation(' in solver_src)
check("tool_agent surfaces animation to the model", 'compact["animation"] = dict(animation)' in agent_src)
check("tool_agent aggregates over the batch",
      '"animation": pick_animation([item.get("animation") for item in executed_results]),' in agent_src)
check("tool_agent renders the prose line", "animation_line = describe_animation(" in agent_src)

# The no-op guard is deliberately NOT shipped. On a type-1 animation a real, consumed action
# looks like a no-op, so a guard that cannot see intermediate frames would block legitimate
# actions -- strictly worse than shipping neither. It arrives with stage 2, not before.
check("no-op guard is not wired into the agent",
      "NoopGuard(" not in agent_src and "NoopGuard(" not in solver_src)
check("no-op guard module is not in the shipped tree",
      not (SRC / "inference/agent/noop_guard.py").exists())

print()
print("FAILURES: " + ", ".join(fails) if fails else "all checks passed")
sys.exit(1 if fails else 0)
