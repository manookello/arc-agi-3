"""Local checks for the context-trim hysteresis (no GPU, no vLLM, no network needed).

Why this exists: the binding resource in a scored rerun is generated tokens per game, and
the 2026-08-01 8 h run spent them on prefill instead - prefill:decode 25.7:1 with the vLLM
prefix cache hitting only 60.2%. Both context windows in tool_agent.py used to advance one
block per turn, so the cached prefix shifted every single turn and the whole ~30k history
region was re-read every turn. They now trim on hysteresis.

The thing to test is therefore not "does it fit" but "how often does the retained prefix
change", because that is what a prefix cache charges for. This drives the real
`_trim_messages_for_context` / `_persistent_history_messages` over a simulated conversation
and counts prefix shifts, comparing the shipped config against the control arm
(LOCAL_ANALYZER_CONTEXT_TRIM_LOW_WATER=1.0), which restores the old behaviour exactly.

Run:  python kaggle_submission_llm_hud/_test_context_trim.py
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
TAAF = REPO / "notebooks" / "taaf-source" / "src"

# A small window keeps the simulation fast; the mechanism under test is scale-free, and the
# module reads this at import time so each arm below re-imports with its own environment.
#
# It cannot be arbitrarily small, though: the trimmer drops whole turn-sized blocks, and with
# multi-step turns a block is ~1.5k tokens. At a 4096 window only two blocks fit, so a single
# drop overshoots BOTH arms' targets and the hysteresis becomes unmeasurable (the arms come
# out identical). The window has to hold enough blocks that 0.4 x trimmable is several of them.
TEST_CONTEXT_WINDOW = 16384
TURNS = 60
# A turn is a TOOL-CALLING loop: analyze() re-trims before every request inside the turn, and
# tool results come back as role="tool", so a turn contains exactly ONE user message however
# long it runs. Simulating one step per turn (and calling the tool result a "user" message)
# is what let the 2026-08-03 system-only regression through this file untouched.
TOOL_STEPS_PER_TURN = 6


def _bootstrap() -> None:
    """Make the vendored TAAF sources importable and stub the only absent third-party
    dependency (imageio, used solely by taaf.diagnostics for movie export)."""
    for root in (TAAF / "ARC3-Inference", TAAF / "tufa-arc-agi-framework" / "src"):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    for name in ("imageio", "imageio.v3"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            module.__getattr__ = lambda _attr: types.SimpleNamespace()
            sys.modules[name] = module


FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    if ok:
        print(f"  PASS  {label}{(' — ' + detail) if detail else ''}")
    else:
        print(f"  FAIL  {label}{(' — ' + detail) if detail else ''}")
        FAILURES.append(label)


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------
def _load_module(low_water: str | None, *, log_every: str = "0", wide_history: bool = True):
    """Import tool_agent fresh with a given trim low-water mark.

    `wide_history` lifts the cross-turn assistant-turn window out of the way. With the
    shipped 30/45 it caps history at ~7.5 multi-step turns, which is under the token budget
    at any window big enough for block granularity to be finer than the gap between the
    arms — so the token trimmer never fires and every arm reports `trims=0`. The token
    budget is the mechanism under test here; the shipped 30/45 defaults are asserted
    separately at the end of `main()`.
    """
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = str(TEST_CONTEXT_WINDOW)
    if wide_history:
        os.environ["LOCAL_ANALYZER_PERSISTENT_HISTORY_TURNS_LOW"] = "200"
        os.environ["LOCAL_ANALYZER_PERSISTENT_HISTORY_TURNS_HIGH"] = "300"
    else:
        os.environ.pop("LOCAL_ANALYZER_PERSISTENT_HISTORY_TURNS_LOW", None)
        os.environ.pop("LOCAL_ANALYZER_PERSISTENT_HISTORY_TURNS_HIGH", None)
    # Only needed so ToolAgent can be constructed; nothing here ever calls the endpoint.
    os.environ.setdefault("LOCAL_ANALYZER_MODEL_ID", "test-model")
    # Silence the periodic stat line by default — the counters are read directly below,
    # and one arm of this simulation would otherwise print dozens of them.
    os.environ["LOCAL_ANALYZER_CONTEXT_TRIM_LOG_EVERY"] = log_every
    if low_water is None:
        os.environ.pop("LOCAL_ANALYZER_CONTEXT_TRIM_LOW_WATER", None)
    else:
        os.environ["LOCAL_ANALYZER_CONTEXT_TRIM_LOW_WATER"] = low_water
    sys.modules.pop("inference.agent.tool_agent", None)
    return importlib.import_module("inference.agent.tool_agent")


def _marker(message: dict[str, Any]) -> str:
    """Stable identity for a message, so a shifted window is detectable."""
    return str(message.get("content", ""))[:16]


def _real_head(messages: list[dict[str, Any]], module) -> str:
    """Marker of the first message that is NOT a compaction note.

    Compaction notes live at the front and are never rewritten, so once one exists the literal
    head of the request stops moving. That is a genuine prefix-cache win, but it would also mask
    the thing this simulation measures — how often the retained *history* window slides — and
    would make the hysteresis arms look identical. Measure the first real exchange instead, so
    the low-water comparison stays like-for-like with the pre-compaction numbers.
    """
    for message in messages[1:]:
        if not module._is_compaction_note(message):
            return _marker(message)
    return ""


def simulate(module) -> dict[str, Any]:
    """Replay a conversation through the real trim path and record prefix behaviour.

    Mirrors `analyze()`: each turn builds [system, *persistent_history, new_user], trims it
    for the request, then recomputes the persistent history from the turn's final messages.
    """
    agent = module.ToolAgent()
    system = {"role": "system", "content": "SYSTEM " + "s" * 400}
    history: list[dict[str, Any]] = []

    shifts = 0
    over_budget = 0
    bad_leading_role = 0
    dropped_newest = 0
    no_user_message = 0
    orphan_tool_head = 0
    empty_history = 0
    prev_head: str | None = None
    sizes: list[int] = []

    for turn in range(TURNS):
        user = {"role": "user", "content": f"U{turn:03d} " + "u" * 300}
        messages = agent._trim_messages_for_context([system, *history, user], tools=None, preserve_recent=1)

        for step in range(TOOL_STEPS_PER_TURN):
            # analyze() re-trims before EVERY request within the turn, not only the first.
            messages = agent._trim_messages_for_context(messages, tools=None)

            tokens = agent._estimate_request_input_tokens(messages, tools=None)
            sizes.append(tokens)
            if tokens > agent._context_budget_tokens:
                over_budget += 1
            # The regression that scored 0.00: a request with no user role at all makes
            # Qwen's chat template raise "No user query found in messages." -> HTTP 400.
            if not any(str(m.get("role", "")).strip() == "user" for m in messages):
                no_user_message += 1
            if len(messages) <= 1:
                empty_history += 1
            if len(messages) > 1 and str(messages[1].get("role", "")).strip() != "user":
                bad_leading_role += 1
            # A tool result whose assistant tool_call was trimmed away is unrenderable.
            for index in range(1, len(messages)):
                if str(messages[index].get("role", "")).strip() == "tool" and str(
                    messages[index - 1].get("role", "")
                ).strip() not in {"assistant", "tool"}:
                    orphan_tool_head += 1
                    break

            if step == 0:
                if _marker(messages[-1]) != _marker(user):
                    dropped_newest += 1
                head = _real_head(messages, module)
                if prev_head is not None and head != prev_head:
                    shifts += 1
                prev_head = head

            # The turn's own assistant reply and tool result, appended as analyze() does.
            # Tool results are role="tool" — that is the whole reason a turn can run out of
            # user messages.
            messages.append({"role": "assistant", "content": f"A{turn:03d}.{step} " + "a" * 300})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"call_{turn:03d}_{step}",
                    "content": f"T{turn:03d}.{step} " + "t" * 300,
                }
            )

        history = module.ToolAgent._persistent_history_messages(agent, messages, tools=None)

    return {
        "shifts": shifts,
        "over_budget": over_budget,
        "bad_leading_role": bad_leading_role,
        "dropped_newest": dropped_newest,
        "no_user_message": no_user_message,
        "orphan_tool_head": orphan_tool_head,
        "empty_history": empty_history,
        "max_tokens": max(sizes),
        "budget": agent._context_budget_tokens,
        # Counters the run itself will report. Fresh per arm: each arm re-imports the module.
        "stats": dict(module._CONTEXT_TRIM_STATS),
        "summary": module.context_trim_summary(),
    }


# One long turn, sized so the turn ALONE outgrows the trim budget. Tool results are capped
# at LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS=1024 in the shipped config, so ~4000 chars is the real
# per-step cost, and a turn that runs a dozen python calls is ordinary.
DEEP_TURN_STEPS = 14
DEEP_TOOL_RESULT_CHARS = 4000
DEEP_ASSISTANT_CHARS = 1200


def simulate_deep_turn(module) -> dict[str, Any]:
    """Drive a single turn deep enough that no older history is left to sacrifice.

    This is a DIFFERENT regime from `simulate()` above, and it is the one that broke. When
    the cross-turn history has already been given up, the trimmer must choose between the
    turn's own board prompt and its tool results — and a tool-calling turn has exactly one
    user message, because tool results come back as role="tool". Dropping it leaves an
    all-assistant/tool request that then gets wiped to system-only, which Qwen's chat
    template rejects with "No user query found in messages." (HTTP 400).
    """
    agent = module.ToolAgent()
    system = {"role": "system", "content": "SYSTEM " + "s" * 4000}
    user = {"role": "user", "content": "U000 " + "u" * 1200}
    messages = agent._trim_messages_for_context([system, user], tools=None, preserve_recent=1)

    no_user_message = 0
    empty_history = 0
    orphan_tool_head = 0
    over_budget = 0
    first_failure_step: int | None = None

    for step in range(DEEP_TURN_STEPS):
        # analyze() re-trims before every request inside the turn.
        messages = agent._trim_messages_for_context(messages, tools=None)

        if not any(str(m.get("role", "")).strip() == "user" for m in messages):
            no_user_message += 1
            if first_failure_step is None:
                first_failure_step = step
        if len(messages) <= 1:
            empty_history += 1
        for index in range(1, len(messages)):
            if str(messages[index].get("role", "")).strip() == "tool" and str(
                messages[index - 1].get("role", "")
            ).strip() not in {"assistant", "tool"}:
                orphan_tool_head += 1
                break
        if agent._estimate_request_input_tokens(messages, tools=None) > agent._context_budget_tokens:
            over_budget += 1

        messages.append({"role": "assistant", "content": f"A{step:03d} " + "a" * DEEP_ASSISTANT_CHARS})
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{step:03d}",
                "content": f"T{step:03d} " + "t" * DEEP_TOOL_RESULT_CHARS,
            }
        )

    return {
        "no_user_message": no_user_message,
        "empty_history": empty_history,
        "orphan_tool_head": orphan_tool_head,
        "over_budget": over_budget,
        "first_failure_step": first_failure_step,
        "steps": DEEP_TURN_STEPS,
    }


# --------------------------------------------------------------------------------------
# Board images: never billed as text, never carried forward once superseded
# --------------------------------------------------------------------------------------
# Measured at the shipped grid size (64x64) and MULTIMODAL_UPSCALE=4, which renders a
# 256x256 PNG: a sparse board base64s to ~2336 chars, a busy one to ~11016. Under the old
# estimator (json.dumps of the whole request, billed at 3 chars/token) those cost 802 and
# 3695 "tokens" each, against a real vision cost of ~256. Use the busy figure — it is the
# one that made a handful of boards crowd real reasoning out of the trim budget.
BUSY_IMAGE_B64_CHARS = 11016
IMAGE_TURNS = 12


def _image_part(chars: int = BUSY_IMAGE_B64_CHARS) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * chars}}


def _image_user_message(turn: int, chars: int = BUSY_IMAGE_B64_CHARS) -> dict[str, Any]:
    """A user message shaped exactly like `_build_user_message` builds one."""
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": f"U{turn:03d} " + "u" * 300},
            _image_part(chars),
        ],
    }


def _count_images(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            total += sum(
                1 for part in content if isinstance(part, dict) and part.get("type") == "image_url"
            )
    return total


def _identity(message: dict[str, Any]) -> str:
    """Stable per-message key, invariant under the mutation we are looking for.

    Simulated messages start with a unique tag (U000 / A000.0 / T000.0). Compaction notes all
    start with the same literal, so they carry a monotonic `#n` — without it note #3 and note #4
    would share a key and a rewrite would be indistinguishable from a new note.
    """
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                return str(part.get("text", ""))[:8]
        return "?"
    text = str(content or "")
    return text[:24] if text.startswith("[compacted history]") else text[:8]


def _serialize(message: dict[str, Any]) -> str:
    return json.dumps(message, sort_keys=True, default=str)


def simulate_with_images(module) -> dict[str, Any]:
    """Replay turns whose board prompts carry a real-sized image, as the shipped agent does.

    The invariant under test is PREFIX STABILITY, not token count. vLLM's prefix cache matches an
    exact token prefix, so any message that is rewritten after it has already been sent forces a
    full re-prefill of everything after it. We learned this the expensive way: an earlier version
    replaced superseded board images with a text marker, which mutated each message as it aged and
    collapsed the prefix cache hit rate from 63.3% to 35.4%, costing 20% of all actions.

    So: history may GROW and messages may be DROPPED, but a message that survives must be
    byte-identical to the version already sent.
    """
    agent = module.ToolAgent()
    system = {"role": "system", "content": "SYSTEM " + "s" * 4000}
    history: list[dict[str, Any]] = []

    seen: dict[str, str] = {}
    mutated = 0
    mutation_example = ""
    over_budget = 0
    no_user_message = 0

    for turn in range(IMAGE_TURNS):
        user = _image_user_message(turn)
        messages = agent._trim_messages_for_context([system, *history, user], tools=None, preserve_recent=1)

        # Every message going out must match how it went out before, if it went out before.
        for message in messages:
            key, blob = _identity(message), _serialize(message)
            if key in seen and seen[key] != blob:
                mutated += 1
                if not mutation_example:
                    mutation_example = key
            seen[key] = blob

        if agent._estimate_request_input_tokens(messages, tools=None) > agent._context_budget_tokens:
            over_budget += 1
        if not any(str(m.get("role", "")).strip() == "user" for m in messages):
            no_user_message += 1

        # Tool results are sized to the real 1024-token cap so this simulation actually reaches
        # the trim ceiling — otherwise it would never exercise compaction and the checks below
        # would pass vacuously.
        messages.append({"role": "assistant", "content": f"A{turn:03d} " + "a" * 600})
        messages.append(
            {"role": "tool", "tool_call_id": f"call_{turn:03d}", "content": f"T{turn:03d} " + "t" * 4000}
        )
        history = module.ToolAgent._persistent_history_messages(agent, messages, tools=None)

    return {
        "mutated_messages": mutated,
        "mutation_example": mutation_example,
        "images_in_final_history": _count_images(history),
        "over_budget": over_budget,
        "no_user_message": no_user_message,
        "history_messages": len(history),
        "notes_in_history": sum(1 for m in history if module._is_compaction_note(m)),
        "compactions": module._CONTEXT_TRIM_STATS["compactions"],
        "trims": module._CONTEXT_TRIM_STATS["trims"],
    }


def main() -> int:
    _bootstrap()

    print(f"\n[simulation: {TURNS} turns, context window {TEST_CONTEXT_WINDOW}]")

    control = simulate(_load_module("1.0"))
    shipped = simulate(_load_module(None))
    deeper = simulate(_load_module("0.4"))

    def brief(result: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in result.items() if k not in {"stats", "summary"}}

    print(f"  control  (low-water 1.0): {brief(control)}")
    print(f"  shipped  (low-water 0.6): {brief(shipped)}")
    print(f"  deeper   (low-water 0.4): {brief(deeper)}")

    print("\n[invariants — must hold in every arm]")
    for name, result in (("control", control), ("shipped", shipped), ("deeper", deeper)):
        check(
            f"{name}: no request exceeds the context budget",
            result["over_budget"] == 0,
            f"max {result['max_tokens']} vs budget {result['budget']}",
        )
        check(f"{name}: history always starts on a user role", result["bad_leading_role"] == 0)
        check(f"{name}: newest user message is never dropped", result["dropped_newest"] == 0)
        # The 2026-08-03 regression, as a test. A tool-calling turn has exactly one user
        # message; the trimmer used to drop it and then wipe the all-assistant/tool
        # remainder, leaving a system-only request that Qwen's template rejects with
        # "No user query found in messages." 1854 turns died that way and the run scored
        # 0.00. Every request must keep a user anchor no matter how deep the turn runs.
        check(
            f"{name}: no request is ever left without a user message",
            result["no_user_message"] == 0,
            f"{result['no_user_message']} system-only requests",
        )
        check(
            f"{name}: history is never trimmed away entirely",
            result["empty_history"] == 0,
            f"{result['empty_history']} requests reduced to system-only",
        )
        check(
            f"{name}: no orphaned tool result survives a trim",
            result["orphan_tool_head"] == 0,
            f"{result['orphan_tool_head']} requests with a tool result whose call was dropped",
        )

    print("\n[deep single turn — the regime that scored 0.00 on 2026-08-03]")
    for name, low_water in (("control", "1.0"), ("shipped", None), ("deeper", "0.4")):
        deep = simulate_deep_turn(_load_module(low_water))
        check(
            f"{name}: a {deep['steps']}-step turn never loses its user anchor",
            deep["no_user_message"] == 0,
            f"{deep['no_user_message']} system-only requests"
            + (f", first at tool-step {deep['first_failure_step']}" if deep["first_failure_step"] is not None else ""),
        )
        check(f"{name}: a deep turn never trims history to nothing", deep["empty_history"] == 0)
        check(f"{name}: a deep turn never orphans a tool result", deep["orphan_tool_head"] == 0)
        check(
            f"{name}: a deep turn stays inside the context budget",
            deep["over_budget"] == 0,
            f"{deep['over_budget']} over-budget requests",
        )

    print("\n[the point of the change]")
    # The control arm trims to just-fit, so once the window is full the prefix moves on
    # essentially every turn.
    check(
        "control arm shifts its prefix on nearly every turn",
        control["shifts"] >= TURNS * 0.5,
        f"{control['shifts']} shifts in {TURNS} turns",
    )
    ratio = control["shifts"] / max(1, shipped["shifts"])
    check(
        "hysteresis cuts prefix shifts by >=2x",
        ratio >= 2.0,
        f"{control['shifts']} -> {shipped['shifts']} shifts ({ratio:.1f}x fewer)",
    )
    # A trim frees (1-w) x budget, so shifts should fall roughly in proportion to 1/(1-w).
    # Asserting the ordering (not a fitted constant) keeps this robust to the message sizes
    # chosen above while still catching a hysteresis that silently stopped scaling.
    check(
        "a lower low-water mark shifts the prefix strictly less often",
        deeper["shifts"] < shipped["shifts"] < control["shifts"],
        f"1.0: {control['shifts']}  0.6: {shipped['shifts']}  0.4: {deeper['shifts']}",
    )

    print("\n[instrumentation — without this a null A/B result is uninterpretable]")
    print(f"  control: {control['summary']}")
    print(f"  shipped: {shipped['summary']}")

    # The counter that decides whether a run is worth analysing at all. If the offline shape
    # never reaches the ceiling, `trims=0` in both arms and the prefix-cache numbers are
    # measuring something other than the change under test.
    check(
        "a run that reaches the ceiling reports trims > 0",
        control["stats"]["trims"] > 0 and shipped["stats"]["trims"] > 0,
        f"control {control['stats']['trims']}, shipped {shipped['stats']['trims']}",
    )
    for name, result in (("control", control), ("shipped", shipped)):
        stats = result["stats"]
        check(
            f"{name}: every call is accounted for as a fit or a trim",
            stats["calls"] == stats["fits"] + stats["trims"],
            f"calls={stats['calls']} fits={stats['fits']} trims={stats['trims']}",
        )
        check(
            f"{name}: trimming reduces tokens",
            stats["tokens_after"] < stats["tokens_before"] and stats["blocks_dropped"] > 0,
            f"{stats['tokens_before']} -> {stats['tokens_after']} tokens, "
            f"{stats['blocks_dropped']} blocks",
        )
    # The counters must be able to tell the arms apart on their own, or they add nothing.
    check(
        "the counters separate the arms without reference to the prefix cache",
        shipped["stats"]["trims"] < control["stats"]["trims"],
        f"trims: control {control['stats']['trims']} vs shipped {shipped['stats']['trims']}",
    )
    # Trim depth is the mechanism itself: the control returns to ~the budget, the shipped arm
    # to ~60% of it. This is what buys the turns of prefix stability between trims.
    budget = shipped["budget"]
    control_after = control["stats"]["tokens_after"] / max(1, control["stats"]["trims"])
    shipped_after = shipped["stats"]["tokens_after"] / max(1, shipped["stats"]["trims"])
    check(
        "trim depth matches the low-water mark",
        shipped_after < 0.8 * control_after,
        f"post-trim tokens: control {control_after:.0f} ({control_after / budget:.0%} of budget), "
        f"shipped {shipped_after:.0f} ({shipped_after / budget:.0%})",
    )
    check(
        "the stat line is greppable and carries the arm",
        all(token in shipped["summary"] for token in ("taaf.ctxtrim:", "low_water=0.60", "trims=")),
        shipped["summary"][:60] + "...",
    )

    # The run must actually emit the line unprompted; the counters are useless if nothing
    # reaches the kernel log.
    import io
    from contextlib import redirect_stdout

    emitting = _load_module("1.0", log_every="5")
    captured = io.StringIO()
    with redirect_stdout(captured):
        simulate(emitting)
    emitted = [ln for ln in captured.getvalue().splitlines() if ln.startswith("taaf.ctxtrim:")]
    check(
        "the periodic stat line is printed during a run",
        len(emitted) > 0,
        f"{len(emitted)} lines at log_every=5",
    )

    print("\n[control arm is a faithful reproduction of the old behaviour]")
    # Guards the A/B: if "1.0" did not restore trim-to-just-fit, the control arm would be
    # measuring something that never shipped.
    module = _load_module("1.0")
    check(
        "low-water 1.0 disables hysteresis",
        module._CONTEXT_TRIM_LOW_WATER == 1.0,
        f"_CONTEXT_TRIM_LOW_WATER={module._CONTEXT_TRIM_LOW_WATER}",
    )
    module = _load_module(None, wide_history=False)
    check(
        "shipped default is 0.6",
        module._CONTEXT_TRIM_LOW_WATER == 0.6,
        f"_CONTEXT_TRIM_LOW_WATER={module._CONTEXT_TRIM_LOW_WATER}",
    )
    check(
        "persistent-history LOW matches the previous fixed window",
        module._PERSISTENT_HISTORY_ASSISTANT_TURNS_LOW == 30,
        f"LOW={module._PERSISTENT_HISTORY_ASSISTANT_TURNS_LOW} "
        f"HIGH={module._PERSISTENT_HISTORY_ASSISTANT_TURNS_HIGH}",
    )

    print("\n[board images are not billed as text]")
    module = _load_module(None)
    text_only = {"role": "user", "content": "U000 " + "u" * 300}
    with_image = _image_user_message(0)
    tokens_text = module._estimate_tokens([text_only])
    tokens_image = module._estimate_tokens([with_image])
    naive = (len(_image_part()["image_url"]["url"]) + 2) // 3
    check(
        "an image costs its vision-token price, not its base64 length",
        tokens_image - tokens_text <= module._IMAGE_TOKEN_COST + 64,
        f"text {tokens_text} -> with image {tokens_image} "
        f"(+{tokens_image - tokens_text}, cap {module._IMAGE_TOKEN_COST}); "
        f"billing the base64 as text would have charged ~{naive}",
    )
    check(
        "the old base64-as-text accounting is gone",
        tokens_image < naive / 4,
        f"{tokens_image} vs {naive} under the previous estimator",
    )
    # The estimator must still see everything that is NOT an image, or a long tool result
    # could slip past the budget.
    big_text = {"role": "user", "content": "x" * 9000}
    check(
        "non-image content is still measured in full",
        module._estimate_tokens([big_text]) >= 2900,
        f"{module._estimate_tokens([big_text])} tokens for 9000 chars",
    )

    print("\n[summarising compaction — history is digested, not deleted]")
    module = _load_module(None)
    dropped_sample = [
        {"role": "assistant", "content": "thinking about it"},
        {"role": "tool", "content": '{"action_display": "LEFT", "repeat_state": true, "level": 1}'},
        {"role": "tool", "content": '{"action_display": "MOUSE(row=4, col=7)", "level_completed": true}'},
    ]
    note = module._compaction_digest(dropped_sample, index=1)
    check("a digest is produced from dropped exchanges", note is not None)
    body = str(note["content"])
    check("the note is user-role so it survives the anchor logic", note["role"] == "user", str(note["role"]))
    check("it is recognisable as a note", module._is_compaction_note(note))
    check(
        "it names the actions that were taken",
        "LEFT" in body and "MOUSE(row=4, col=7)" in body,
        body[:90],
    )
    check("it reports that repeats bought nothing", "repeat_state" in body)
    check("it reports the level completion", "completed a level" in body)
    check("empty input produces no note", module._compaction_digest([], index=1) is None)

    images = simulate_with_images(module)
    check(
        "compaction fires whenever the trimmer drops something",
        images["trims"] > 0 and images["compactions"] > 0,
        f"trims={images['trims']} compactions={images['compactions']}",
    )
    check(
        "the notes region stays bounded",
        images["notes_in_history"] <= module._COMPACTION_MAX_NOTES,
        f"{images['notes_in_history']} notes, cap {module._COMPACTION_MAX_NOTES}",
    )

    print("\n[prefix stability — the invariant that protects the vLLM prefix cache]")
    images = simulate_with_images(_load_module(None))
    print(f"  {IMAGE_TURNS} turns with real-sized board images: {images}")
    # THE REGRESSION THIS GUARDS. An earlier version rewrote each board image into a text marker
    # as the message aged, so a message sent as `text + image` at turn N went out as
    # `text + marker` at turn N+1. vLLM matches an exact token prefix, so that invalidated the
    # cache every turn: prefix hit 63.3% -> 35.4%, decode 265 -> 241 tok/s, actions 1999 -> 1604.
    # History may grow and old blocks may be dropped; a surviving message must never change.
    check(
        "no message is ever rewritten after it has been sent",
        images["mutated_messages"] == 0,
        f"{images['mutated_messages']} mutated"
        + (f", first at {images['mutation_example']}" if images["mutation_example"] else ""),
    )
    check(
        "image-bearing turns still respect the context budget",
        images["over_budget"] == 0,
        f"{images['over_budget']} over-budget requests",
    )
    check(
        "image-bearing turns keep their user anchor",
        images["no_user_message"] == 0,
        f"{images['no_user_message']} system-only requests",
    )

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
