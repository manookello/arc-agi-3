"""Does the shipped history-compaction arm actually preserve the cached prefix?

Run: `python tools/test_history_compaction.py`. No GPU, no model, no network.

The arm's whole claim is a string property, not a score: the digest may only ever
grow at its end, so the previous turn's rendered `[system][digest]` stays a prefix
of this turn's and vLLM's prefix cache survives. Front-eviction breaks that on
every trim, which is the measured 36.1%-against-71% gap this arm exists to close.

That property is checkable exactly, offline, with no model in the loop -- so it is
checked here rather than inferred from a run. Four arms have now shipped a
mechanism that moved as designed while the outcome did not follow; the least we
can do is prove the mechanism is the one we described.

The code lives in `notebooks/corvid-source/.../tool_agent.py` as a generated
patch, inside a module that cannot be imported without the serving stack, so this
lifts the pure pieces out by AST -- the same approach as test_novelty_gate.py.
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOL_AGENT = (REPO / "notebooks" / "corvid-source" / "src" / "ARC3-Inference"
              / "inference" / "agent" / "tool_agent.py")

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


MODULE_FUNCS = {"_get_env_bool", "_get_env_int", "_strip_think_tags", "_normalize_message_content"}
# Module constants the extracted functions close over.
MODULE_CONSTS = {"_THINK_TAG_RE"}
METHODS = {
    "_take_oldest_history_block",
    "_absorb_into_compaction",
    "_compaction_pinned_message",
    "_without_pinned_digest",
    "_drop_oldest_history_block",
    "_drop_until_first_user_message",
    "_trim_messages_for_context",
}


def load_pieces(path: Path) -> tuple[dict, type]:
    """Exec only the compaction-relevant names out of the generated tool_agent."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_body: list[ast.stmt] = []
    method_nodes: list[ast.stmt] = []

    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name)
            and (t.id.startswith("_COMPACTION_") or t.id in MODULE_CONSTS)
            for t in node.targets
        ):
            module_body.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in MODULE_FUNCS:
            module_body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "ToolAgent":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in METHODS:
                    method_nodes.append(item)

    found = {n.name for n in method_nodes}
    missing = METHODS - found
    if missing:
        raise SystemExit(f"generated tree is missing method(s): {sorted(missing)}")

    stub = ast.ClassDef(
        name="Stub", bases=[], keywords=[], body=method_nodes,
        decorator_list=[], type_params=[],
    )
    module = ast.Module(body=[*module_body, stub], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict = {"os": os, "re": __import__("re"), "Any": object}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace, namespace["Stub"]


def make_agent(cls, ns, budget=400):
    agent = cls()
    agent._compaction_lines = []
    agent._compaction_chars = 0
    agent._compaction_frozen = False
    agent._context_budget_tokens = budget
    # Stand in for the real estimator: proportional to characters, same shape.
    agent._estimate_request_input_tokens = lambda messages, tools=None: sum(
        len(str(m.get("content", ""))) for m in messages
    ) // 4
    return agent


def turn(i, wm):
    """One assistant turn carrying a world-model line, plus its user prompt."""
    return [
        {"role": "user", "content": f"Turn {i}. " + ("board detail " * 40)},
        {"role": "assistant", "content": f"World model: {wm}\nsome other prose {i}"},
    ]


def render(messages):
    return "".join(str(m.get("content", "")) for m in messages)


SYSTEM = {"role": "system", "content": "SYSTEM PROMPT " * 5}

print("=== the arm must actually be present in the generated tree")
if not TOOL_AGENT.is_file():
    raise SystemExit(f"missing generated file: {TOOL_AGENT}")
text = TOOL_AGENT.read_text(encoding="utf-8")
chk("_COMPACTION_HEADER is in the tree", "_COMPACTION_HEADER" in text)
chk("the control eviction path is still reachable", "if not _COMPACTION_ENABLED:" in text)
chk("the digest freezes rather than truncating", "_compaction_frozen = True" in text)

ns, Stub = load_pieces(TOOL_AGENT)
HEADER = ns["_COMPACTION_HEADER"]
MAX_CHARS = ns["_COMPACTION_MAX_CHARS"]

print("\n=== the digest is append-only, which is the entire mechanism")
agent = make_agent(Stub, ns)
history: list[dict] = []
prefixes: list[str] = []
for i in range(12):
    history.extend(turn(i, f"level {i} rule guess"))
    out = agent._trim_messages_for_context([SYSTEM, *history])
    history = out[1:]
    pinned = agent._compaction_pinned_message()
    if pinned:
        prefixes.append(pinned["content"])

chk("compaction actually engaged", len(prefixes) > 1, f"{len(prefixes)} digests rendered")
append_only = all(b.startswith(a) for a, b in zip(prefixes, prefixes[1:]))
chk("every digest extends the previous one", append_only)
grew = prefixes[-1] != prefixes[0]
chk("the digest really grew (not a trivial pass)", grew,
    f"{len(prefixes[0])} -> {len(prefixes[-1])} chars")

print("\n=== the pinned prefix is stable, so the KV cache behind it survives")
agent2 = make_agent(Stub, ns)
history = []
rendered: list[str] = []
for i in range(12):
    history.extend(turn(i, f"level {i} rule guess"))
    out = agent2._trim_messages_for_context([SYSTEM, *history])
    history = out[1:]
    if len(out) > 1 and str(out[1].get("content", "")).startswith(HEADER):
        rendered.append(render(out[:2]))
stable = all(b.startswith(a) for a, b in zip(rendered, rendered[1:]))
chk("[system][digest] is a growing prefix across turns", stable,
    f"{len(rendered)} trims compared")

print("\n=== the control path would NOT have that property (the arm is doing something)")
os.environ["LOCAL_ANALYZER_COMPACTION"] = "0"
ns_off, StubOff = load_pieces(TOOL_AGENT)
os.environ.pop("LOCAL_ANALYZER_COMPACTION", None)
chk("env override reaches the generated constant", ns_off["_COMPACTION_ENABLED"] is False)
agent3 = make_agent(StubOff, ns_off)
history = []
control: list[str] = []
for i in range(12):
    history.extend(turn(i, f"level {i} rule guess"))
    out = agent3._trim_messages_for_context([SYSTEM, *history])
    history = out[1:]
    control.append(render(out))
control_stable = all(b.startswith(a) for a, b in zip(control, control[1:]))
chk("control eviction breaks the prefix at least once", not control_stable,
    "this is the 36.1% cache in one line")
chk("control never pins a digest", not any(c.startswith(HEADER) for c in control))

print("\n=== the digest freezes instead of truncating from the front")
agent4 = make_agent(Stub, ns)
agent4._compaction_lines = ["- World model: " + "x" * 200]
agent4._compaction_chars = MAX_CHARS - 10
before = list(agent4._compaction_lines)
agent4._absorb_into_compaction([
    {"role": "assistant", "content": "World model: this one will not fit at all " * 5}
])
chk("overflow sets the freeze flag", agent4._compaction_frozen is True)
chk("nothing was dropped from the front", agent4._compaction_lines == before)
agent4._absorb_into_compaction([{"role": "assistant", "content": "World model: later note"}])
chk("a frozen digest stays byte-identical", agent4._compaction_lines == before)

print("\n=== a digest that survives into persistent history is never doubled")
agent5 = make_agent(Stub, ns)
agent5._compaction_lines = ["- World model: earlier finding"]
agent5._compaction_chars = 30
pinned = agent5._compaction_pinned_message()
out = agent5._trim_messages_for_context([SYSTEM, pinned, *turn(99, "fresh")])
digests = [m for m in out if str(m.get("content", "")).startswith(HEADER)]
chk("exactly one digest in the rendered messages", len(digests) == 1, f"found {len(digests)}")

print("\n=== only world-model lines are kept, so the digest is never larger than the loss")
agent6 = make_agent(Stub, ns)
agent6._absorb_into_compaction([
    {"role": "user", "content": "World model: a user must not be absorbed"},
    {"role": "tool", "content": "World model: nor a tool result"},
    {"role": "assistant", "content": "chatter with no prefix at all"},
    {"role": "assistant", "content": "Plan: press ACTION3 twice\nunprefixed tail"},
])
joined = " ".join(agent6._compaction_lines)
chk("user messages are not absorbed", "a user must not be absorbed" not in joined)
chk("tool results are not absorbed", "nor a tool result" not in joined)
chk("unprefixed assistant prose is not absorbed", "chatter with no prefix" not in joined)
chk("prefixed assistant lines are absorbed", "Plan: press ACTION3 twice" in joined)
chk("unprefixed tail of a kept message is dropped", "unprefixed tail" not in joined)

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
