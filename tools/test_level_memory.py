"""Does the shipped `level-memory` arm keep what the model learned across a terminal event?

Run: `python tools/test_level_memory.py`. No GPU, no model, no network.

Stock `_update_summarized_knowledge_from_step_summary` clears six of the seven carried-knowledge
keys on every level-up and every GAME_OVER. The arm keeps the mechanics across a level-up, keeps
everything but the failed plan across a GAME_OVER, and tags each kept item in the prompt until
the model rewrites it.

That is a property of three small methods, so it is checked here exactly, against BOTH trees:
the generated corvid tree must keep, and the untouched stock tree must wipe. A test that passes
on stock would prove nothing about the arm.

The methods live in a module that cannot be imported without the serving stack, so this lifts
them out by AST -- the same approach as test_history_compaction.py.
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AGENT_REL = Path("src") / "ARC3-Inference" / "inference" / "agent" / "tool_agent.py"
ARM_TREE = REPO / "notebooks" / "corvid-source" / AGENT_REL
STOCK_TREE = REPO / "notebooks" / "taaf-source-stock" / AGENT_REL

ok = fail = 0


def chk(label, cond, detail=""):
    global ok, fail
    print(f"  [{'ok' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if cond:
        ok += 1
    else:
        fail += 1


MODULE_FUNCS = {"_normalize_summary_text", "_extract_labeled_blocks", "_extract_scientist_note",
                "_empty_world_model"}
METHODS = {"_update_summarized_knowledge_from_assistant",
           "_update_summarized_knowledge_from_step_summary",
           "_summarized_knowledge_lines"}
AGENT_CLASSES = {"ToolAgent"}


def load_pieces(path: Path) -> type:
    """Exec only the carried-knowledge methods out of one tree's tool_agent.py."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_body: list[ast.stmt] = []
    method_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in MODULE_FUNCS:
            module_body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in AGENT_CLASSES:
            method_nodes.extend(item for item in node.body
                                if isinstance(item, ast.FunctionDef) and item.name in METHODS)
    missing = METHODS - {n.name for n in method_nodes}
    if missing:
        raise SystemExit(f"{path} is missing method(s): {sorted(missing)}")
    stub = ast.ClassDef(name="Stub", bases=[], keywords=[], body=method_nodes,
                        decorator_list=[], type_params=[])
    module = ast.Module(body=[*module_body, stub], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict = {"os": os, "Any": object}
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102
    stub_cls = namespace["Stub"]
    stub_cls.empty_world_model = staticmethod(namespace["_empty_world_model"])
    return stub_cls


def fresh(cls):
    agent = cls()
    agent._summarized_knowledge = cls.empty_world_model()
    agent._last_step_summary = None
    return agent


NOTE = (
    "World model: pushing a block moves it two cells until a wall\n"
    "Goal model: cover every yellow target with a block\n"
    "Action model: ACTION1 up, ACTION2 down, ACTION3 left, ACTION4 right\n"
    "Recent findings: the left wall stops the block early\n"
    "Open questions: what does the red cell do\n"
    "Plan: push the top block right twice\n"
    "Cross-level notes: levels reuse the push mechanic\n"
)


def after(cls, *summaries, note=NOTE):
    agent = fresh(cls)
    agent._update_summarized_knowledge_from_assistant(note)
    for summary in summaries:
        agent._last_step_summary = summary
        agent._update_summarized_knowledge_from_step_summary()
    return agent


def rendered(agent) -> str:
    return "\n".join(agent._summarized_knowledge_lines())


LEVEL_UP = {"level_transition": True}
GAME_OVER = {"game_over": True}
RUN_COMPLETE = {"run_complete": True, "level_transition": True}
MOVED = {"board_changed": True}

print("=== the arm must actually be present in the generated tree, and absent from stock")
arm_text = ARM_TREE.read_text(encoding="utf-8")
stock_text = STOCK_TREE.read_text(encoding="utf-8")
chk("generated tree carries the arm", "Arm `level-memory`" in arm_text)
chk("stock tree does not", "Arm `level-memory`" not in stock_text)

Arm = load_pieces(ARM_TREE)
Stock = load_pieces(STOCK_TREE)

print("\n=== control: stock wipes the mechanics, which is the defect")
s = after(Stock, LEVEL_UP)
chk("stock level-up clears the world model", s._summarized_knowledge["world_model"] == "")
items = [ln for ln in rendered(s).splitlines() if ln.startswith("- ") and not ln.startswith("- Revise")]
chk("stock level-up keeps only cross-level notes",
    len(items) == 1 and items[0].startswith("- Cross-level notes: "), rendered(s))
s = after(Stock, GAME_OVER)
chk("stock GAME_OVER clears the world model of a level it is about to replay",
    s._summarized_knowledge["world_model"] == "")

print("\n=== level-up: keep the mechanics, drop what belonged to the old layout")
a = after(Arm, LEVEL_UP)
k = a._summarized_knowledge
chk("world, goal and action model survive",
    all(k[key] for key in ("world_model", "goal_model", "action_model")))
chk("findings, questions and plan are cleared",
    not any(k[key] for key in ("recent_findings", "open_questions", "current_plan")))
chk("cross-level notes survive, as in stock", bool(k["cross_level_notes"]))
text = rendered(a)
chk("the three kept models are tagged as carried",
    text.count("[carried across level-up; re-verify on the current board]") == 3, text)
chk("cross-level notes are NOT tagged -- they are meant to carry", "- Cross-level notes: " in text)
chk("the prompt block header is unchanged",
    text.startswith("Working world model carried from earlier turns:"))

print("\n=== the tag drops the moment the model rewrites an item")
a._update_summarized_knowledge_from_assistant("World model: blocks now slide until blocked\n")
text = rendered(a)
chk("rewritten world model is untagged", "- World model: blocks now slide until blocked" in text, text)
chk("goal model, still the carried text, keeps its tag",
    "- Goal model [carried across level-up; re-verify on the current board]: " in text)

print("\n=== GAME_OVER replays the same level: only the failed plan goes")
a = after(Arm, GAME_OVER)
k = a._summarized_knowledge
chk("plan is cleared", k["current_plan"] == "")
chk("everything else survives", all(k[key] for key in (
    "world_model", "goal_model", "action_model", "recent_findings", "open_questions",
    "cross_level_notes")))
chk("the five kept items are tagged GAME_OVER",
    rendered(a).count("[carried across GAME_OVER; re-verify on the current board]") == 5, rendered(a))

print("\n=== boundaries")
a = after(Arm, RUN_COMPLETE)
chk("run_complete (even with a level transition) wipes exactly as stock",
    not any(a._summarized_knowledge[key] for key in (
        "world_model", "goal_model", "action_model", "recent_findings", "open_questions",
        "current_plan")))
chk("run_complete leaves no tag", "[carried across" not in rendered(a))
a = after(Arm, MOVED)
chk("a non-terminal step changes nothing and tags nothing",
    a._summarized_knowledge["current_plan"] and "[carried across" not in rendered(a))
a = after(Arm, LEVEL_UP, GAME_OVER)
chk("a GAME_OVER after an un-rewritten level-up re-tags the survivors as GAME_OVER",
    "[carried across level-up" not in rendered(a)
    and rendered(a).count("[carried across GAME_OVER;") == 3, rendered(a))
a = after(Arm, LEVEL_UP)
a._summarized_knowledge = Arm.empty_world_model()
chk("a new session starts untagged and empty", rendered(a) == "")
a = after(Arm, LEVEL_UP, note="Plan: probe the top-left object\n")
chk("a level-up with no mechanics written carries nothing to tag",
    rendered(a) == "" and not a._summarized_knowledge.get("_level_memory_carried"))

print(f"\n{ok} ok, {fail} failed")
sys.exit(1 if fail else 0)
