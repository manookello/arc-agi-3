"""Validate `corvid-arc3-solver.ipynb` before it costs Kaggle GPU time.

A compile-only pass is not enough for this notebook. The rename moved the framework package from
`taaf` to `corvid`, but `deploy_target.pkl` and `benchmark_initial.pkl` still name `taaf.*` modules
internally. If the alias in cell 10 is wrong, the run dies at the unpickle -- after the ~20 minute
vLLM install, before a single action is played, and only a full Kaggle run would tell us. So this
actually loads both pickles through the notebook's own alias code.

What it checks:
  1. every code cell compiles (including the top-level `await`)
  2. kernel-metadata.json and the notebook's own DATASET_SOURCES agree
  3. the bundle marker the notebook looks for exists in the source tree
  4. setup_commands.json reads exactly the env vars the notebook exports
  5. both pickles load against `notebooks/corvid-source/` through the alias shim
  6. the wall-clock guard is live in both submission and interactive modes

Run: python kaggle_submission_corvid/_local_validate.py
"""
from __future__ import annotations

import ast
import importlib.abc
import importlib.machinery
import json
import pathlib
import pickle
import re
import sys
import textwrap
import types

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
NB = HERE / "corvid-arc3-solver.ipynb"
METADATA = HERE / "kernel-metadata.json"
BUNDLE = REPO_ROOT / "notebooks" / "corvid-source"

# Which solver arms the bundle was built with. Read from the same place rebrand_corvid.py and
# bundle_source.py read it, so the three cannot disagree about what is in the tree.
sys.path.insert(0, str(REPO_ROOT / "tools"))
from rebrand_corvid import ACTIVE_ARMS, ALL_PATCHES  # noqa: E402

# Read the builder's own constant rather than restating it here: the point of the check is
# that the notebook agrees with the builder, which is worthless if the two numbers are typed
# out separately.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_notebook import N_PASSES  # noqa: E402

failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {label}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


def cell_sources(nb: dict) -> list[tuple[str, str]]:
    out = []
    for cell in nb["cells"]:
        source = cell["source"]
        out.append((cell.get("cell_type", ""), "".join(source) if isinstance(source, list) else source))
    return out


def check_schedule(joined: str) -> list[tuple[str, bool, str]]:
    """Run the notebook's own budget arithmetic against both queue shapes.

    This is the guard that decides whether the last wave of games finishes inside the notebook's
    wall clock. It is trivially wrong in ways that only show up on a 9-hour scored rerun, so the
    block is extracted from the built notebook and executed here against a 25-game interactive
    queue and the 110-game rerun queue.
    """
    block = re.search(r"^SOFT_END_MARGIN_S = .*?^    \)\n", joined, re.M | re.S)
    if block is None:
        return [("wall-clock guard block is extractable", False, "pattern did not match")]
    source = block.group(0)

    import datetime as _dt
    import time as _time
    import types as _types

    import os as _os

    results = []
    # (label, submission mode, game count, expected waves, expect per-game clamped)
    #
    # Three shapes, not two. An interactive Save & Run spends the weekly GPU quota, so its
    # budget is capped separately -- a run killed part-way leaves no completed version to
    # submit. The scored rerun must still see the full 32400 s, and the assertion that it
    # does is the one that protects the score.
    # Read the cap out of the built notebook rather than restating it, so the assertion cannot
    # drift from the value that ships. 0 means "no cap": the interactive run then gets the deploy
    # target's own 7920 s per game and is directly comparable to corvid_rebrand_control.
    cap_match = re.search(r'INTERACTIVE_BUDGET_S = float\(os\.environ\.get\(\s*'
                          r'"CORVID_INTERACTIVE_BUDGET_S",\s*([0-9.]+)\)\)', source)
    cap = float(cap_match.group(1)) if cap_match else -1.0
    interactive_label = (f"interactive queue capped to {cap:.0f}s to fit the GPU quota"
                         if cap > 0 else
                         "interactive queue UNCAPPED: full budget, comparable to the control")
    # The queue is n_games * n_passes tasks, not n_games: solver._run_games creates one per
    # game-run. Counting games alone undercounted the waves by exactly n_passes, so a 3-pass
    # run was sized as 1 wave and kept the full 7920s per game -- it fit only because the 9 h
    # budget had headroom. The multi-pass shapes below are here so that cannot come back.
    for label, true_submission, games, passes, waves, clamped in [
        (interactive_label, False, 25, 1, 1, cap > 0),
        ("scored 25-game rerun keeps the full budget", True, 25, 1, 1, False),
        ("110-game rerun queue is clamped to fit 4 waves", True, 110, 1, 4, True),
        ("3-pass interactive queue counts 75 runs, not 25", False, 25, 3, 3, cap > 0),
        ("4-pass interactive queue counts 100 runs and clamps", False, 25, 4, 4, True),
        # Phase 0's real shape: 13 games x 5 passes = 65 runs / 28 slots = 3 waves, the SAME
        # wave count as the 25x3 control, so each game gets the same per-game budget the control
        # ran at. That comparability is the point of the shape -- per-game budget drives actions
        # per game, and actions per game drives every downstream metric.
        ("phase 0: 13 games x 5 passes fits in 3 waves", False, 13, 5, 3, cap > 0),
    ]:
        solver = _types.SimpleNamespace(concurrency=28, max_runtime_s_per_game=7920.0)
        bm = _types.SimpleNamespace(solver=solver, games=[None] * games, n_passes=passes)
        target = _types.SimpleNamespace(max_runtime_s=32400.0)
        # Setup measured at ~450 s on the real hardware (vLLM ready at t=378 s).
        start = _time.time() - 450.0
        env = {"bm": bm, "target": target, "NOTEBOOK_START_EPOCH": start, "time": _time,
               "os": _os, "TRUE_SUBMISSION": true_submission,
               "datetime": _dt.datetime, "timedelta": _dt.timedelta, "print": lambda *a, **k: None}
        try:
            exec(source, env)  # noqa: S102 -- executing our own generated cell is the point
        except Exception as exc:  # noqa: BLE001
            results.append((label, False, f"{type(exc).__name__}: {exc}"))
            continue

        fitted = solver.max_runtime_s_per_game
        was_clamped = fitted < 7920.0
        if was_clamped != clamped:
            results.append((label, False, f"budget {fitted:.0f}s, expected clamped={clamped}"))
            continue
        # The last wave must finish inside the soft end, with the margin still intact.
        effective = env["budget"]
        finish = 450.0 + waves * fitted
        deadline = effective - min(600.0, effective / 2)
        ok = finish <= deadline + 1.0
        results.append((label, ok, f"{waves} waves x {fitted:.0f}s ends at {finish:.0f}s "
                                   f"vs soft end {deadline:.0f}s (budget {effective:.0f}s)"))

    # The cap must never reach a scored run, whatever the env var says.
    solver = _types.SimpleNamespace(concurrency=28, max_runtime_s_per_game=7920.0)
    bm = _types.SimpleNamespace(solver=solver, games=[None] * 110)
    target = _types.SimpleNamespace(max_runtime_s=32400.0)
    env = {"bm": bm, "target": target, "NOTEBOOK_START_EPOCH": _time.time() - 450.0,
           "time": _time, "os": _os, "TRUE_SUBMISSION": True, "datetime": _dt.datetime,
           "timedelta": _dt.timedelta, "print": lambda *a, **k: None}
    try:
        exec(source, env)  # noqa: S102
        results.append(("the interactive cap cannot touch a scored rerun",
                        env["budget"] == 32400.0, f"budget {env['budget']:.0f}s"))
    except Exception as exc:  # noqa: BLE001
        results.append(("the interactive cap cannot touch a scored rerun", False, repr(exc)))
    return results


def time_budget_block_present() -> bool:
    """Whether the `time-budget` arm's block is in the bundle, for the arm-off assertion."""
    source_file = BUNDLE / "src" / "ARC3-Inference" / "inference" / "agent" / "tool_agent.py"
    if not source_file.is_file():
        return False
    return re.search(r"^        remaining_s = None\n", source_file.read_text(encoding="utf-8"), re.M) is not None


def check_time_budget_line() -> list[tuple[str, bool, str]]:
    """Execute the patched budget block from the bundle's tool_agent.py against stub inputs.

    The model only learns it is on a clock from this line, and the block sits inside a large method
    that is expensive to import. Extracting and running it is cheap, and catches the two ways it
    silently does nothing: a payload whose timing keys are absent, and arithmetic that divides by
    zero on the very first turn.
    """
    source_file = BUNDLE / "src" / "ARC3-Inference" / "inference" / "agent" / "tool_agent.py"
    if not source_file.is_file():
        return [("tool_agent.py present in the bundle", False, str(source_file))]
    text = source_file.read_text(encoding="utf-8")
    block = re.search(r"^        remaining_s = None\n.*?^            \)\n", text, re.M | re.S)
    if block is None:
        return [("time-budget block is present and extractable", False, "pattern did not match")]
    source = textwrap.dedent(block.group(0))

    results = []
    for label, summary, expect_line in [
        ("time budget renders mid-game",
         {"time_remaining_seconds": 3600.0, "run_elapsed_seconds": 4320.0}, True),
        ("time budget is silent before the first action", {}, False),
        ("time budget survives a payload with no timing keys",
         {"board_changed": True}, False),
    ]:
        env = {"previous_step_summary": summary, "lines": []}
        try:
            exec(source, env)  # noqa: S102 -- running our own generated block is the point
        except Exception as exc:  # noqa: BLE001
            results.append((label, False, f"{type(exc).__name__}: {exc}"))
            continue
        rendered = [line for line in env["lines"] if "Time budget" in line]
        ok = bool(rendered) == expect_line
        results.append((label, ok, rendered[0][:70] if rendered else "no line emitted"))
    return results


def load_pickles_through_alias() -> str:
    """Replay the notebook's alias, then load both pickles. Returns a one-line summary."""

    class StubLoader(importlib.abc.Loader):
        def create_module(self, spec):
            module = types.ModuleType(spec.name)
            module.__path__ = []
            return module

        def exec_module(self, module):
            pass

    class StubFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            # imageio is a diagnostics-only dependency present on Kaggle, absent here.
            if fullname.split(".")[0] == "imageio":
                return importlib.machinery.ModuleSpec(fullname, StubLoader(), is_package=True)
            return None

    sys.meta_path.insert(0, StubFinder())
    sys.path.insert(0, str(BUNDLE / "src" / "corvid-framework" / "src"))
    sys.path.insert(0, str(BUNDLE / "src" / "ARC3-Inference"))
    # The pickles were written on Linux and carry PosixPath instances.
    pathlib.PosixPath = pathlib.WindowsPath

    import corvid  # noqa: F401
    import corvid.benchmark  # noqa: F401
    import corvid.deploy_kaggle  # noqa: F401
    import corvid.game  # noqa: F401
    import corvid.game_api  # noqa: F401
    import corvid.solver  # noqa: F401

    for name, module in list(sys.modules.items()):
        if name == "corvid" or name.startswith("corvid."):
            sys.modules["taaf" + name[len("corvid"):]] = module

    target = pickle.loads((BUNDLE / "deploy_target.pkl").read_bytes())
    bm = pickle.loads((BUNDLE / "benchmark_initial.pkl").read_bytes())
    return (
        f"target.max_runtime_s={target.max_runtime_s:.0f}s  "
        f"solver.concurrency={bm.solver.concurrency}  "
        f"solver.max_runtime_s_per_game={bm.solver.max_runtime_s_per_game:.0f}s"
    )


def main() -> int:
    print(f"{NB.name}")
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = cell_sources(nb)
    code = [src for kind, src in cells if kind == "code"]
    joined = "\n".join(code)
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))

    for i, source in enumerate(code):
        try:
            compile(source, f"cell{i}", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            ok, detail = True, ""
        except SyntaxError as exc:
            ok, detail = False, str(exc)
        if not ok:
            check(f"code cell {i} compiles", False, detail)
    check(f"all {len(code)} code cells compile", not failures)

    declared = re.search(r"DATASET_SOURCES\s*=\s*(\[[^\]]*\])", joined)
    check("notebook declares DATASET_SOURCES", declared is not None)
    if declared:
        in_notebook = set(ast.literal_eval(declared.group(1)))
        in_metadata = set(metadata["dataset_sources"])
        check("notebook and kernel-metadata dataset_sources agree",
              in_notebook == in_metadata, f"{sorted(in_notebook)} vs {sorted(in_metadata)}")

    marker = re.search(r'DATASET_BUNDLE_MARKER\s*=\s*"([^"]+)"', joined)
    check("notebook declares a bundle marker", marker is not None)
    if marker:
        check(f"source tree contains {marker.group(1)}", (BUNDLE / marker.group(1)).is_file())

    setup = (BUNDLE / "setup_commands.json").read_text(encoding="utf-8")
    exported = set(re.findall(r'env\["(CORVID_[A-Z_]+)"\]', joined)) | set(
        re.findall(r'"(CORVID_[A-Z_]+)":', joined))
    consumed = set(re.findall(r"CORVID_[A-Z_]+", setup))
    check("setup_commands.json reads only env vars the notebook exports",
          consumed <= exported, f"unexported: {sorted(consumed - exported)}")
    check("no TAAF_ env vars survive", "TAAF_" not in joined and "TAAF_" not in setup)

    check("pickle alias registered before the unpickle",
          joined.index('sys.modules["taaf"') < joined.index("deploy_target.pkl"))
    check("wall-clock guard is not gated on interactive mode",
          "SOFT_END_MARGIN_S" in joined
          and not re.search(r"if not TRUE_SUBMISSION:\s*\n\s*budget = ", joined))
    for label, ok, detail in check_schedule(joined):
        check(label, ok, detail)

    # The thinking cap is read at module import time by tool_agent.py, which the unpickle pulls in via
    # inference.framework.solver. Set it before the setup loop and setup_commands.json overwrites it
    # with 0; set it after the unpickle and the module already cached 0. Either way the run looks
    # completely normal and the lever silently does nothing, so assert the ordering explicitly.
    def cell_of(needle: str) -> int:
        return next((i for i, src in enumerate(code) if needle in src), -1)

    setup_cell = cell_of('json.loads((BUNDLE_DIR / "setup_commands.json")')
    cap_cell = cell_of('os.environ["LOCAL_ANALYZER_MAX_OUTPUT"]')
    pickle_cell = cell_of("deploy_target.pkl")
    check("thinking cap is set at all", cap_cell >= 0)
    # Pin the value, not just the placement -- and pin the thing that made a cap dangerous.
    #
    # This assertion used to demand "0". That was the right guard while the cap was coupled to the
    # context budget: 2500 shrank context_budget_tokens via tool_agent.py's
    # `reply_reserve_tokens = max_output_tokens or 512`, collapsing the prefix cache 36.1% -> 21.7%
    # and taking levels 26 -> 13. Arm `output-cap` (2026-08-25) removes the coupling instead of
    # tiptoeing around it, so the guard changes shape rather than being deleted: a cap is allowed,
    # but ONLY together with the decoupling patch. A cap without it is the regressed configuration.
    cap_value = re.search(r'os\.environ\["LOCAL_ANALYZER_MAX_OUTPUT"\]\s*=\s*"(\d+)"', joined)
    check("thinking cap back to 0 (server default, matches control)",
          cap_value is not None and cap_value.group(1) == "0",
          f"found {cap_value.group(1) if cap_value else 'no assignment'}")

    # Arm `no-thinking`. The failure this guards against is the arm silently not
    # being applied: tool_agent.py reads the flag at MODULE level, so an override
    # set after the unpickle does nothing and the run looks completely normal
    # while testing the control.
    think = re.search(r'os\.environ\["LOCAL_ANALYZER_ENABLE_THINKING"\]\s*=\s*"(\w+)"', joined)
    want_thinking = "false" if "no-thinking" in ACTIVE_ARMS else "true"
    check(f"thinking flag matches ACTIVE_ARMS (want {want_thinking!r})",
          think is not None and think.group(1) == want_thinking,
          f"found {think.group(1) if think else 'no assignment'}")
    check("context window left at the control's 32768",
          "LOCAL_ANALYZER_CONTEXT_WINDOW" not in joined,
          "raising it collapsed the prefix cache to 0.0% and cost 42% of actions")

    tool_agent_src = (BUNDLE / "src" / "ARC3-Inference" / "inference" / "agent"
                      / "tool_agent.py").read_text(encoding="utf-8")
    # The bundle must contain exactly the patches ACTIVE_ARMS selects -- no more, no fewer.
    # This used to assert "pure stock" by testing a single line of tool_agent.py, which said
    # nothing about the other four policy files: three solver.py patches passed it untouched.
    # Drive it off the patch table instead, so a new arm cannot be invisible to the validator.
    # Two arms that rewrite the same stock span are mutually exclusive (rebrand_corvid.py refuses to
    # apply both: the second anchor no longer matches). When the active one owns the span, "stock at
    # this anchor" cannot hold for the inactive one -- `level-memory` and `memory-supervisor` both
    # replace _update_summarized_knowledge_from_step_summary. Not leaking in still must hold.
    active_anchors = {(relpath, anchor): arm
                      for arm, _, relpath, anchor, _ in ALL_PATCHES if arm in ACTIVE_ARMS}
    for arm, name, relpath, anchor, replacement in ALL_PATCHES:
        src = (BUNDLE / relpath).read_text(encoding="utf-8")
        if arm in ACTIVE_ARMS:
            check(f"arm `{arm}` patch `{name}` is in the bundle",
                  replacement in src, f"{relpath} does not carry it")
        elif (relpath, anchor) in active_anchors:
            check(f"inactive arm `{arm}` patch `{name}` stayed out "
                  f"(span owned by active `{active_anchors[(relpath, anchor)]}`)",
                  replacement not in src, f"{relpath} carries the inactive replacement")
        else:
            check(f"inactive arm `{arm}` patch `{name}` stayed out",
                  replacement not in src and anchor in src,
                  f"{relpath} is not stock at this anchor")
    if "vision-8x" in ACTIVE_ARMS:
        # Patch text being present is not the same as the renderer producing the right
        # image. `motion-channel` was present and correct in the bundle and still got
        # discarded by a whitelist for a whole 2h12m run. Check the output, not the source.
        import base64
        import io

        vp = BUNDLE / "src/ARC3-Inference/inference/agent/vision_context.py"
        # The stubs must not outlive this block: the pickle check further down
        # imports the real `inference.framework`, and a leftover placeholder
        # `inference` module makes it fail with "is not a package".
        _names = ("inference", "inference.agent", "inference.agent.runtime_state")
        _saved = {n: sys.modules.get(n) for n in _names}
        stub = types.ModuleType("inference.agent.runtime_state")
        stub.Frame = object
        sys.modules.setdefault("inference", types.ModuleType("inference"))
        sys.modules.setdefault("inference.agent", types.ModuleType("inference.agent"))
        sys.modules["inference.agent.runtime_state"] = stub
        vns: dict = {}
        exec(compile(vp.read_text(encoding="utf-8"), str(vp), "exec"), vns)  # noqa: S102
        frame = types.SimpleNamespace(
            grid=[[(r * 7 + c * 3) % 16 for c in range(64)] for r in range(64)])
        try:
            from PIL import Image

            url = vns["frame_to_png_data_url"](frame, upscale=8)
            img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
            px = img.load()
            check("vision-8x: a 64x64 board renders to exactly 512x512",
                  img.size == (512, 512), str(img.size))
            check("vision-8x: grid lines land on both axes",
                  px[7, 3] == (128, 128, 128) and px[3, 7] == (128, 128, 128),
                  f"{px[7, 3]} / {px[3, 7]}")
            check("vision-8x: cell interiors keep their palette colour",
                  px[3, 3] == vns["ARC_COLOR_MAP"][0], str(px[3, 3]))
            check("vision-8x: identical boards render identically (MM cache needs this)",
                  url == vns["frame_to_png_data_url"](frame, upscale=8))
            # v20 imported ImageDraw and died on `cannot import name '_Ink' from
            # 'PIL._typing'` -- once per game, every render raising, 0 actions in
            # 12.6 seconds. The analyzer runs with the vLLM site-packages overlay
            # on PYTHONPATH and the Pillow it finds there cannot satisfy that
            # import. This check cannot run in that environment, so it asserts the
            # only thing it can: nothing but `Image` is imported.
            bad = [f"{p.relative_to(BUNDLE)}:{m.lineno}"
                   for p in BUNDLE.rglob("*.py")
                   for m in ast.walk(ast.parse(p.read_text(encoding="utf-8"), str(p)))
                   if isinstance(m, ast.ImportFrom) and (m.module or "").startswith("PIL")
                   and any(a.name != "Image" for a in m.names)]
            check("vision-8x: nothing but PIL.Image is imported", not bad, "; ".join(bad))
        except ImportError:
            print("  [skip] PIL unavailable locally; vision-8x render not exercised")
        finally:
            for _n, _m in _saved.items():
                if _m is None:
                    sys.modules.pop(_n, None)
                else:
                    sys.modules[_n] = _m

    # setup_commands.json is a FROZEN pre-generated copy of inference/framework/kaggle.py, and it
    # is what Kaggle executes; kaggle.py itself is never imported there. The `mtp-spec` patch first
    # targeted kaggle.py and was a complete no-op on Kaggle -- v14's log printed the unpatched
    # launcher and never contained the word "speculative". Assert the marker reaches the file that
    # actually runs, so a mis-targeted runtime arm fails here instead of costing a run.
    setup_src = (BUNDLE / "setup_commands.json").read_text(encoding="utf-8")

    # A patch here injects Python into a heredoc, inside a shell command, inside JSON. A syntax
    # error would surface only on Kaggle, ~17 minutes into a run. Compile it here instead.
    setup_commands = json.loads(setup_src)
    for index, command in enumerate(setup_commands):
        heredoc = re.search(r"<<'PYSETUP'\n(.*?)\nPYSETUP", command, re.S)
        if not heredoc:
            continue
        try:
            compile(heredoc.group(1), f"setup_commands[{index}]", "exec")
            check(f"setup_commands[{index}] embedded python compiles", True)
        except SyntaxError as exc:
            check(f"setup_commands[{index}] embedded python compiles", False,
                  f"line {exc.lineno}: {exc.msg}")

    # `reasoning-effort` is read per-request in openai_compat, which IS imported live from the
    # bundle -- unlike kaggle.py. Assert the whole chain anyway: notebook exports the var, the
    # payload builder reads that exact name, and the value matches the arm.
    compat_path = BUNDLE / "src" / "ARC3-Inference" / "inference" / "utils" / "openai_compat.py"
    compat_text = compat_path.read_text(encoding="utf-8")
    effort_active = "reasoning-effort" in ACTIVE_ARMS
    check("payload builder reads LOCAL_ANALYZER_REASONING_EFFORT" if effort_active
          else "payload builder is stock: no reasoning_effort key",
          ('os.environ.get("LOCAL_ANALYZER_REASONING_EFFORT"' in compat_text) == effort_active,
          "the arm's patch did not reach openai_compat.py")
    want_effort = "low" if effort_active else ""
    effort = re.search(r'os\.environ\["LOCAL_ANALYZER_REASONING_EFFORT"\]\s*=\s*"(\w*)"', joined)
    check(f"notebook exports reasoning_effort={want_effort!r}",
          effort is not None and effort.group(1) == want_effort,
          f"found {effort.group(1) if effort else 'no assignment'}")
    if effort_active:
        check("reasoning_effort is set before the unpickle",
              cap_cell >= setup_cell >= 0 and cap_cell < pickle_cell,
              "same module-import ordering as the thinking flag")

    # Computing a field is not the same as the model seeing it. `_compact_action_result` builds a
    # NEW dict from a fixed whitelist, so a field added to the solver payload is dropped unless it
    # is named there too. v18 burned 2h12m with `moved` computed and silently discarded, and came
    # back a null repeat of the baseline. Assert the whole chain: computed in the solver, admitted
    # by the whitelist, and described to the model in the prompt.
    if "motion-channel" in ACTIVE_ARMS:
        solver_src = (BUNDLE / "src" / "ARC3-Inference" / "inference" / "framework"
                      / "solver.py").read_text(encoding="utf-8")
        prompts_src = (BUNDLE / "src" / "ARC3-Inference" / "inference" / "agent"
                       / "prompts.py").read_text(encoding="utf-8")
        check("motion: solver computes `moved`", '"moved": _motion_between(' in solver_src)
        check("motion: the model payload whitelist admits `moved`",
              '"moved": payload.get("moved")' in tool_agent_src,
              "_compact_action_result is a whitelist, not a passthrough -- the field is dropped")
        check("motion: batched actions are paired with their motion",
              'final_payload["moved"]' in solver_src,
              "final_payload copies only the last action, so a batch would report one line")
        check("motion: the prompt tells the model the field exists",
              "moved']" in prompts_src or '`moved`' in prompts_src)

    RUNTIME_MARKERS = {"serving-v31": "--no-enable-chunked-prefill",
                       "analyzer-temp-03": "'LOCAL_ANALYZER_TEMPERATURE': '0.3'"}
    for arm, marker in RUNTIME_MARKERS.items():
        present = marker in setup_src
        check(f"arm `{arm}` reaches setup_commands.json (the file Kaggle runs)",
              present == (arm in ACTIVE_ARMS),
              f"marker {marker!r} present={present} but arm active={arm in ACTIVE_ARMS} -- "
              "patching kaggle.py does not change the run")

    # The whole chain, so a rename upstream cannot silently orphan the override.
    check("the flag the arm sets is the one the analyzer reads",
          '_get_env_bool("LOCAL_ANALYZER_ENABLE_THINKING"' in tool_agent_src,
          "read at module level, hence the ordering assertions below")
    check("the flag reaches the request payload",
          "thinking=bool(_LOCAL_ANALYZER_ENABLE_THINKING)" in tool_agent_src,
          "tool_agent -> openai_compat chat_template_kwargs.enable_thinking")
    compat_src = (BUNDLE / "src" / "ARC3-Inference" / "inference" / "utils"
                  / "openai_compat.py").read_text(encoding="utf-8")
    # The last hop for BOTH thinking flags. Asserted semantically rather than as one literal line:
    # the `reasoning-effort` arm rewrites this statement to build the dict first and add a second
    # key, so pinning the old text would fail on a change that is actually correct.
    check("payload sets chat_template_kwargs.enable_thinking",
          '"enable_thinking": bool(thinking)' in compat_src
          and 'payload["chat_template_kwargs"]' in compat_src,
          "the last hop; without it the flag is inert")
    check("thinking cap comes after the setup loop",
          cap_cell >= setup_cell >= 0
          and (cap_cell > setup_cell
               or code[cap_cell].index('os.environ["LOCAL_ANALYZER_MAX_OUTPUT"]')
               > code[setup_cell].index('json.loads((BUNDLE_DIR / "setup_commands.json")')),
          f"cap in cell {cap_cell}, setup loop in cell {setup_cell}")
    check("thinking cap comes before the unpickle", 0 <= cap_cell < pickle_cell,
          f"cap in cell {cap_cell}, unpickle in cell {pickle_cell}")
    # Inverted on purpose. The cut to 300s went 32 -> 264 timeouts and 14.5% -> 40.0% of game time
    # lost, so the assertion is now that no override survives and upstream's 900s stands.
    # Matches an assignment, not a mention: the notebook carries a comment explaining why the
    # override is gone, and a bare substring test flags its own documentation.
    check("analyzer timeout left at upstream 900s",
          re.search(r"^\s*[\w.]*analyzer_timeout\s*=", joined, re.M) is None)

    # The time-budget line belongs to the `time-budget` arm, which is off while we isolate
    # memory-supervisor. Only assert it when the arm that installs it is actually active.
    if "time-budget" in ACTIVE_ARMS:
        for label, ok, detail in check_time_budget_line():
            check(label, ok, detail)
    else:
        check("time-budget arm off: block correctly absent from the bundle",
              not time_budget_block_present())
    check("run labels rebranded", 'bm.label = "corvid"' in joined)

    # n_passes decides whether a run is a measurement or a coin flip: at 1 pass the per-game
    # score delta has sd 3.73 and the offline verdict was wrong on 3 of 3 comparisons. Assert
    # the built value matches the builder's constant, so a silent revert to upstream's 1 shows
    # up here instead of in a run nobody can read.
    n_passes_match = re.search(
        r"^\s*bm\.n_passes\s*=\s*1 if TRUE_SUBMISSION else (\d+)\s*$", joined, re.M)
    check("bm.n_passes is set exactly once", n_passes_match is not None
          and len(re.findall(r"^\s*bm\.n_passes\s*=", joined, re.M)) == 1)
    # The load-bearing half: extra passes are an offline measurement device and would gut a
    # scored rerun by dividing the per-game budget by the wave count. A scored run must play
    # one pass, whatever the interactive value is.
    check("a scored rerun is pinned to one pass",
          "bm.n_passes = 1 if TRUE_SUBMISSION else" in joined)
    if n_passes_match:
        built = int(n_passes_match.group(1))
        check("built n_passes matches the builder constant", built == N_PASSES,
              f"notebook {built}, builder {N_PASSES}")
        for label, games, passes, budget in [
            ("interactive 25-game queue fits", 25, built, 32400.0),
            ("phase 0 13-game queue fits at the control's per-game budget", 13, built, 32400.0),
            ("scored 110-game rerun still gets a full-length per-game budget", 110, 1, 32400.0),
        ]:
            waves = -(-(games * passes) // 28)
            per_game = (budget - 600.0) / waves
            ok = waves * per_game <= budget - 600.0 + 1.0 and per_game >= 2000.0
            check(label, ok,
                  f"{games * passes} runs / 28 slots = {waves} wave(s) x {per_game:.0f}s")
        # What the guard would have done to a scored rerun WITHOUT the pin, so the reason the
        # pin exists stays visible rather than becoming folklore.
        bad_waves = -(-(110 * built) // 28)
        print(f"         (without the submission pin a scored rerun would be "
              f"{110 * built} runs / {bad_waves} waves x "
              f"{(32400.0 - 600.0) / bad_waves:.0f}s per game)")
        if built == 1:
            print("         NOTE: n_passes=1 is a smoke-test shape, not a measurement")
    check("header does not claim the upstream solver as ours",
          "Tufa Labs" in "\n".join(src for kind, src in cells if kind == "markdown"))

    try:
        summary = load_pickles_through_alias()
        check("both pickles load through the alias shim", True)
        print(f"         {summary}")
    except Exception as exc:  # noqa: BLE001 -- any failure here is a build failure
        check("both pickles load through the alias shim", False, f"{type(exc).__name__}: {exc}")

    print()
    if failures:
        print("FAILURES: " + ", ".join(failures))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
