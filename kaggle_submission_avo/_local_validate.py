"""Dry-run the AVO notebook locally, before spending a Kaggle GPU session.

`kaggle_submission_llm/_syntax_check.py` can only `compile()` its cells because
its runtime needs the GPU and 36GB of weights. This one goes considerably
further: the only part of the notebook that genuinely needs a GPU is the vLLM
server, and that speaks an ordinary HTTP wire protocol, so it can be replaced by
`_stub_server.py` and everything else executed for real.

What this actually runs:
  1. `compile()` on every code cell.
  2. The inlined `AGENT_SOURCE` is byte-compared against the repo -- the notebook
     cannot silently disagree with `agent/avo/`.
  3. `kernel-metadata.json` is cross-checked against the paths the cells look for.
  4. The notebook's real config / runtime / source cells are executed.
  5. The notebook's real *play* cell is executed against bundled offline games and
     the stub server, which exercises the loop, the play server, the verifier, the
     supervisor, and the RHAE calculation.
  6. The notebook's `game_score` is checked against `run_offline_test.game_score`.

Usage:  python kaggle_submission_avo/_local_validate.py
"""

import json
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[0]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

NOTEBOOK = HERE / "avo-arc3-solver.ipynb"
METADATA = HERE / "kernel-metadata.json"
ENV_DIR = REPO / "data" / "environment_files"

failures: list[str] = []
notes: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not ok:
        failures.append(label)
    return ok


def code_cells(nb) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def main() -> int:
    if not NOTEBOOK.exists():
        print(f"No notebook at {NOTEBOOK}. Run build_notebook.py first.")
        return 1

    # Imported up front, deliberately. Executing the notebook's source cell puts
    # its own `agent/` package on sys.path[0], which shadows the repo's and makes
    # `agent.classical_loop` unimportable from then on. Harmless on Kaggle, where
    # nothing competes -- but it has to be resolved before the exec happens.
    from run_offline_test import game_score as reference_score  # noqa: E402
    from kaggle_submission_avo.build_notebook import AGENT_MODULES  # noqa: E402

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = code_cells(nb)
    print(f"\n=== 1. Compile ({len(cells)} code cells)")
    for i, src in enumerate(cells):
        try:
            compile(src, f"<cell {i}>", "exec")
            check(f"cell {i} compiles ({len(src):,} chars)", True)
        except SyntaxError as exc:
            check(f"cell {i} compiles", False, f"{exc}")

    print("\n=== 2. Inlined agent source matches the repo")
    ns: dict = {}
    source_cell = next(c for c in cells if c.startswith("# Agent source"))
    exec(source_cell, ns)
    agent_source = ns["AGENT_SOURCE"]
    check("all modules present", set(agent_source) == set(AGENT_MODULES),
          f"{len(agent_source)} inlined")

    # AGENT_MODULES is hand-maintained, so "matches AGENT_MODULES" cannot catch a
    # module missing from AGENT_MODULES itself -- which is exactly how planner.py
    # was nearly shipped absent, failing on import 20 minutes into a GPU session.
    # Derive the requirement from the imports instead.
    missing = []
    for path in (REPO / "agent" / "avo").glob("*.py"):
        rel = f"agent/avo/{path.name}"
        if rel not in agent_source:
            missing.append(rel)
    check("every agent/avo module is inlined", not missing,
          f"absent from the notebook: {missing}" if missing else "nothing left behind")

    # Resolve each relative import against its own package, not a fixed one:
    # `from .grid_utils import` means agent/ inside agent/board_view.py and
    # agent/avo/ inside agent/avo/wmlib.py.
    imported = set()
    for rel, src in agent_source.items():
        pkg = rel.rsplit("/", 1)[0]                      # e.g. "agent/avo"
        parent = pkg.rsplit("/", 1)[0] if "/" in pkg else ""
        for m in re.findall(r"^\s*from \.(?!\.)(\w+) import", src, re.M):
            imported.add(f"{pkg}/{m}.py")
        for m in re.findall(r"^\s*from \.\.(\w+) import", src, re.M):
            imported.add(f"{parent}/{m}.py" if parent else f"{m}.py")
    unresolved = sorted(m for m in imported if m not in agent_source)
    check("every relative import resolves inside the bundle", not unresolved,
          f"unresolved: {unresolved}" if unresolved else f"{len(imported)} checked")
    drifted = [rel for rel in agent_source
               if (REPO / rel).read_text(encoding="utf-8") != agent_source[rel]]
    check("no drift from repo", not drifted, f"drifted: {drifted}" if drifted else "byte-identical")

    print("\n=== 3. Metadata")
    meta = json.loads(METADATA.read_text(encoding="utf-8"))
    joined = "\n".join(cells)
    check("internet disabled", meta["enable_internet"] is False)
    check("gpu enabled", meta["enable_gpu"] is True)
    check("competition attached", "arc-prize-2026-arc-agi-3" in meta["competition_sources"])
    check("code_file matches", meta["code_file"] == NOTEBOOK.name, meta["code_file"])
    for source in meta["dataset_sources"]:
        slug = source.split("/")[-1]
        check(f"dataset {slug} is actually used", slug in joined)
    check("qwen model attached", any("qwen" in m.lower() for m in meta["model_sources"]))
    check("no TAAF/corvid source import",
          "corvid-framework" not in joined and "ARC3-Inference" not in joined)

    # Kaggle-only paths cannot be exercised locally, so pin them against the arm
    # that is known to run. Getting any of these wrong costs a whole submission:
    # version 1 of this notebook died in 6 seconds on the wrong wheelhouse path.
    print("\n=== 3b. Kaggle paths match the arm that actually runs")
    classical = (REPO / "kaggle_submission" / "build_notebook.py").read_text(encoding="utf-8")
    for label, needle in [
        ("competition dir", "/kaggle/input/competitions/arc-prize-2026-arc-agi-3"),
        ("wheelhouse subdir", "arc_agi_3_wheels"),
        ("wheel distribution name", '"arc-agi"'),
        ("rerun env var", "KAGGLE_IS_COMPETITION_RERUN"),
        ("environment_files subdir", "environment_files"),
    ]:
        check(f"{label} matches classical arm", needle in joined and needle in classical, needle)

    print("\n=== 4. Execute config / runtime / source cells")
    from _stub_server import StubServer, message, tool_call  # noqa: E402

    scratch = HERE / "_validate_scratch"
    ns = {"__name__": "__nb__"}
    try:
        exec(compile(cells[0], "<cell 0>", "exec"), ns)
        # Redirect /kaggle/working before anything writes to it.
        ns["WORKING"] = scratch
        scratch.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(cells[1:5], start=1):  # runtime, AGENT_SOURCE, write+import, vllm
            exec(compile(src, f"<cell {i}>", "exec"), ns)
        check("cells 0-4 execute", True)
    except Exception:
        check("cells 0-4 execute", False, traceback.format_exc(limit=3).replace("\n", " | ")[:300])
        return report()

    check("IS_KAGGLE is False locally", ns["IS_KAGGLE"] is False)
    check("serving setup skipped locally", ns.get("SETUP_ENV") == {})

    # The arm is the experiment. A notebook that says "control" in its build
    # script and runs the planner anyway would silently confound the draw.
    from kaggle_submission_avo.build_notebook import PLANNER_ARM  # noqa: E402

    check(f"notebook arm matches PLANNER_ARM={PLANNER_ARM}",
          ns.get("PLANNER") is PLANNER_ARM,
          f"notebook resolved PLANNER={ns.get('PLANNER')}")
    check("planner default is baked in, not left to the environment",
          "__PLANNER_DEFAULT__" not in joined,
          "placeholder must be substituted at build time")

    from kaggle_submission_avo.build_notebook import PROBE_MODE  # noqa: E402

    check(f"notebook mode matches PROBE_MODE={PROBE_MODE}",
          ns.get("PROBE") is PROBE_MODE,
          f"notebook resolved PROBE={ns.get('PROBE')}")
    check("probe default is baked in", "__PROBE_DEFAULT__" not in joined)
    if PROBE_MODE:
        m = re.search(r"MAX_ACTIONS_PER_GAME = (\d+)\n\s+SEGMENT_ACTIONS", joined)
        budget = int(m.group(1)) if m else 10**6
        check("probe truncates the run",
              budget <= 10 and "game_ids[:1]" in joined,
              f"1 game, {budget} actions -- a probe that quietly plays 25 games is not a probe")

    # The fix for seven dead sessions. LIBRARY_PATH is what ld consults for
    # -l<name>; Corvid sets it in its first cell and AVO never did, which is the
    # only environment difference between a startup that works and one that dies
    # on `cannot find -lcuda`.
    check("CUDA driver is on the linker path before setup runs",
          "/usr/local/nvidia/lib64" in joined and 'os.environ["LIBRARY_PATH"]' in joined,
          "matches kaggle_submission_corvid/corvid-arc3-solver.ipynb cell 2")
    lib_at = next((i for i, s in enumerate(cells) if 'os.environ["LIBRARY_PATH"]' in s), 10**6)
    setup_at = next((i for i, s in enumerate(cells) if "setup_commands.json" in s), 10**6)
    check("LIBRARY_PATH is set before the setup subprocess", lib_at < setup_at,
          f"LIBRARY_PATH in cell {lib_at}, setup in cell {setup_at}")
    check("serving reuses Corvid's proven script, not a reimplementation",
          "setup_commands.json" in joined and "vllm.entrypoints.openai.api_server" not in joined,
          "version 3 reimplemented it and died on flashinfer -lcuda")
    # Version 4 ran the right script the wrong way: `bash -lc` is a login shell,
    # which resets the environment and loses the CUDA driver stub's library path,
    # so flashinfer's JIT failed to link. Corvid uses shell=True (i.e. sh -c).
    # Four sessions died because vLLM chose FLASHINFER and could not build it.
    # The ordering that cost five sessions: vLLM must measure free GPU memory
    # before arc_agi / the agent package are resident, or it picks cudagraph
    # shapes whose flashinfer kernels are not prebuilt and fails to compile them.
    def first_cell_with(*needles) -> int:
        for i, src in enumerate(cells):
            if any(n in src for n in needles):
                return i
        return 10**6

    vllm_at = first_cell_with("setup_commands.json")
    heavy_at = first_cell_with("import arc_agi", "from agent.avo", "AGENT_SOURCE = ")
    check("vLLM starts before anything heavy is imported",
          vllm_at < heavy_at,
          f"vLLM in cell {vllm_at}, first heavy import in cell {heavy_at}")
    check("setup runs under sh -c, not a login shell",
          "bash\", \"-lc\"" not in joined and "bash -lc" not in joined
          and "shell=True" in joined,
          "a login shell re-initialises the env and breaks flashinfer's link step")
    check("agent package imported", "play_game_avo" in ns and "AvoConfig" in ns)
    check("agent written to disk", (Path(ns["AGENT_ROOT"]) / "agent" / "avo" / "loop.py").exists())

    print("\n=== 5. Execute the play cell against stub server + real games")

    script = [
        "python -c \"print(open('actions.txt').read())\"",
        "python play.py ACTION1",
        "python play.py NOT_AN_ACTION",
        "python play.py ACTION2",
        "python -c \"import wmlib; print(wmlib.load().summary())\"",
    ]

    def responder(n, messages):
        if n < len(script):
            return message(f"step {n}", [tool_call(script[n], f"c{n}")])
        return message("done")

    with StubServer(responder) as stub:
        # Point the notebook's own play cell at bundled games and the stub.
        import arc_agi

        real_get = arc_agi.Arcade.get_environments
        arc_agi.Arcade.get_environments = lambda self: real_get(self)[:2]

        # `COMPETITION_DIR / "environment_files"` must land on the bundled games.
        ns["COMPETITION_DIR"] = ENV_DIR.parent
        ns["find_input"] = lambda *a: ENV_DIR
        ns["SERVED_MODEL_NAME"] = "stub"
        ns["VLLM_BASE_URL"] = stub.base_url
        ns["MAX_ACTIONS_PER_GAME"] = 4
        ns["SEGMENT_ACTIONS"] = 2
        ns["PLAY_DEADLINE"] = time.time() + 240

        play_cell = next(c for c in cells if c.startswith("# Play every game"))
        try:
            exec(compile(play_cell, "<play cell>", "exec"), ns)
            check("play cell executes", True)
        except Exception:
            check("play cell executes", False,
                  traceback.format_exc(limit=4).replace("\n", " | ")[:400])
        finally:
            arc_agi.Arcade.get_environments = real_get

        results = ns.get("results", [])
        check("games were played", len(results) > 0, f"{len(results)} game(s)")
        if results:
            r = results[0]
            check("actions were spent", r.actions_taken > 0, f"{r.actions_taken} actions")
            check("bad action cost nothing",
                  r.actions_taken <= ns["MAX_ACTIONS_PER_GAME"],
                  f"{r.actions_taken} <= {ns['MAX_ACTIONS_PER_GAME']}")
            check("evidence recorded", len(r.plays) == r.actions_taken)
            # Policy-aware, both ways. On the `no_world_model` rung the verifier is
            # deliberately disabled, so a non-zero count would mean the control arm
            # is quietly paying for verification it is supposed to be without --
            # which would make it not a control.
            if ns.get("POLICY") == "no_world_model":
                check("verifier is OFF on the control rung", r.wm_checks == 0,
                      f"{r.wm_checks} checks")
            else:
                check("world model was checked", r.wm_checks > 0, f"{r.wm_checks} checks")
            check("actions_per_level populated", bool(r.actions_per_level), str(r.actions_per_level))
            check("result serializes", isinstance(json.dumps(r.to_dict()), str))
        check("stub received tool schema",
              stub.requests and stub.requests[0]["tools"][0]["function"]["name"] == "shell")
        check("board reached the model",
              any("y00" in str(m.get("content", ""))
                  for m in stub.requests[0]["messages"]))

        # The vision chain, asserted end to end.
        #
        # Computing a field is not the same as the model seeing it, and that
        # distinction has already cost two GPU runs: `mtp-spec` patched a frozen
        # copy of a module, and `motion-channel` computed `moved` in the solver
        # where a whitelist silently dropped it. v18 ran 2h12m and tested nothing.
        # So check the payload the server actually received, not the code path.
        parts = [p
                 for req in stub.requests
                 for m in req["messages"]
                 if isinstance(m.get("content"), list)
                 for p in m["content"]]
        images = [p for p in parts if p.get("type") == "image_url"]
        check("an IMAGE reached the model", bool(images), f"{len(images)} image part(s)")
        check("it is a PNG data URL",
              all(p["image_url"]["url"].startswith("data:image/png;base64,") for p in images))
        check("text and image ride in one message",
              any(any(p.get("type") == "text" for p in m["content"])
                  and any(p.get("type") == "image_url" for p in m["content"])
                  for req in stub.requests
                  for m in req["messages"]
                  if isinstance(m.get("content"), list)))
        check("the image is LAST in its message (prefix-cache ordering)",
              all(m["content"][-1].get("type") == "image_url"
                  for req in stub.requests
                  for m in req["messages"]
                  if isinstance(m.get("content"), list)
                  and any(p.get("type") == "image_url" for p in m["content"])))
        # A base64 blob pasted into a text part would be prefilled as text: all the
        # cost of an image with none of the MM-cache benefit.
        check("no base64 leaked into a text part",
              not any("base64," in str(p.get("text", ""))
                      for p in parts if p.get("type") == "text"))

        # Protocol invariant. Metering truncates a turn after the first play call,
        # and every tool_call the model made still has to be answered or the NEXT
        # request is rejected outright -- a failure that would only show up as the
        # segment dying, ~25 minutes into a GPU session.
        unanswered = []
        for req in stub.requests:
            answered = {m.get("tool_call_id") for m in req["messages"]
                        if m.get("role") == "tool"}
            for m in req["messages"]:
                for tc in (m.get("tool_calls") or []):
                    if tc.get("id") not in answered:
                        unanswered.append(tc.get("id"))
        check("every tool_call was answered", not unanswered,
              f"{len(unanswered)} unanswered" if unanswered else "none missing")
        # The prompt the server actually received must agree with how the loop
        # actually behaves. A harness that meters actions while telling the agent
        # they are free is overruling its own instructions.
        system_sent = next((m["content"] for m in stub.requests[0]["messages"]
                            if m.get("role") == "system"), "")
        metered = bool(ns.get("METER_ACTIONS"))
        check("the prompt's turn rule matches the loop's",
              ("One action per turn" in system_sent) == metered,
              f"METER_ACTIONS={metered}")
        check("the prompt describes the image only when vision is on",
              ("An image of the same board" in system_sent) == bool(ns.get("VISION")),
              f"VISION={ns.get('VISION')}")

    print("\n=== 6. Scoring agrees with the runner")
    nb_score = ns.get("game_score")
    if check("notebook defines game_score", nb_score is not None):
        cases = [([10, 20], [10, 20], 2, 3), ([5, 5, 5], [10, 10, 10], 3, 3),
                 ([100], [10], 1, 6), ([], [], 0, 5)]
        mismatched = [c for c in cases if abs(nb_score(*c) - reference_score(*c)) > 1e-9]
        check("notebook game_score == run_offline_test.game_score", not mismatched,
              f"mismatched: {mismatched}" if mismatched else
              f"agrees on {len(cases)} cases, e.g. {nb_score(*cases[0]):.1f}")

    print("\n=== 7. Report cell")
    try:
        report_cell = next(c for c in cells if c.startswith("# Summary and artifacts"))
        exec(compile(report_cell, "<report cell>", "exec"), ns)
        check("report cell executes", True)
        check("results json written", (ns["WORKING"] / "avo_results.json").exists())
    except Exception:
        check("report cell executes", False,
              traceback.format_exc(limit=3).replace("\n", " | ")[:300])

    return report()


def report() -> int:
    print("\n" + "=" * 70)
    if failures:
        print(f"DO NOT PUSH -- {len(failures)} check(s) failed:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("All checks passed. Notebook is structurally sound and the loop runs")
    print("end to end against real games. Untested locally: vLLM install, weight")
    print("load, and whether Qwen3.8 actually plays well -- those need the GPU.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
