"""Generate `avo-arc3-solver.ipynb`.

**Do not hand-edit the .ipynb** -- edit the CELL_* strings here and regenerate,
same rule as the other arms.

Unlike `kaggle_submission_corvid`, this notebook has **no source dataset of its
own**: `agent/avo/` and the three helper modules it uses are read off disk at
build time and inlined into a cell that writes them back out on Kaggle. That
removes the bundle-drift failure mode entirely -- the notebook cannot disagree
with the repo, because it is generated from it.

The one dataset it does attach is `amosokello451/corvid-source`, used *only* for
`serving_wheels/` (transformers 5.8.0 + huggingface-hub 1.5.0, required for
Qwen3.8 to load) and `serving_reference/model.safetensors.index.json`. No TAAF or
Corvid code is imported.
"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "avo-arc3-solver.ipynb"

# Editing this *is* the experiment definition, the same way ACTIVE_ARMS is for
# the Corvid arm. Kaggle sets no environment variables of ours, so the value is
# baked into the notebook rather than left to a default nobody will override.
#
#   False -- CONTROL. The AVO harness paying inference for every action. This is
#            what the planner arm has to beat, and it is also the first test of
#            whether Qwen3.8 can drive a workspace protocol at all.
#   True  -- Tier 3 on: the harness searches world_model.py and executes what it
#            finds, at zero tokens per action.
PLANNER_ARM = True

# PROBE_MODE turns the same notebook into a ~10-minute diagnostic: run the real
# setup, dump what the container actually is, play one game for three actions,
# exit. Seven sessions were spent inferring the startup failure from logs; this
# observes it instead, and because it is the same artifact, what passes is what
# ships. Set False for a full run.
PROBE_MODE = False

# Modules copied into the notebook. Order does not matter; they are written to
# disk as a package and imported normally.
# Derived from the directory, not hand-maintained.
#
# This list was hand-written twice and was wrong both times: `planner.py` was
# nearly shipped absent, and `goals.py` + `lineage.py` actually were, each of
# which fails on import ~25 minutes into a GPU session after the vLLM install.
# The validator's cross-check could never catch it either, because it compared
# the notebook against this same list. Globbing removes the failure mode.
_AGENT_HELPERS = [
    "agent/__init__.py",
    "agent/grid_utils.py",
    "agent/segmentation.py",
    "agent/board_view.py",
    # The zero-token fallback player the loop falls back to when the model
    # declines to act. Caught by the import-resolution check, not by hand.
    "agent/classical_solver.py",
]
AGENT_MODULES = _AGENT_HELPERS + sorted(
    f"agent/avo/{p.name}"
    for p in (Path(__file__).resolve().parents[1] / "agent" / "avo").glob("*.py")
)

CELL_INTRO = """\
# ARC-AGI-3 - AVO solver

An AVO/VISTA/Tycho-style agent loop: **inspect context -> plan -> implement ->
evaluate -> diagnose -> repair**, driven by Qwen3.8-27B-FP8 served locally by vLLM.

- **Direct interaction.** The agent is given the legal action names and the board,
  and *no* description of the rules, the objects, or the goal. It infers them by acting.
- **Vision-first observation (VISTA).** A 512x512 PNG of the board -- an 8x nearest-neighbour
  upscale with one-pixel grid lines -- alongside the exact 64x64 character grid. The image is
  the cheap view: prefill is 84.1% of this run's token work, and an image lands in a cache
  that hits at 93.1% where the text prefix cache hits at 33.7%. The text grid stays because
  Qwen3.8's vision tower merges roughly 4x4 cells into one token, so it carries layout while
  the text carries cells.
- **Unmetered play, on evidence.** VISTA's one-action-per-turn cycle is implemented and
  available (`AVO_METER_ACTIONS=1`), but off: v16 ran it and the turn count tripled, pushing
  prefill from 84.1% to 91.3% of all token work, because every turn re-prefills the whole
  conversation. Images cut the cost of a prefill; metering multiplies how many there are.
- **Nothing seen is ever lost.** Every frame, including intermediate animation keyframes, is
  recorded. `wmlib.inspect(i, region)` brings any of them back and `wmlib.read_pixels` gives
  exact values. Both are free.
- **The agent is a workspace, not a prompt.** It reads `board.txt`, keeps notes in
  `GUIDE.md`/`WORKING.md`, computes over `evidence/` via `wmlib`, and acts only by
  running `play.py`.
- **Falsification is free.** Every time the agent saves `world_model.py`, the harness
  replays it against every transition recorded so far and writes coverage, accuracy and
  the first falsifying transition to `report.md` -- costing no model turn and no
  environment action.
- **The supervisor is out of band.** It watches for repeated board states and for
  burning past the level's action baseline, and triggers a repair pass without the
  agent having to notice it is wrong.

Every `play.py` call spends one scored action, RESET included. There is no dry run and
no environment clone, so the action counts here are the real ones.
"""

CELL_CONFIG = '''\
# Submission mode, paths, and run budget.
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN_STARTED = time.time()

# Put the CUDA driver on the linker's search path, exactly as the Corvid
# notebook does in its first cell.
#
# This is almost certainly why seven AVO sessions died and Corvid never has.
# flashinfer JIT-compiles a kernel during vLLM's memory profiling, every nvcc
# step passes, and the final link fails with `/usr/bin/ld: cannot find -lcuda`.
# LIBRARY_PATH is the variable ld consults to resolve -l<name>, and Corvid sets
# it before anything else runs, so it propagates into the setup subprocess and
# on into the vLLM server. AVO never set it. Earlier attempts symlinked into
# /usr/local/cuda/lib64/stubs -- a different directory, which is why they did
# nothing.
CUDA_LIBRARY_PATH = "/usr/local/nvidia/lib64"
os.environ["LIBRARY_PATH"] = os.pathsep.join(
    entry for entry in
    [CUDA_LIBRARY_PATH, *os.environ.get("LIBRARY_PATH", "").split(os.pathsep)]
    if entry
)

WORKING = Path("/kaggle/working")

# Per-game workspaces go to scratch, NOT to /kaggle/working, and are archived to
# a single zip at the end.
#
# Everything under /kaggle/working becomes kernel output. The workspaces are
# thousands of tiny files -- the lineage writes one `vNNN.py` per considered
# version, and the 2026-08-27 run considered 4,338 of them across 25 games. That
# run finished every cell, wrote every result, shut vLLM down cleanly, and was
# still marked ERROR by Kaggle with an empty failureMessage -- and its
# `workspaces/` never appeared in the output at all. One archive instead of
# thousands of files also makes the workspaces retrievable, which is the whole
# point of keeping them: they are the only record of what the model actually
# wrote, and two runs in a row have now lost it.
SCRATCH = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else WORKING
WORKSPACES = SCRATCH / "avo-workspaces"
WORKSPACE_ARCHIVE = WORKING / "workspaces"      # .zip appended by make_archive

# These three constants are the ones the classical arm actually runs with. They
# are easy to get wrong and cost a whole submission when you do: the competition
# data is under /kaggle/input/competitions/, not /kaggle/input/.
COMPETITION_DIR = Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-3")
WHEELHOUSE_DIR = COMPETITION_DIR / "arc_agi_3_wheels"
IS_KAGGLE = Path("/kaggle/input").exists()

# Only a real scored rerun sets this; an interactive "Save & Run" does not.
COMPETITION_MODE = os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true"}
GATEWAY_URL = os.getenv("ARC_BASE_URL", "http://gateway:8001/")

# Wall clock. Kaggle GPU sessions are capped; leave margin for model load and for
# the notebook to finish writing its outputs.
#
# The two modes have completely different budgets and must not share one number:
#
#   scored rerun  -- runs on the competition's budget, not our weekly quota.
#   interactive   -- "Save & Run All", billed against the ~30h/week GPU
#                    allowance. Overrunning it gets the session killed *before*
#                    the report cell, which loses avo_results.json and
#                    workspaces.zip and marks the kernel ERROR -- i.e. it
#                    destroys exactly the evidence the run was for.
#
# The interactive budget was 45 minutes and that was too small to measure
# anything. On v16 it gave every game 1,874 s against the ~7,920 s a real run
# provides -- a quarter clock -- and all 25 games ended "out of time" with 4
# levels between them against Corvid's 26. The arm under test was unreadable
# through it.
#
# 3 hours instead, which is what the Corvid arm already runs interactively
# without trouble (its own full schedule needs ~2.5 h and its last run took
# 2 h 12 m). After the finalise margin and ~7 min of setup that leaves roughly
# 7,900 s of play per game, i.e. parity with Corvid, which is the whole point:
# an arm compared against a baseline on a quarter of the baseline's clock is not
# being compared at all.
TOTAL_BUDGET_S = float(os.getenv(
    "AVO_TOTAL_BUDGET_S", 10 * 3600 if COMPETITION_MODE else 3 * 3600))
# vLLM install + 36 GB weight load, measured at ~406 s on v16 but budgeted
# generously because a slow dataset mount is the one thing that varies.
#
# This constant existed and was never referenced, which is how v16 came to run on
# a quarter clock: the interactive budget was 45 min *total*, setup ate part of
# it, and all 25 games ended "out of time" after 1,874 s against the ~7,920 s a
# real run gives. A capped run cannot test an arm -- see data/run_archive.
SETUP_MARGIN_S = 45 * 60
FINALISE_MARGIN_S = (10 if COMPETITION_MODE else 7) * 60
PLAY_DEADLINE = RUN_STARTED + TOTAL_BUDGET_S - FINALISE_MARGIN_S

PROBE = __PROBE_DEFAULT__
MAX_ACTIONS_PER_GAME = int(os.getenv("AVO_MAX_ACTIONS", "600"))
SEGMENT_ACTIONS = int(os.getenv("AVO_SEGMENT_ACTIONS", "25"))
# `trigger` -- the world-model harness in full: the verifier scores every save for
# free, Tier 2 halts live play the moment the model is falsified, Tier 3 searches it,
# and the harness triggers repair when it drifts. That whole stack is the arm under
# test, so it is the default.
#
# `no_world_model` was the default for v16, on VISTA's position: the model is
# already good at transition prediction and bad at goal inference (goals.py records
# transition models 97.4% accurate over 82.6% coverage with no outcome() at all), so
# an executable world model solves the half that works. That rung disables the
# verifier and therefore Tier 2, Tier 3 and repair with it. v16 was confounded three
# ways and never tested either rung, so it remains available as the control:
# AVO_POLICY=no_world_model.
POLICY = os.getenv("AVO_POLICY", "trigger")

# Send the board as a 512x512 PNG alongside the text grid. Prefill is 84.1% of the
# run's token work and the image cache hits at 93.1% against the text prefix
# cache's 33.7%, so this is the first lever aimed at the dominant cost.
VISION = os.getenv("AVO_VISION", "1").strip().lower() not in {"0", "false", "off"}

# VISTA's cycle: one environment action per model turn, and the frame it produces
# becomes the next observation.
#
# OFF, on evidence. v16 ran it and the turn count tripled -- 3,761 model turns for
# 2,397 actions, against Corvid's 1,095 for 2,318 -- because every turn re-prefills
# the whole conversation. Prefill went 84.1% -> 91.3% of all token work, which is
# the exact opposite of what the vision change exists to do. The two VISTA
# elements fight each other on this hardware: images cut the cost of a prefill,
# metering multiplies how many prefills there are.
#
# It also undershot its own target: 0.64 actions per turn, meaning a third of
# turns bought nothing at all.
METER_ACTIONS = os.getenv("AVO_METER_ACTIONS", "0").strip().lower() not in {"0", "false", "off"}

# Qwen3.8's thinking mode. See AvoConfig.thinking -- this was silently off for
# every AVO run before v17, which made every comparison against Corvid a
# thinking-vs-non-thinking comparison.
THINKING = os.getenv("AVO_THINKING", "1").strip().lower() not in {"0", "false", "off"}

# Tier 3 -- the harness searching world_model.py and executing what it finds, at
# zero tokens per action. Off gives the control arm: the same harness paying for
# every action, which is what the planner arm has to beat. One notebook, both
# arms, so nothing but this flag differs between the two draws.
PLANNER = os.getenv("AVO_PLANNER", "__PLANNER_DEFAULT__").strip().lower() not in {"0", "false", "off"}

print("competition mode :", COMPETITION_MODE)
print("kaggle           :", IS_KAGGLE)
print("arm              :", "planner (tier 3 on)" if PLANNER else "CONTROL (tier 3 off)")
print("policy           :", POLICY)
# Stated outright so a run is never misread later as text-only when it was not, or
# the reverse -- the archive is full of results whose configuration had to be
# reconstructed after the fact.
print("observation      :", "text grid + 512x512 image" if VISION else "TEXT ONLY (vision off)")
print("turn shape       :", "1 action/turn (VISTA)" if METER_ACTIONS else "unmetered play")
print("thinking         :", "on" if THINKING else "OFF")
print("mode             :", "PROBE (1 game, 3 actions)" if PROBE else "full run")

if PROBE:
    # A probe is worthless if it silently runs the full game set.
    MAX_ACTIONS_PER_GAME = 6
    SEGMENT_ACTIONS = 3
print("total budget     :", round(TOTAL_BUDGET_S / 3600, 2), "h")
print("max actions/game :", MAX_ACTIONS_PER_GAME)
'''

CELL_ARC_RUNTIME = '''\
# Install the ARC runtime from the bundled, offline competition wheelhouse --
# the scored rerun has no internet access.
#
# The distribution is `arc-agi`; it pulls in `arcengine` itself. Installing
# "arc_agi" or "arcengine" by hand does not work.
if IS_KAGGLE:
    if not WHEELHOUSE_DIR.is_dir():
        raise FileNotFoundError(
            f"Competition wheelhouse missing: {WHEELHOUSE_DIR}. "
            f"Is the competition attached? /kaggle/input contains: "
            f"{sorted(p.name for p in Path('/kaggle/input').iterdir())}"
        )
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--no-index", "--quiet",
         "--disable-pip-version-check", "--no-warn-conflicts",
         "--find-links", str(WHEELHOUSE_DIR), "arc-agi"]
    )

import arc_agi  # noqa: E402
from arcengine import GameAction  # noqa: E402

print("arc_agi installed:", arc_agi.__file__)
'''

CELL_SOURCE = '''\
# Write the agent package to disk and import it.
#
# Generated from the repo at build time -- this is the real `agent/avo/` source,
# not a copy that can drift.
AGENT_ROOT = WORKING / "avo_src"
for rel, text in AGENT_SOURCE.items():
    path = AGENT_ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from agent.avo.loop import AvoConfig, play_game_avo, play_games  # noqa: E402

print("agent package written to", AGENT_ROOT)
print("modules:", len(AGENT_SOURCE))
'''

CELL_VLLM = '''\
# Start the vLLM OpenAI server for Qwen3.8-27B-FP8.
#
# This does NOT reimplement the install/launch. Version 3 of this notebook did,
# and died after 4 minutes: flashinfer JIT-compiles sm_120a kernels because the
# wheelhouse is an H100 build, every nvcc step passed, and the final link failed
# with `cannot find -lcuda`. The Corvid notebook runs the same wheelhouse on the
# same machine shape without hitting it.
#
# So rather than diff two setups by hand, we execute Corvid's `setup_commands.json`
# verbatim -- the exact script behind the 2.18 draw -- and then read the base URL
# it publishes. Nothing about the serving path is ours, which is the point: the
# experiment here is the harness, and the serving should not be a variable.
import urllib.request

VLLM_HOST, VLLM_PORT = "127.0.0.1", 1234
VLLM_BASE_URL = f"http://{VLLM_HOST}:{VLLM_PORT}/v1"
SERVED_MODEL_NAME = "Qwen/Qwen3.8-27B-FP8"
SITE_PACKAGES = WORKING / "vllm-site-packages"
SERVER_LOG = WORKING / "vllm-openai-server.log"


def find_input(*candidates):
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    return None


WHEELHOUSE = find_input("/kaggle/input/arc3-vllm-h100-wheelhouse-v3",
                        "/kaggle/input/datasets/driessmit1/arc3-vllm-h100-wheelhouse-v3")
BUNDLE = find_input("/kaggle/input/corvid-source",
                    "/kaggle/input/datasets/amosokello451/corvid-source")


def ensure_libcuda():
    """Best-effort insurance for flashinfer's JIT link step.

    Five sessions were lost to vLLM picking FLASHINFER, JIT-compiling a kernel
    for this card (the wheelhouse is an H100 build, the card is sm_120a), and
    failing the final link with `/usr/bin/ld: cannot find -lcuda`.

    The **actual fix is cell ordering** -- vLLM now starts before `arc_agi` and
    125KB of agent source are resident, so it measures free memory the way the
    Corvid notebook does and picks cudagraph shapes whose kernels are already
    built. Corvid's log shows flashinfer's autotuner finishing in 49ms with
    `run_ninja` never invoked; ours invoked it only because the shapes differed.
    An earlier attempt to force TRITON_ATTN is deliberately gone: vLLM 0.19
    answered `Unknown vLLM environment variable detected: VLLM_ATTENTION_BACKEND`,
    so it did nothing but add noise.

    This remains only as cheap insurance: if anything does need to link against
    the driver, give it the unversioned name. Kaggle ships `libcuda.so.1`.
    """
    stubs = Path("/usr/local/cuda/lib64/stubs")
    target = stubs / "libcuda.so"
    if not target.exists():
        for src in (stubs / "libcuda.so.1", Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1")):
            if src.exists():
                try:
                    target.symlink_to(src)
                    print(f"linked {target} -> {src}", flush=True)
                except OSError as exc:
                    print(f"could not symlink {target}: {exc}", flush=True)
                break
    return True


def run_corvid_setup():
    """Execute the bundled setup script exactly as the Corvid notebook does."""
    ensure_libcuda()
    commands = json.loads((BUNDLE / "setup_commands.json").read_text(encoding="utf-8"))
    setup_env_path = WORKING / "corvid_setup_env.json"
    setup_env_path.write_text("{}", encoding="utf-8")

    env = os.environ.copy()
    env.update({
        "PYTHON": sys.executable,
        "CORVID_KAGGLE_WORKING_DIR": str(WORKING),
        "CORVID_KAGGLE_BUNDLE_DIR": str(BUNDLE),
        "CORVID_KAGGLE_SETUP_ENV": str(setup_env_path),
        "CORVID_KAGGLE_INPUT_PATHS": json.dumps({
            "driessmit1/arc3-vllm-h100-wheelhouse-v3": str(WHEELHOUSE),
            "amosokello451/corvid-source": str(BUNDLE),
        }),
    })
    # `shell=True` and `cwd=WORKING`, exactly as the Corvid notebook does it.
    #
    # This is not incidental. Version 4 invoked bash as a *login* shell instead,
    # and vLLM died in flashinfer's JIT with `/usr/bin/ld: cannot find -lcuda` --
    # every nvcc step passing and only the final link failing. A login shell
    # sources /etc/profile and reinitialises the environment, losing the library
    # paths the CUDA driver stub sits on. Same script, different shell, dead
    # session.
    for i, command in enumerate(commands):
        print(f"--- setup command {i + 1}/{len(commands)}", flush=True)
        subprocess.run(command, shell=True, check=True, cwd=str(WORKING), env=env)
        # Re-read after each command: the script persists keys for later ones.
        if setup_env_path.exists():
            env.update({str(k): str(v)
                        for k, v in json.loads(setup_env_path.read_text(encoding="utf-8")).items()})
            os.environ.update(env)

    published = json.loads(setup_env_path.read_text(encoding="utf-8"))
    # The script exports the analyzer's environment; we only need where to talk
    # to the server and what the model is called. The LOCAL_ANALYZER_* knobs
    # belong to the Corvid agent and are deliberately ignored here.
    for key in ("PYTHONPATH", "USE_TF", "TRANSFORMERS_NO_TF",
                "TRANSFORMERS_NO_TORCHVISION", "VLLM_NO_USAGE_STATS"):
        if key in published:
            os.environ[key] = published[key]
    return published


if IS_KAGGLE:
    if WHEELHOUSE is None or BUNDLE is None:
        raise FileNotFoundError(
            f"missing dataset(s): wheelhouse={WHEELHOUSE} bundle={BUNDLE}. "
            f"/kaggle/input holds {sorted(p.name for p in Path('/kaggle/input').iterdir())}"
        )
    SETUP_ENV = run_corvid_setup()
    VLLM_BASE_URL = SETUP_ENV.get("LOCAL_ANALYZER_BASE_URL", VLLM_BASE_URL)
    SERVED_MODEL_NAME = SETUP_ENV.get("LOCAL_ANALYZER_MODEL_ID", SERVED_MODEL_NAME)
    print("vLLM base url :", VLLM_BASE_URL)
    print("served model  :", SERVED_MODEL_NAME)
else:
    SETUP_ENV = {}
'''

CELL_DIAGNOSTIC = '''\
# What is this container, actually?
#
# Seven sessions were spent inferring the startup failure from logs. Every one of
# these lines is an observation that would have settled it directly. Cheap, and it
# runs before anything expensive.
import glob as _glob

if IS_KAGGLE:
    print("=== linker path")
    print("  LIBRARY_PATH   :", os.environ.get("LIBRARY_PATH", "(unset)"))
    for d in ("/usr/local/nvidia/lib64", "/usr/local/cuda/lib64/stubs",
              "/usr/lib/x86_64-linux-gnu"):
        p = Path(d)
        found = sorted(x.name for x in p.glob("libcuda.so*")) if p.is_dir() else "(no dir)"
        print(f"  {d:34s} {found}")

    print("\\n=== flashinfer cache (prebuilt vs JIT-compiled)")
    cache = Path("/root/.cache/flashinfer")
    if cache.is_dir():
        mods = sorted(x.name for x in cache.rglob("cached_ops/*") if x.is_dir())
        print(f"  {len(mods)} cached module(s):", mods[:6])
    else:
        print("  (no flashinfer cache -- every kernel must be JIT-compiled)")

    print("\\n=== gpu")
    subprocess.run(["nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,memory.free",
                    "--format=csv"], check=False)

    print("\\n=== vLLM memory profiling (the line AVO never reached)")
    log = WORKING / "vllm-openai-server.log"
    if log.exists():
        text = log.read_text(errors="replace")
        for needle in ("Available KV cache memory", "GPU KV cache size",
                       "attention backend out of potential", "run_ninja",
                       "cannot find -lcuda"):
            hits = [l.strip()[-120:] for l in text.splitlines() if needle in l][:1]
            print(f"  {needle:36s} {hits[0] if hits else '(absent)'}")
'''

CELL_SMOKE = '''\
# Prove the server answers a tool call before committing a run to it.
from agent.avo.model_vllm import VLLMSession  # noqa: E402

if IS_KAGGLE:
    probe_dir = WORKING / "vllm_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    (probe_dir / "hello.txt").write_text("SMOKE-OK\\n", encoding="utf-8")
    probe = VLLMSession(probe_dir, model=SERVED_MODEL_NAME, base_url=VLLM_BASE_URL)
    res = probe.run("Use the shell tool to print the contents of hello.txt, then say DONE.",
                    timeout_s=300)
    print("smoke ok      :", res.ok)
    print("smoke turns   :", res.num_turns)
    print("smoke error   :", res.error)
    print("smoke text    :", res.text[:300])
    assert res.ok, f"vLLM smoke test failed: {res.error}"
'''

CELL_RUN = '''\
# Play every game the gateway offers.
import traceback

SCORE_CAP = 115.0


def game_score(acts, bases, levels_completed, n_levels):
    """Official per-game score: min(115, (baseline/actions)^2 * 100) per completed
    level, weighted by 1-indexed level, capped by the weight that actually scored."""
    total, scoring_weight = 0.0, 0
    total_weight = sum(i + 1 for i in range(n_levels))
    for i in range(n_levels):
        if i >= levels_completed or i >= len(acts) or not acts[i]:
            continue
        baseline = bases[i] if bases and i < len(bases) and bases[i] else None
        if baseline is None:
            continue
        level_score = min(SCORE_CAP, (baseline / acts[i]) ** 2 * 100.0)
        if level_score > 0:
            total += level_score * (i + 1)
            scoring_weight += i + 1
    if not total_weight:
        return 0.0
    return min(total / total_weight, scoring_weight / total_weight * 100.0)


if COMPETITION_MODE:
    os.environ.setdefault("ARC_API_KEY", "test-key-123")
    os.environ.setdefault("ARC_BASE_URL", GATEWAY_URL)
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.COMPETITION,
                            arc_base_url=os.environ["ARC_BASE_URL"], environments_dir="")
else:
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                            environments_dir=str(COMPETITION_DIR / "environment_files"))

envs = arcade.get_environments()
baselines = {e.game_id: list(e.baseline_actions or []) for e in envs}
game_ids = [e.game_id for e in envs]
if PROBE:
    game_ids = game_ids[:1]
print(f"{len(game_ids)} game(s):", ", ".join(game_ids[:8]), "..." if len(game_ids) > 8 else "")

# Share the remaining wall clock evenly, and re-divide after every game so an
# early finisher hands its slack to the games behind it.
# Games run CONCURRENTLY, one in-flight request each.
#
# The first full run played them one at a time: the vLLM log read `Running: 1
# reqs` from start to finish against Corvid's 25, and the run burned only 675K of
# a ~2.8M token budget -- three quarters of the GPU idle. Games are I/O-bound on
# the HTTP call, so threads suffice, and `play_games` divides the wall clock by
# waves rather than by games.
CONCURRENCY = int(os.getenv("AVO_CONCURRENCY", "1" if PROBE else "25"))

config = AvoConfig(
        backend="vllm",
        model=SERVED_MODEL_NAME,
        base_url=VLLM_BASE_URL,
        policy=POLICY,
        planner=PLANNER,
        vision=VISION,
        meter_actions=METER_ACTIONS,
        thinking=THINKING,
        max_actions=MAX_ACTIONS_PER_GAME,
        segment_actions=SEGMENT_ACTIONS,
        max_segments=200,
        # A segment is bounded by *inspection* calls, so the wall clock is a
        # backstop rather than the budget. Raised from 600s: play calls no longer
        # consume the turn budget, so a good segment now runs many more turns
        # than it used to, and 600s was already tight enough to kill two games
        # on 2026-08-27 with `TimeoutError: timed out`. Fewer, longer segments
        # is the intended shape -- each one costs a verify, a reseed and a
        # possible repair, and the last run spent 231 segments per game to take
        # 600 actions.
        segment_timeout_s=180.0 if PROBE else 1200.0,
        builder_timeout_s=120.0 if PROBE else 420.0,
    deadline=PLAY_DEADLINE,
)

results = play_games(
    arcade, game_ids, WORKSPACES, config,
    baselines=baselines, concurrency=CONCURRENCY,
    deadline=PLAY_DEADLINE, verbose=True,
)

for r in results:
    base = baselines.get(r.game_id, [])
    r.rhae = game_score(r.actions_per_level, base, r.levels_completed, len(base))
    print(f"[{r.game_id}] {r.final_state} levels={r.levels_completed}/{r.win_levels} "
          f"actions={r.actions_taken} rhae={r.rhae:.2f} "
          f"elapsed={r.elapsed_s / 60:.0f}m"
          + (f" ERROR: {r.error}" if r.error else ""), flush=True)

print(f"\\nplayed {len(results)} game(s) in {(time.time() - RUN_STARTED) / 3600:.2f}h")
'''

CELL_REPORT = '''\
# Summary and artifacts.
if results:
    mean_rhae = sum(r.rhae for r in results) / len(results)
    total_actions = sum(r.actions_taken for r in results)
    print(f"mean RHAE          : {mean_rhae:.2f}")
    print(f"games scoring > 0  : {sum(1 for r in results if r.rhae > 0)}/{len(results)}")
    print(f"levels completed   : {sum(r.levels_completed for r in results)}")
    print(f"environment actions: {total_actions}")
    print(f"free WM checks     : {sum(r.wm_checks for r in results)}")
    # Mechanism checks, read before any outcome: did Tier 2 and Tier 3 fire at all?
    by_tier = {}
    for r in results:
        for tier, n in r.actions_by_tier.items():
            by_tier[tier] = by_tier.get(tier, 0) + n
    print(f"actions by tier    : {dict(sorted(by_tier.items(), reverse=True))}")
    print(f"tier-2 checks      : {sum(r.sortie_checks for r in results)} "
          f"(matched {sum(r.sortie_matches for r in results)}, "
          f"halted {sum(r.sortie_halts for r in results)}, "
          f"refused {sum(r.sortie_refusals for r in results)}, "
          f"lifted by edit {sum(r.sortie_lifted_by_edit for r in results)} / "
          f"by grace {sum(r.sortie_lifted_by_grace for r in results)})")
    print(f"tier-3 plans       : {sum(r.plans_executed for r in results)} executed, "
          f"{sum(r.plan_divergences for r in results)} diverged")
    # avo_tier2_v1 lost 24 of 25 games to one slow reply each; these say whether the
    # reply cap and the no-kill-on-timeout fix held.
    print(f"segment timeouts   : {sum(r.segment_timeouts for r in results)}   "
          f"reply truncations: {sum(r.reply_truncations for r in results)}   "
          f"games ended by error: {sum(1 for r in results if r.error and r.error != 'out of time')}")
    # G2 / G1 mechanism checks: did the playbook get written before each reseed, and
    # how often was the agent told a change was only the HUD?
    print(f"compactions        : {sum(r.compactions for r in results)}   "
          f"distillations: {sum(r.distillations for r in results)}   "
          f"hud-only notes: {sum(r.hud_only_notes for r in results)}")
    dead = sum(1 for r in results for p in r.plays if not p.board_changed)
    print(f"dead-action rate   : {100 * dead / max(1, total_actions):.1f}%")

    payload = [r.to_dict() for r in results]
    (WORKING / "avo_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote avo_results.json")

# The workspaces are the only record of what the model actually wrote -- its
# world models, its lineage, its notes, its evidence. Ship them as ONE file:
# as a directory tree they are thousands of small files, and two runs in a row
# have failed to return them.
try:
    import shutil

    if WORKSPACES.exists():
        for junk in WORKSPACES.rglob("__pycache__"):
            shutil.rmtree(junk, ignore_errors=True)
        files = sum(1 for p in WORKSPACES.rglob("*") if p.is_file())
        archive = shutil.make_archive(str(WORKSPACE_ARCHIVE), "zip", root_dir=str(WORKSPACES))
        size_mb = Path(archive).stat().st_size / 1e6
        print(f"archived {files} workspace files -> {Path(archive).name} ({size_mb:.1f} MB)")
        # On Kaggle the tree must not survive as output even if /kaggle/temp was
        # missing and it landed in WORKING; the zip holds everything. Locally it
        # stays so _local_validate can inspect it.
        if IS_KAGGLE:
            shutil.rmtree(WORKSPACES, ignore_errors=True)
    else:
        print("no workspaces to archive")
except Exception as exc:
    print("could not archive workspaces:", exc)

# Kaggle generates the scored submission from real gameplay against the live
# gateway. This placeholder only exists so a non-scored "Save & Run" produces a
# file; it is never the scored artifact.
if not COMPETITION_MODE:
    try:
        import pandas as pd

        pd.DataFrame({"id": [0], "score": [0]}).to_parquet(WORKING / "submission.parquet")
        print("wrote placeholder submission.parquet (non-scored run only)")
    except Exception as exc:
        print("skipped placeholder parquet:", exc)
'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


def build_source_cell():
    """Inline the real agent modules, read from the repo at build time."""
    modules = {}
    for rel in AGENT_MODULES:
        path = REPO / rel
        if not path.exists():
            raise FileNotFoundError(f"missing agent module: {path}")
        modules[rel] = path.read_text(encoding="utf-8")
    header = (
        "# Agent source, generated from the repo by build_notebook.py.\n"
        "# Do not edit here -- edit agent/avo/*.py and regenerate.\n"
        f"AGENT_SOURCE = {json.dumps(modules, indent=1)}\n"
    )
    return header


def main():
    config_cell = (CELL_CONFIG
                   .replace("__PLANNER_DEFAULT__", "1" if PLANNER_ARM else "0")
                   .replace("__PROBE_DEFAULT__", "True" if PROBE_MODE else "False"))
    # vLLM starts FIRST, before anything heavy is resident.
    #
    # Five sessions died with flashinfer failing to link, and this ordering is
    # the difference. vLLM sizes its cudagraph batch shapes against free memory
    # during `determine_available_memory`; with arc_agi, arcengine, numpy and
    # 125KB of inlined source already loaded it picks shapes whose kernels are
    # not prebuilt and has to compile them. The Corvid notebook -- same script,
    # same image, same wheelhouse -- starts vLLM before any of that and never
    # invokes `run_ninja` at all.
    cells = [
        md(CELL_INTRO),
        md("## 1. Configuration and run budget"),
        code(config_cell),
        md("## 2. Serving: vLLM + Qwen3.8-27B-FP8"),
        code(CELL_VLLM),
        md("## 3. ARC runtime"),
        code(CELL_ARC_RUNTIME),
        md("## 4. Agent source"),
        code(build_source_cell()),
        code(CELL_SOURCE),
        md("## 5. Serving smoke test"),
        code(CELL_DIAGNOSTIC),
        code(CELL_SMOKE),
        md("## 6. Play"),
        code(CELL_RUN),
        md("## 7. Report"),
        code(CELL_REPORT),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    total = sum(len("".join(c["source"])) for c in cells)
    print(f"wrote {OUT}")
    print(f"  {len(cells)} cells, {total:,} chars, {len(AGENT_MODULES)} agent modules inlined")


if __name__ == "__main__":
    main()
