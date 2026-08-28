"""Local dry-run of the notebook's actual code cells (skipping the Linux-only
wheel-install cell, since arc_agi/arcengine are already pip-installed here).
Validates the segmentation/solver/driver logic end to end before pushing
anything to Kaggle. Not part of the submission itself."""

import json
from pathlib import Path

nb = json.loads((Path(__file__).resolve().parent / "arc_agi_3_classical_solver.ipynb").read_text())
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
sources = ["".join(c["source"]) for c in cells]
# 0=setup, 1=install(skip), 2=segmentation, 3=solver, 4=driver, 5=fallback
assert len(sources) == 6

namespace = {}
exec(sources[0], namespace)  # setup

# Skip the real wheel install; arc_agi/arcengine are already installed locally.
import arc_agi
from arcengine import GameAction, GameState

namespace["arc_agi"] = arc_agi
namespace["GameAction"] = GameAction
namespace["GameState"] = GameState

# Point at our local bundled environment files instead of the Kaggle mount path.
local_env_dir = str(Path(__file__).resolve().parent.parent / "data" / "environment_files")
namespace["COMPETITION_DIR"] = str(Path(__file__).resolve().parent.parent / "data")
namespace["WHOLE_RUN_BUDGET_S"] = 60  # short budget for a quick smoke test
namespace["PER_GAME_BUDGET_S"] = 20
namespace["MAX_ACTIONS_PER_GAME"] = 15

exec(sources[2], namespace)  # segmentation
exec(sources[3], namespace)  # solver

# Driver cell hardcodes environments_dir=f"{COMPETITION_DIR}/environment_files"
# which matches our COMPETITION_DIR override above.
exec(sources[4], namespace)  # driver

exec(sources[5], namespace)  # fallback submission.parquet

print("\\nLocal validation completed without exceptions.")
