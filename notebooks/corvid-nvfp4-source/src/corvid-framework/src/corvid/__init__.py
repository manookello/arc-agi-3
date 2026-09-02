"""ARC-AGI3 orchestration framework (CORVID) — Corvid Labs.

No top-level re-exports — types live on their submodules
(``corvid.game.GameState``, not ``corvid.GameState``).
"""

# ``as <name>`` aliases plus ``__all__`` mark these as intentional
# re-exports for pyright strict (otherwise: reportUnusedImport on each line).
import corvid.benchmark as benchmark
import corvid.competition_arcade as competition_arcade
import corvid.deploy as deploy
import corvid.deploy_inline as deploy_inline
import corvid.deploy_kaggle as deploy_kaggle
import corvid.deploy_slurm as deploy_slurm
import corvid.diagnostics as diagnostics
import corvid.game as game
import corvid.game_api as game_api
import corvid.game_examples as game_examples
import corvid.solver as solver
import corvid.solver_examples as solver_examples
import corvid.standard_benchmarks as standard_benchmarks
import corvid.support as support

__all__ = [
    "benchmark",
    "competition_arcade",
    "deploy",
    "deploy_inline",
    "deploy_kaggle",
    "deploy_slurm",
    "diagnostics",
    "game",
    "game_api",
    "game_examples",
    "solver",
    "solver_examples",
    "standard_benchmarks",
    "support",
]
