"""Your executable hypothesis about how this world behaves.

The harness re-checks this file against every transition you have recorded, the
moment you save it, and writes the result to `report.md`. That check is free --
it costs no turn and no action -- so a wrong model is cheap and a vague one is
worthless. Make it specific enough to be wrong.

**This file is not documentation. It is the fastest way to play.** Once it
predicts accurately enough, the harness stops asking you what to do and searches
this model directly for a winning sequence, then executes it. Actions found that
way cost no thinking at all, so an accurate model buys you far more moves than
reasoning about them one at a time ever will. An inaccurate one costs nothing:
the harness simply keeps asking you instead.

Required -- these are what get verified:
    init_state(grid)                          -> state (any object you like)
    transition(state, action, x=None, y=None) -> state, or None to decline
    render(state)                             -> 64x64 grid of ints, or None

Optional -- these are what make the search possible. Without them the harness
cannot plan and will keep spending turns on you:
    outcome(state)   -> "win" | "lose" | "progress" | None
                        How to tell a good state from a bad one. Without this
                        there is nothing to search toward.
    actions(state)   -> ["ACTION1", ...] or [("ACTION6", x, y), ...]
                        Which moves are worth considering here. Narrow this and
                        the search goes far deeper for the same effort.
    heuristic(state) -> float, lower is better
                        Roughly how far this state is from winning.

Return None from `transition` or `render` for cases you do not claim to predict.
Declining lowers coverage but is not scored as wrong; guessing is.
"""


def init_state(grid):
    return [list(row) for row in grid]


def transition(state, action, x=None, y=None):
    # Predicts nothing yet, so coverage is 0 and nothing is scored as wrong.
    return None


def render(state):
    return state


def outcome(state):
    return None
