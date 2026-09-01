"""Claude CLI session backend.

`agent/claude_backend.py` runs the CLI with `--tools ""` and a JSON schema, so it
returns exactly one action per call and cannot hold a workspace. This arm needs
the opposite: a tool-using agent that lives in a directory across many actions.
Same binary, opposite configuration -- hence a new module rather than an edit.

The prompt is deliberately tiny and identical for every game. Nothing here
describes what the actions do, what the objects are, or what winning means.
"""

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger("avo.model")

CLAUDE_BIN = shutil.which("claude") or "claude"

# The tools that make the workspace usable, and nothing else. No web access, no
# subagents: the agent's only information about the world must come from playing
# it. Bash is what runs `play.py` and `python`.
ALLOWED_TOOLS = ["Read", "Write", "Edit", "Glob", "Grep", "Bash", "TodoWrite"]
DISALLOWED_TOOLS = ["WebFetch", "WebSearch", "Task", "Agent", "NotebookEdit"]

# VISTA's system prompt, minus its efficiency framing being the only objective
# and plus the two mechanics this harness adds (the free verifier, and the fact
# that RESET costs an action).
_BASE_PROMPT = """\
# Game task

You are playing an unfamiliar game. Complete it with as few game actions as possible.

Nobody will tell you the rules, the goal, or what any action does. Discover them by acting \
and watching what changes.

- `board.txt` is the current state: a 64x64 grid of colored cells, one character per cell, \
with row labels and a column ruler.{vision}
- `actions.txt` lists the actions available right now.
- `python play.py ACTION3` takes one action. `python play.py ACTION6 <x> <y>` takes a \
targeted one, where x is the column and y is the row. Every call spends one scored action, \
including RESET. This is the only way to affect anything.
- `import wmlib` inside `python` gives you every frame and transition you have recorded, \
plus object segmentation. Reading it is free.
- Nothing you have seen is ever lost. `wmlib.inspect(i)` shows any past frame -- `0` is how \
the level started, `-3` is three steps back -- and `wmlib.inspect(i, (row0, col0, row1, col1))` \
shows just that window, labelled in board coordinates. `wmlib.read_pixels(i, region)` returns \
the exact numbers for computing with. Both are free. When something surprises you, compare it \
against the frame where it last made sense rather than trying to remember.
- `wmlib` also carries grid primitives, so you never hand-write index loops: `move`, \
`move_until_blocked`, `gravity`, `collides`, `raycast`, `flood_fill`, `objects`, `paint`, \
`translate`, `reflect`, `rotate`. All pure -- they return new boards. \
`help(wmlib.move)` for any of them.

Build and use a compact, revisable model of the game and its current state. Update it as new \
evidence changes what is supported.
{world_model}
Before each `play`, briefly state what you expect to see. Afterward, briefly state all \
visible changes, expected or not.

When more than one goal would explain what you have seen, write the competing versions down \
with what each one predicts, then choose the action whose outcome would tell them apart. \
Guessing between two untested goals costs the same actions as testing them and teaches you \
nothing.

Keep concise, durable, revisable game understanding in `GUIDE.md`; use `WORKING.md` as a \
scratchpad when useful. `GUIDE.md` survives losing; `WORKING.md` does not.
"""

_WORLD_MODEL_CLAUSE = """
Write that model as executable code in `world_model.py`. Whenever you save it, the harness \
re-checks it against every transition you have recorded and writes the result to `report.md` \
-- coverage, accuracy, and the first transition it gets wrong. That check is free. Read \
`report.md` after every save; a model that survives it is worth planning against, and one \
that does not is telling you exactly which of your beliefs is false.
"""


_VISION_CLAUSE = """
- An image of the same board is attached to each check-in. Use it to see layout, shapes and \
what moved at a glance; read `board.txt` when you need the exact colour of a particular cell. \
They are two views of one board, so if they ever disagree, `board.txt` is right."""


def system_prompt(world_model: bool = True, vision: bool = False) -> str:
    """The task framing.

    The world-model clause is omitted for the `no_world_model` rung -- otherwise
    the control arm is told to write a `world_model.py` and read a `report.md`
    that the harness never produces, which measures an agent chasing absent
    feedback rather than an agent reasoning from evidence.

    The vision clause is gated the same way and for the same reason: only the
    vLLM backend attaches images, and only when `AvoConfig.vision` is on. Telling
    an agent to look at an attachment that is not there is worse than saying
    nothing.
    """
    return _BASE_PROMPT.format(
        world_model=_WORLD_MODEL_CLAUSE if world_model else "",
        vision=_VISION_CLAUSE if vision else "",
    )


SYSTEM_PROMPT = system_prompt(world_model=True)


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the CLI and everything it spawned.

    `proc.kill()` alone leaves the CLI's node subprocesses alive holding the
    inherited pipes, which is what makes a timeout overshoot by tens of minutes.
    """
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=30,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        logger.exception("failed to kill session process tree")
    finally:
        try:
            proc.kill()
        except OSError:
            pass


@dataclass
class SessionResult:
    ok: bool = False
    session_id: Optional[str] = None
    cost_usd: float = 0.0
    duration_ms: int = 0
    num_turns: int = 0
    text: str = ""
    error: Optional[str] = None


class ClaudeSession:
    """One resumable tool-using agent, rooted in a workspace directory."""

    def __init__(
        self,
        workspace_root: Path,
        model: str = "sonnet",
        system_prompt: str = SYSTEM_PROMPT,
        replace_system_prompt: bool = True,
        effort: Optional[str] = None,
    ) -> None:
        self.root = Path(workspace_root)
        self.model = model
        self.system_prompt = system_prompt
        self.replace_system_prompt = replace_system_prompt
        self.effort = effort
        self.session_id: Optional[str] = None
        self.total_cost_usd = 0.0
        # Mirrors VLLMSession.total_tokens so loop.py can read the headline
        # metric off either backend without knowing which it was handed.
        self.total_tokens = 0

    def run(
        self,
        prompt: str,
        timeout_s: float = 900.0,
        resume: bool = True,
        should_stop: Optional[Callable[[], bool]] = None,
        max_turns: Optional[int] = None,
    ) -> SessionResult:
        """Run one segment. Resumes the previous segment's conversation when it
        can, so the agent is not re-reading its own notes from scratch every time.

        `should_stop` is accepted for interface parity with `VLLMSession`; a CLI
        session owns its own turn loop and cannot be interrupted mid-flight, so
        the budget is enforced by the play server refusing further actions.
        """
        cmd = [
            CLAUDE_BIN,
            "-p",
            "--output-format", "json",
            "--model", self.model,
            "--permission-mode", "bypassPermissions",
            "--disable-slash-commands",
            "--setting-sources", "",
            "--allowedTools", *ALLOWED_TOOLS,
            "--disallowedTools", *DISALLOWED_TOOLS,
        ]
        cmd += ["--system-prompt" if self.replace_system_prompt else "--append-system-prompt",
                self.system_prompt]
        if self.effort:
            cmd += ["--effort", self.effort]

        if resume and self.session_id:
            cmd += ["--resume", self.session_id]
        else:
            self.session_id = str(uuid.uuid4())
            cmd += ["--session-id", self.session_id]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.root),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            stdout, stderr = proc.communicate(input=prompt, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            # `subprocess.run(timeout=)` is not enough here: killing the CLI
            # leaves its child processes holding the pipes, and communicate()
            # then blocks until they exit on their own. Observed overshoot on a
            # 900s timeout was ~50 minutes. Kill the whole tree.
            _kill_tree(proc)
            try:
                proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            return SessionResult(
                error=f"session timed out after {timeout_s}s", session_id=self.session_id
            )

        if proc.returncode != 0:
            # A usage-limit rejection exits 1 with an empty stderr, which is
            # indistinguishable from a crash unless stdout comes along too.
            detail = stderr.strip() or stdout.strip() or "(no output on stderr or stdout)"
            return SessionResult(
                error=f"claude exited {proc.returncode}: {detail[:500]}",
                session_id=self.session_id,
            )

        try:
            envelope = json.loads(stdout)
        except json.JSONDecodeError as exc:
            return SessionResult(
                error=f"bad envelope JSON: {exc}; stdout[:300]={stdout[:300]!r}",
                session_id=self.session_id,
            )

        self.session_id = envelope.get("session_id") or self.session_id
        cost = float(envelope.get("total_cost_usd") or 0.0)
        self.total_cost_usd += cost

        # Generated tokens only, to match what the Qwen runs measure: the vLLM
        # figure we compare against (1,252 tok/action) counts generation, and
        # input tokens here are dominated by cache reads that cost almost
        # nothing. `usage` is absent on some envelopes, hence the guard.
        usage = envelope.get("usage") or {}
        self.total_tokens += int(usage.get("output_tokens") or 0)

        return SessionResult(
            ok=not envelope.get("is_error"),
            session_id=self.session_id,
            cost_usd=cost,
            duration_ms=int(envelope.get("duration_ms") or 0),
            num_turns=int(envelope.get("num_turns") or 0),
            text=str(envelope.get("result") or ""),
            error=str(envelope.get("result")) if envelope.get("is_error") else None,
        )
