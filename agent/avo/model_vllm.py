"""Local vLLM backend: the submittable `Model` implementation.

`model_claude.py` cannot run in the scored rerun -- it shells out to a CLI that
needs auth and internet. This talks to an OpenAI-compatible server on localhost,
which is what the Kaggle notebook starts before handing control to the loop.

The Claude CLI was supplying a tool loop, file tools, context management and
session resumption for free. All four are implemented here, and the workspace
design makes that much smaller than it sounds: the agent's entire interface is a
directory plus `play.py`, so **one `shell` tool** covers reading the board,
running Python over the evidence, editing the world model, and acting.

Stdlib only -- no `requests`, no `openai` -- so it runs against whatever the
wheelhouse happens to contain.
"""

import json
import logging
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .model_claude import SessionResult, system_prompt as _claude_system_prompt
from .vision import IMAGE_TOKEN_COST

logger = logging.getLogger("avo.vllm")

DEFAULT_BASE_URL = os.getenv("AVO_BASE_URL", "http://127.0.0.1:1234/v1")
DEFAULT_MODEL_ID = os.getenv("AVO_MODEL_ID", "Qwen/Qwen3.8-27B-FP8")

# Corvid's proven sampling for this exact model/server pairing.
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20

# The analyzer window, not the server's 262144. Corvid runs 32768 and has a
# documented regression from shrinking the usable budget any further: it forces
# history trimming, which churns the prompt prefix and collapses the vLLM prefix
# cache (36.1% -> 21.7%, levels 26 -> 13).
CONTEXT_WINDOW = int(os.getenv("AVO_CONTEXT_WINDOW", "32768"))
REPLY_RESERVE_TOKENS = 4096
TOOL_OUTPUT_CHARS = 6000
SHELL_TIMEOUT_S = 60

# Transient socket failures are retried; a server that answers is not. Three
# attempts with 0.5s doubling costs at most ~3.5s and covers a backlog burst
# from 25 concurrent games.
CHAT_RETRIES = 3
CHAT_RETRY_BACKOFF_S = 0.5

# Longest single reply, thinking included. Unset until 2026-09-23, and harmless
# while thinking was off; the first thinking run (`avo_tier2_v1`) produced turns of
# up to 19,493 tokens, which at ~26 tok/s per request under 25-way load outlast the
# 1,200 s segment window on their own -- 74 of 145 model segments timed out. The
# archive priced this cap earlier: 8,000 cuts ~17% of turns, all of them tail
# (median 1,965, p90 8,626 here). 2,500 was tried once and failed because it cut the
# median. A truncated reply is not an error; `run()` tells the model to act.
MAX_REPLY_TOKENS = int(os.getenv("AVO_MAX_REPLY_TOKENS", "8192"))

# Playbook distillation: at this share of the window, before compacting, the agent
# gets one uncharged turn to write down what it knows. Early enough that the request
# carrying the prompt still fits; late enough that it fires only near a real reseed.
DISTILL_AT = 0.85
DISTILL_PROMPT = (
    "[Your conversation is nearly full and will be cleared after this turn. Only files "
    "survive. In ONE shell call, update the playbook:\n"
    "- GUIDE.md -- the working model: mechanics your evidence or report.md confirms, and "
    "what the goal appears to be.\n"
    "- WORKING.md -- working memory: the current plan, what you were about to try, and the "
    "hypotheses you have ruled out.\n"
    "You resume from those files, the board and world_model.py. This turn costs no "
    "inspection.]"
)

# How many tool calls the model gets in one segment before it must act.
#
# The first Kaggle probe spent **21 model turns to produce 2 actions** -- 22,434
# generated tokens per action against Corvid's 1,252. Left unbounded (the old
# default was 200) Qwen explores the workspace indefinitely: reading files,
# recomputing segmentations, rewriting world models. That is not wrong behaviour,
# it is unbudgeted behaviour, and at 25k tokens per private game it buys about
# one action.
#
# Thinking used to be off by default for the same reason: it is the dominant token
# sink for this model, and arXiv 2607.06764 reached 67.25% pass@2 with an
# open-weight model in non-thinking mode.
#
# It is ON now, because the reasoning did not survive contact with our own
# measurements. Every gate that correlates with the leaderboard says action
# *quality* is the constraint and action *count* is not: `reasoning_low_v1` cut
# tokens/action 51% and bought +88% actions for -19% levels, and v16 -- a
# non-thinking AVO run -- spent 262 tokens per action against Corvid's 1,308 and
# completed 4 levels against 26. Cheap actions are not the thing we are short of.
MAX_TURNS_PER_SEGMENT = 8

# Repair gets a tighter cap than play, because it cannot spend actions at all.
# Probe 2 spent 23 turns across two repair segments for **zero actions** -- a
# third of the whole turn budget on model-building that never got committed.
# Both hit the cap rather than finishing, so the cap was the only thing stopping
# them; making it smaller costs nothing that was being used well.
MAX_TURNS_REPAIR = 5

# Extra turns a *metered* segment may use beyond its inspection budget.
#
# VISTA executes one game action per turn -- observe, reason, act, and the frame
# that comes back becomes the next observation. Under that rule a 25-action
# segment needs at least 25 turns for the actions alone, which does not fit the
# unmetered `budget * 4` ceiling. The action budget itself is enforced by
# `should_stop()`; this is only a runaway guard.
METERED_TURN_HEADROOM = 100

# Matches an *invocation* of play.py, not a mention of it. `cat play.py` and
# `grep ACTION play.py` are inspection and must stay charged; only actually
# running it is free.
_PLAY_RE = re.compile(r"(?<!\w)(?:python3?|py)\s+(?:\./)?play\.py(?!\w)")


def _is_play(command: str) -> bool:
    """Whether this shell command spends an environment action."""
    return bool(_PLAY_RE.search(command or ""))

SHELL_TOOL = {
    "type": "function",
    "function": {
        "name": "shell",
        "description": (
            "Run one shell command in the game workspace and return its output. "
            "This is how you read the board, run Python, edit files, and take actions. "
            "Examples: `cat board.txt`, `cat actions.txt`, `python play.py ACTION3`, "
            "`python play.py ACTION6 12 34`, "
            "`python -c \"import wmlib; e=wmlib.load(); print(e.summary())\"`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to run."}
            },
            "required": ["command"],
        },
    },
}

SHELL_CLAUSE_UNMETERED = """
**Acting is what scores; inspecting is not, and only inspecting is rationed.** You get a small \
number of *inspection* calls before each check-in, and every tool result tells you how many \
remain. `python play.py ...` is free: it never uses one, and it never ends the segment. So the \
shape that works is a little looking and then as many moves as you can predict the result of -- \
keep playing until the board does something you did not expect, then look again. A segment that \
ends without a `play.py` call has bought nothing. When in doubt, take the action and read the \
result: the board after the move is better evidence than more staring at the board before it.
{tool_tail}"""

SHELL_CLAUSE_METERED = """
**One action per turn.** A `python play.py ...` call ends your turn: anything you queue behind it \
is refused, because it was chosen against a board that no longer exists. You will then be shown \
the board that action produced, and you decide again from there.

**Acting is what scores; inspecting is not, and only inspecting is rationed.** You get a small \
number of *inspection* calls before each check-in, and every tool result tells you how many \
remain. `play.py` does not consume one. A segment that ends without a `play.py` call has bought \
nothing. When in doubt, act and read the result: the board after the move is better evidence \
than more staring at the board before it.
{tool_tail}"""

# How to drive the one tool. Identical under both metering modes, so it lives in
# one place -- an earlier edit split the clause in two and silently dropped this
# paragraph from the unmetered variant.
_TOOL_TAIL = """
You act by calling the `shell` tool. Everything happens through it: `cat board.txt` to see \
the board, `cat actions.txt` for the legal actions, `python play.py ACTION3` to act, \
`python - <<'PY' ... PY` or `python -c "..."` to compute over the evidence, and a heredoc \
to rewrite {editable}. Run one command per call and read its output before deciding \
the next one.
"""


def system_prompt(world_model: bool = True, vision: bool = False,
                  meter_actions: bool = False) -> str:
    """Same task framing as the Claude arm, plus how to drive the tool.

    `world_model` gates the file this clause points the agent at, not just the
    clause in the base prompt. The `no_world_model` rung disables the verifier
    entirely, so naming `world_model.py` here would send the control arm off to
    write a file nothing ever checks -- the exact failure the base prompt's
    docstring warns about, leaking in through the tool instructions instead.

    `meter_actions` swaps the whole acting clause rather than editing it. The
    unmetered text tells the agent `play.py` "never ends the segment" and to
    "keep playing" in one turn, which is the exact opposite of what a metered
    loop does -- leaving it in place would be an instruction the harness
    silently overrules.
    """
    base = _claude_system_prompt(world_model=world_model, vision=vision)
    clause = SHELL_CLAUSE_METERED if meter_actions else SHELL_CLAUSE_UNMETERED
    tail = _TOOL_TAIL.format(
        editable="`world_model.py`" if world_model else "`GUIDE.md` and `WORKING.md`"
    )
    return base + clause.format(tool_tail=tail)


def _strip_images(node: Any) -> tuple[Any, int]:
    """Replace image payloads with a stub and count them.

    A rendered board is a ~4.1 KB base64 data URL (measured: 3,994-4,510 bytes over
    40 real v19 boards). Left in place, the character estimate below reads that as
    ~1,361 tokens against a true ~256-400 -- a 3.4x overstatement. Across an
    8-turn segment that is 10,888 phantom tokens of a 28,672 budget, so `_fit()`
    discards and reseeds the transcript early and repeatedly and the agent loses
    its own history mid-segment. The run then reads as a failed hypothesis instead
    of a bug, which is exactly the shape that has already cost two GPU runs
    (`mtp-spec` patched a frozen file; `motion-channel` computed a field a
    whitelist dropped).
    """
    if isinstance(node, dict):
        if node.get("type") == "image_url":
            return {"type": "image_url"}, 1
        out: dict = {}
        found = 0
        for key, value in node.items():
            stripped, count = _strip_images(value)
            out[key] = stripped
            found += count
        return out, found
    if isinstance(node, list):
        items = []
        found = 0
        for value in node:
            stripped, count = _strip_images(value)
            items.append(stripped)
            found += count
        return items, found
    return node, 0


def _estimate_tokens(payload: Any) -> int:
    """Cheap character-based estimate, same approach Corvid uses. Deliberately
    not a real tokenizer: the tokenizer lives inside the server process and
    calling it per trim would cost more than the trimming saves.

    Images are the one thing this cannot measure by length -- they are costed at a
    flat `IMAGE_TOKEN_COST` instead. See `_strip_images`.
    """
    stripped, images = _strip_images(payload)
    return len(json.dumps(stripped, default=str)) // 3 + images * IMAGE_TOKEN_COST


def _first_play_index(commands: list) -> Optional[int]:
    """Where the first environment action sits in one turn's tool calls."""
    for i, (_, cmd) in enumerate(commands):
        if _is_play(cmd):
            return i
    return None


def _user_message(text: str, image_url: Optional[str] = None) -> dict:
    """One user turn, as plain text or as text-plus-image content parts.

    The image goes **last**. `context.build_seed_prompt` orders the prompt by
    volatility, most stable first, so the vLLM prefix cache survives; the board
    image is the most volatile element in the turn and must not sit in front of
    GUIDE.md.
    """
    if not image_url:
        return {"role": "user", "content": text}
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image_url}},
        ],
    }


class VLLMSession:
    """A resumable tool-using conversation against a local OpenAI-compatible server.

    Interface-compatible with `ClaudeSession.run` so `loop.py` does not care
    which one it was handed.
    """

    def __init__(
        self,
        workspace_root: Path,
        model: str = DEFAULT_MODEL_ID,
        base_url: str = DEFAULT_BASE_URL,
        system_prompt: Optional[str] = None,
        replace_system_prompt: bool = True,
        effort: Optional[str] = None,
        context_window: int = CONTEXT_WINDOW,
        max_turns: int = MAX_TURNS_PER_SEGMENT,
        thinking: bool = True,
        distill: bool = False,
    ) -> None:
        self.thinking = thinking
        self.distill = distill
        self.root = Path(workspace_root)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt or globals()["system_prompt"](True)
        self.context_window = context_window
        self.max_turns = max_turns
        self.total_cost_usd = 0.0  # local serving is free; kept for interface parity
        self.session_id = "vllm-local"
        self.messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        self.total_tokens = 0
        self.completions = 0
        self.compactions = 0
        # Transient connection failures survived by retrying. Non-zero means the
        # server was refusing connections, which is worth seeing in a post-mortem.
        self.retries = 0
        # Replies cut off by MAX_REPLY_TOKENS; the cap's mechanism check.
        self.truncations = 0
        self.last_finish_reason: Optional[str] = None
        # Playbook distillation (AvoConfig.distill): asked once per compaction, then
        # the reseed follows on the next fit whether or not the agent wrote anything.
        self.distillations = 0
        self._distill_pending = False
        self._distill_uncharged = False

    # -- the tool ------------------------------------------------------------

    def _run_shell(self, command: str) -> str:
        if not command.strip():
            return "(empty command)"
        # The tool description promises bash (heredocs, `cat`), so ask for bash
        # where it exists. On Windows this falls back to cmd.exe, which is fine
        # for local validation but does not support heredocs -- the Kaggle
        # target is Linux.
        shell_exe = "/bin/bash" if os.path.exists("/bin/bash") else None
        try:
            proc = subprocess.run(
                command,
                shell=True,
                executable=shell_exe,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=SHELL_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return f"(command timed out after {SHELL_TIMEOUT_S}s)"
        except Exception as exc:  # a malformed command should not kill the run
            return f"(command failed to start: {type(exc).__name__}: {exc})"

        out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        out = out.strip() or "(no output)"
        if len(out) > TOOL_OUTPUT_CHARS:
            half = TOOL_OUTPUT_CHARS // 2
            out = f"{out[:half]}\n...[{len(out) - TOOL_OUTPUT_CHARS} chars elided]...\n{out[-half:]}"
        if proc.returncode != 0:
            out = f"(exit {proc.returncode})\n{out}"
        return out

    # -- context -------------------------------------------------------------

    def _fit(
        self,
        reseed: Optional[Callable[[], str]] = None,
        reseed_image: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        """Keep the request inside the window by **compacting, not evicting**.

        Corvid evicts the oldest message when the budget is exceeded
        (`tool_agent.py:1674`, `_drop_oldest_history_block`). Dropping from the
        front shifts every token after it, so vLLM's prefix cache -- which
        matches on a shared prefix -- is invalidated for the whole history. Since
        the budget is exceeded on essentially every turn (the 31,744-token window
        holds ~6 turns and the code asks for 30), the cache never warms: measured
        at 36.1% across two runs, with only the system prompt still hitting.

        We can do better because our memory is not the transcript. `GUIDE.md`,
        `world_model.py` and `evidence/` are on disk, so a conversation that has
        grown too long can simply be thrown away and reseeded from those files
        without losing anything. That restores a short, stable prefix instead of
        a long, perpetually-shifting one.
        """
        budget = self.context_window - REPLY_RESERVE_TOKENS
        if self._distill_pending:
            # The agent has had its turn to write the playbook; now drop the
            # transcript, even if that turn went to playing instead.
            self._distill_pending = False
        else:
            used = _estimate_tokens(self.messages)
            if self.distill and reseed is not None and used > DISTILL_AT * budget:
                # Ask before dropping. The reseed rebuilds from disk, so anything the
                # agent had worked out but not yet written down would be lost.
                self.messages.append({"role": "user", "content": DISTILL_PROMPT})
                self._distill_pending = True
                self._distill_uncharged = True
                self.distillations += 1
                return
            if used <= budget:
                return

        self.compactions += 1
        if reseed is not None:
            self.messages = [
                {"role": "system", "content": self.system_prompt},
                _user_message(reseed(), reseed_image() if reseed_image else None),
            ]
            return

        # No reseed callable: fall back to keeping the last complete user turn.
        for i in range(len(self.messages) - 1, 0, -1):
            if self.messages[i].get("role") == "user":
                self.messages = [self.messages[0], *self.messages[i:]]
                return
        del self.messages[1:-1]

    # -- the loop ------------------------------------------------------------

    def run(
        self,
        prompt: str,
        timeout_s: float = 900.0,
        resume: bool = True,
        should_stop: Optional[Callable[[], bool]] = None,
        reseed: Optional[Callable[[], str]] = None,
        reseed_image: Optional[Callable[[], Optional[str]]] = None,
        image_url: Optional[str] = None,
        observe_image: Optional[Callable[[], Optional[str]]] = None,
        meter_actions: bool = False,
        max_turns: Optional[int] = None,
    ) -> SessionResult:
        # Each segment starts a fresh conversation by default. The durable state
        # lives in the workspace, so the transcript is scratch: throwing it away
        # costs nothing and buys back a short, byte-stable prefix.
        if not resume:
            self.messages = [{"role": "system", "content": self.system_prompt}]
        self.messages.append(_user_message(prompt, image_url))

        budget = max_turns or self.max_turns
        deadline = time.monotonic() + timeout_s
        started = time.monotonic()
        turns = 0
        # Only turns that *do not play* are charged against the budget.
        #
        # The system prompt says "acting is what scores; inspecting is not" and
        # this loop then charged both identically, so a segment that inspected
        # seven times and played once was over. On the 2026-08-27 run the model
        # took **1.24 actions against a 25-action segment budget**, and the
        # zero-token classical fallback ended up taking 75% of every action in
        # the run. Metering the thing the prompt calls worthless, and not the
        # thing it calls valuable, was the whole cause.
        #
        # `hard_cap` still bounds the segment: a play call that is rejected by
        # the environment spends no action, so acting cannot be relied on to
        # terminate the loop on its own.
        inspections = 0
        # Under metering every action needs its own turn, so a segment of 25
        # actions cannot fit in `budget * 4` = 32 turns alongside its inspections.
        # The real bound there is `should_stop()`, which ends the segment when the
        # action budget is spent; this only has to stop a runaway.
        hard_cap = budget * 4 + (METERED_TURN_HEADROOM if meter_actions else 0)
        error: Optional[str] = None
        text = ""

        while inspections < budget and turns < hard_cap:
            if time.monotonic() >= deadline:
                error = f"segment timed out after {timeout_s}s"
                break
            if should_stop is not None and should_stop():
                break

            self._fit(reseed=reseed, reseed_image=reseed_image)
            # Only the turn that carries the distillation request is free.
            uncharged, self._distill_uncharged = self._distill_uncharged, False
            try:
                message = self._chat(timeout_s=max(30.0, deadline - time.monotonic()))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break

            assistant = {"role": "assistant", "content": message.get("content") or ""}
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            self.messages.append(assistant)
            text = assistant["content"] or text
            turns += 1

            if not tool_calls and getattr(self, "last_finish_reason", None) == "length":
                # Cut off by MAX_REPLY_TOKENS mid-thought. That is not the model
                # deciding it is done, so do not end the segment on it: charge an
                # inspection and ask for the decision the reasoning was heading to.
                self.truncations += 1
                inspections += 1
                self.messages.append({"role": "user", "content": (
                    "[Your reply hit the length limit before you called a tool. Stop "
                    "deliberating and act on your best current hypothesis: one `shell` "
                    "call now, preferably `python play.py ...`.]")})
                continue
            if not tool_calls:
                break  # the model stopped asking for anything: segment is over

            # Resolve every command before running any, so the turn can be
            # classified as acting or inspecting before the budget message is
            # written into the tool output.
            commands = []
            for call in tool_calls:
                args = call.get("function", {}).get("arguments") or "{}"
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"command": args}
                commands.append((call, str(args.get("command", ""))))

            play_at = _first_play_index(commands)
            dropped: list = []
            if play_at is None and not uncharged:
                inspections += 1
            elif meter_actions:
                # VISTA's cycle: observe, reason, execute ONE action, and let the
                # frame that comes back be the next observation. Anything the
                # model queued behind that action was decided against a board that
                # no longer exists, so it is refused rather than run blind.
                dropped = commands[play_at + 1:]
                commands = commands[: play_at + 1]
            left = budget - inspections

            for call, command in commands:
                output = self._run_shell(command)

                # Tell it what the budget is doing. Without this the model has no
                # idea it is being metered and will keep inspecting until cut off,
                # which is what produced 21 turns for 2 actions.
                #
                # Warn from a third of the budget rather than a fixed 4, so the
                # pressure scales with how tight the segment actually is.
                warn_at = max(2, budget // 3)
                if left <= 0:
                    output += ("\n\n[No inspection calls left. `python play.py <ACTION>` does "
                               "not use one" + ("." if meter_actions else
                               " and does not end the segment -- keep playing while "
                               "you can predict what happens.") + "]")
                elif left <= warn_at:
                    output += (f"\n\n[{left} of {budget} inspection calls left this segment. "
                               f"`play.py` calls do not count against this, so "
                               f"act rather than look.]")

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": output,
                    }
                )

            # Every tool_call must be answered or the next request is rejected,
            # so a refused command still gets a tool message saying why.
            for call, command in dropped:
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": (
                            "[not run: one action per turn. You acted, so the board has "
                            "changed and this command was chosen against the old one. "
                            "Look at the new board and decide again.]"
                        ),
                    }
                )

            # The frame the action produced becomes the next observation. This is
            # the half of "one action per turn" that matters: without it the model
            # acts, reads a text diff, and acts again without ever seeing the board
            # it is now standing on.
            if meter_actions and play_at is not None and observe_image is not None:
                shot = observe_image()
                if shot is not None:
                    self.messages.append(
                        _user_message("The board after that action:", shot)
                    )

        return SessionResult(
            ok=error is None,
            session_id=self.session_id,
            cost_usd=0.0,
            duration_ms=int((time.monotonic() - started) * 1000),
            num_turns=turns,
            text=text,
            error=error,
        )

    def _chat(self, timeout_s: float, thinking: Optional[bool] = None) -> dict:
        # Thinking is the dominant token sink for Qwen3.8 and can be toggled per
        # request. Left ON by default: it matches the control config, and
        # switching it off is a real behavioural change that deserves its own
        # gated draw rather than riding along with the planner.
        enable_thinking = self.thinking if thinking is None else thinking
        payload = {
            "model": self.model,
            "messages": self.messages,
            "tools": [SHELL_TOOL],
            "tool_choice": "auto",
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "max_tokens": MAX_REPLY_TOKENS,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        # Retry connection-level failures, not API errors.
        #
        # 25 games share one server, and a refused or reset connection is a
        # transient fact about the socket backlog, not about the request. Without
        # this a single refusal ends the segment and a few end the game: the
        # local 25-game sweep lost 9-13 games per arm to `WinError 10061` from a
        # single-threaded stub, which is exactly the shape a loaded vLLM presents
        # under burst. An HTTPError is the server answering, so it is raised
        # immediately -- retrying a 400 just spends the budget twice.
        deadline = time.monotonic() + max(1.0, timeout_s)
        body = None
        for attempt in range(CHAT_RETRIES + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no time left to reach the model after {attempt} attempts")
            try:
                with urllib.request.urlopen(request, timeout=remaining) as response:
                    body = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"server returned {exc.code}: {detail}") from exc
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
                if attempt >= CHAT_RETRIES:
                    raise
                delay = min(CHAT_RETRY_BACKOFF_S * (2 ** attempt),
                            max(0.0, deadline - time.monotonic()))
                logger.debug("chat attempt %d failed (%s); retrying in %.1fs",
                             attempt + 1, exc, delay)
                self.retries += 1
                if delay > 0:
                    time.sleep(delay)

        usage = body.get("usage") or {}
        self.total_tokens += int(usage.get("completion_tokens") or usage.get("total_tokens") or 0)
        self.completions += 1
        self.last_finish_reason = body["choices"][0].get("finish_reason")
        return body["choices"][0]["message"]
