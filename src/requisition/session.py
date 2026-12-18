"""One arm of the terminal chat, without the screen: its conversation, folder, meter, the commands it runs, its
simulated user, and what the tracker and the summary say about it. The screen is in tui.py.

The arms differ in two switches: merging (follow-ups merged into one request and answer at the tail) and artifacts
(file blocks in past answers sent as stubs, the current files once at the tail; see artifacts.py)."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import Conversation, Road, Turn
from .artifacts import SYSTEM as ARTIFACTS_SYSTEM, Artifacts
from .backends.base import Backend
from .eyes import Eyes, changed, pictures, png
from .jail import Ran
from .meter import Meter, chars
from .sandbox import Sandbox, Write

SYSTEM = """You are a helpful assistant in a chat in the user's terminal.

You can create or replace files in the user's working folder. To write a file, put its complete content in a \
fenced block whose info string is file: and the path relative to that folder, like this:

```file:notes/plan.md
# Plan
- first step
```

Rules for files: a relative path inside the folder; always the whole file, never a part or a diff; one block per \
file. If the file itself holds ``` lines, open and close its block with ```` instead. Text outside such blocks is \
shown to the user as usual."""

RUN = """

You can also run shell commands in that folder, to build and test what you wrote. Put them in a fenced block whose \
info string is run, after any file: blocks:

```run
g++ -Wall -o main main.cpp && ./main
```

The computer writes your files, runs each run block as a shell script in the folder (no network, {timeout} seconds \
at most), and sends you back each command's exit code and output. Read them, fix what failed, and run again. When \
everything works, answer without a run block."""

NO_RUN = "\n\nYou cannot run code or commands, and nothing you write is run."

AUTO = """You play a person who works with an AI assistant toward a goal. Write the person's next message to the \
assistant.

The goal:
<<<
{goal}
>>>

The files in the assistant's folder now: {files}

{last}

Reply in JSON. "done": true only if the results show the goal is met (judge by what the computer printed, not by \
what the assistant claims). "message": your next message to the assistant, short, as a person would write it: \
ask for the next step, say what is wrong, or ask it to fix the errors; "" when done."""
AUTO_SHAPE = {"type": "object", "required": ["done", "message"],
              "properties": {"done": {"type": "boolean"}, "message": {"type": "string"}}}

ARMS = {"off": (False, False), "on": (True, False), "art": (False, True), "both": (True, True)}  # merging, artifacts
FILES_SHARE = 0.4   # an artifacts arm's current files get at most this share of the context window

SUMMARY_ROWS = [("messages typed", "messages_typed"), ("messages in the final context", "messages_in_context"),
                ("turns merged away", "turns_merged_away"), ("peak context, tokens", "peak_context_tokens"),
                ("peak context, % of --ctx", "peak_context_percent"), ("tokens processed", "tokens_processed"),
                ("side calls", "side_calls"), ("seconds", "seconds"), ("steps run", "steps_run"),
                ("out of context at message", "out_of_context_at_message"),
                ("out of context at minute", "out_of_context_at_minute"),
                ("goal reported done", "goal_reported_done"), ("finished at minute", "finished_at_minute"),
                ("simulated user calls", "auto_calls"), ("simulated user tokens", "auto_tokens"),
                ("file bytes kept out by stubs", "file_bytes_not_sent"), ("pictures made", "pictures_made"),
                ("newest picture", "newest_picture"), ("eyes calls", "eyes_calls"), ("eyes seconds", "eyes_seconds")]
SEEN_CHARS = 500    # the most of a picture's description that goes into the computer's message


def trim(text: str, room: int) -> str:
    """Text cut to about `room` characters, keeping its head and its tail."""
    if len(text) <= room:
        return text
    half = max(0, room - 30) // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half:,} characters cut ...]\n{text[len(text) - half:]}"


def computer_message(rans: list[Ran], room: int) -> str:
    """What the computer sends back after running the commands: each one's exit code and output, cut to fit `room`
    characters in all, with no ``` in it. Kept under the size and code-fence limits of the structure rules, so on the
    merging side a run's results go through the keep-or-merge decision like any message: a compile error after a
    request is a refinement of it, the failure becoming a constraint."""
    head = "(The computer ran the commands from your last answer, in your folder. This is not the person.)\n"
    each = (room - len(head)) // max(1, len(rans))
    parts = [head]
    for ran in rans:
        lines = ran.command.strip().splitlines() or [""]
        shown = lines[0][:100] + (" …" if len(lines) > 1 or len(lines[0]) > 100 else "")
        status = f"exit code {ran.code}" if ran.code is not None else ran.note
        top = f"\n$ {shown}\n{status}\n"
        output = trim(ran.output.replace("```", "'''").rstrip(), max(0, each - len(top) - 20))
        parts.append(top + "".join(f"    {line}\n" for line in output.splitlines()))
    return "".join(parts)


class Side:
    """One chat and what is known about it: its conversation, folder, meter, merges, files, the commands it ran, its
    simulated user, and whether it ran out of context."""

    def __init__(self, name: str, conv: Conversation, sandbox: Sandbox, meter: Meter, ctx: int, reserve: int,
                 runner: Callable[..., Ran] | None = None, run_timeout: float = 30.0, eyes: Eyes | None = None):
        self.name, self.conv, self.sandbox, self.meter = name, conv, sandbox, meter
        self.ctx = ctx                    # the context window, in tokens
        self.reserve = reserve            # room kept for the answer
        self.runner = runner              # runs a command in the jail; None: commands are never run
        self.run_timeout = run_timeout
        self.auto_meter = Meter(meter.backend)   # the simulated user's calls, counted apart
        self.typed = 0                    # messages this side was sent and answered (yours and the simulated user's)
        self.steps = 0                    # times the computer ran commands
        self.labels: dict[str, str] = {}  # turn id -> who wrote it, when not you ("the computer", "you (auto)")
        self.merges: list[tuple[str, list[Turn]]] = []   # (merged request id, the turns it took out)
        self.writes: list[Write] = []     # every file write, rejected ones included
        self.last_runs: list[Ran] = []
        self.eyes = eyes                  # describes the pictures the commands make; None: nobody looks
        self.seen = pictures(sandbox.root)   # the pictures as they were at the last look
        self.last_seen = ""               # what the eyes said after the last run
        self.pictures_made = 0            # pictures found new or changed after a run
        self.newest_picture: str | None = None
        self.eyes_calls = 0               # counted apart from the arm's tokens
        self.eyes_seconds = 0.0
        self.started: float | None = None   # when its model call began; None when it is not thinking
        self.waiting = False              # its turn comes after the other side's
        self.out_at: int | None = None    # the message it ran out of context at
        self.out_minute: float | None = None
        self.done_minute: float | None = None   # auto mode: when its simulated user said done (or gave up)
        self.goal_done = False
        self.step = "thinking…"           # what the model is doing now
        self.thinking = ""                # the answer being streamed: the reasoning (never put in the chat) ...
        self.answer = ""                  # ... and the answer; both written by the worker thread
        meter.on_step, meter.on_stream = self._step, self._stream
        self.auto_meter.on_step = lambda name: self._step("the simulated user is writing…")

    def _step(self, name: str) -> None:
        self.step = name
        if name == "answering…":
            self.thinking = self.answer = ""

    def _stream(self, kind: str, piece: str) -> None:
        if kind == "thinking":
            self.thinking += piece
        else:
            self.answer += piece

    def fits(self, text: str) -> bool:
        """Whether the next call fits in the window. Checked here, before sending, because a server sent too much
        drops the oldest messages without saying so. The chat as it now stands plus the new message, at the server's
        own tokens per character from the last answer, plus room for the answer."""
        size = chars(self.conv.messages() + [self.conv.new_message(text)]) * self.meter.per_char
        return size + self.reserve <= self.ctx

    def run(self, command: str) -> Ran:
        self.step = f"running: {command.strip().splitlines()[0][:60] if command.strip() else ''}"
        return self.runner(self.sandbox.root, command, timeout=self.run_timeout, stop=self.meter.stop)

    def look(self) -> str:
        """After a run: find the pictures that are new or changed, and with eyes have the newest one described.
        Returns the line for the computer's message ("" when there is nothing to say). A failure is said, not
        raised."""
        now = pictures(self.sandbox.root)
        new, self.seen = changed(self.seen, now), now
        if not new:
            return ""
        name, path = new[0], self.sandbox.root / new[0]
        self.pictures_made += len(new)
        self.newest_picture = str(path)
        if not self.eyes:
            return ""
        try:
            picture = png(path)
        except Exception as e:
            return f"The picture {name} could not be read as a picture: {e}"
        self.step = f"the eyes model is looking at {name}…"
        start = time.monotonic()
        try:
            text = self.eyes.describe(picture)
        except Exception as e:
            return f"The picture {name} could not be described: the eyes model did not answer ({e})."
        finally:
            self.eyes_calls += 1
            self.eyes_seconds += time.monotonic() - start
        text = trim(text.replace("`" * 3, "'" * 3), SEEN_CHARS)     # no fence in the computer's message
        return f"The picture {name} shows: {text}"

    def next_auto(self, goal: str) -> dict:
        """The simulated user's next message: the same model with a fresh context each time, seeing only the goal,
        the folder's files, this side's last answer and its last run results. Returns {"done", "message"}; an
        unreadable reply counts as done, so a confused simulated user ends its side instead of looping."""
        files = ", ".join(f"{p.relative_to(self.sandbox.root)} ({p.stat().st_size:,} bytes)"
                          for p in sorted(self.sandbox.root.rglob("*"))
                          if p.is_file() and ".requisition" not in p.parts)[:2000] or "none yet"
        answers = [t.content for t in self.conv.turns if t.role == "assistant"]
        last = (f"The assistant's last answer:\n<<<\n{trim(answers[-1], 3000)}\n>>>" if answers
                else "The assistant has not been asked anything yet.")
        if self.last_runs:
            last += "\n\nThe computer's last results:\n" + computer_message(self.last_runs, 1500)
            last += f"\n{self.last_seen}" if self.last_seen else ""
        system = [{"role": "system", "content": self.conv.system}] if self.conv.system else []
        task = {"role": "user", "content": AUTO.format(goal=goal, files=files, last=last)}
        reply = self.auto_meter.chat(system + [task], AUTO_SHAPE, {"temperature": 0.7, "max_tokens": 1024})
        try:
            data = json.loads(reply.text)
            return {"done": bool(data["done"]), "message": str(data["message"]).strip()}
        except (ValueError, KeyError, TypeError):
            return {"done": True, "message": "", "unreadable": True}

    def on_road(self) -> int:
        return sum(len(turns) for _, turns in self.merges)

    def tracker(self) -> str:
        """One line, name first, then a 10-character bar (a watcher reads the arms' names and bars off this shape):
        context used now, messages, tokens processed and side calls, seconds, runs, then OUT OF CONTEXT or GOAL
        DONE."""
        m, est = self.meter, "~" if self.meter.estimated else ""
        full = min(1.0, m.context / self.ctx)
        bar = "█" * round(10 * full) + "░" * (10 - round(10 * full))
        road = f", {self.on_road()} on the road" if self.merges or self.conv.merging else ""
        runs = f" · {self.steps} runs" + (f", {self.pictures_made} pictures" if self.pictures_made else "")
        out = f"   OUT OF CONTEXT at message {self.out_at}" if self.out_at else ""
        done = "   GOAL DONE" if self.goal_done else ""
        return (f"{self.name:<5}{bar} {m.context / self.ctx:4.0%} {est}{m.context:,} tokens · messages: "
                f"{self.typed} typed, {len(self.conv.turns)} in context{road} · {est}{m.tokens:,} tokens processed, "
                f"{m.side_calls} side calls · {m.seconds:.0f} s{runs}{out}{done}")

    def summary(self) -> dict:
        m = self.meter
        return {"messages_typed": self.typed, "messages_in_context": len(self.conv.turns),
                "turns_merged_away": self.on_road(), "peak_context_tokens": m.peak,
                "peak_context_percent": round(100 * m.peak / self.ctx, 1), "tokens_processed": m.tokens,
                "side_calls": m.side_calls, "seconds": round(m.seconds, 1), "steps_run": self.steps,
                "out_of_context_at_message": self.out_at, "out_of_context_at_minute": self.out_minute,
                "goal_reported_done": self.goal_done, "finished_at_minute": self.done_minute,
                "auto_calls": self.auto_meter.calls, "auto_tokens": self.auto_meter.tokens,
                "file_bytes_not_sent": self.conv.unsent if self.conv.files else None,
                "pictures_made": self.pictures_made, "newest_picture": self.newest_picture,
                "eyes_calls": self.eyes_calls if self.eyes else None,
                "eyes_seconds": round(self.eyes_seconds, 1) if self.eyes else None,
                "token_counts": "estimated (characters / 4)" if m.estimated else "the server's own"}


def make_side(name: str, backend: Backend, root: Path, merging: bool, ctx: int, reserve: int,
              road: Path | None = None, system: str = SYSTEM + NO_RUN, runner: Callable[..., Ran] | None = None,
              run_timeout: float = 30.0, artifacts: bool = False, eyes: Eyes | None = None) -> Side:
    """A side with its own folder, and its own road in <folder>/.requisition/road.db unless `road` is given.
    Commands are run only with a `runner` (jail.run). With `artifacts`, file blocks in past answers are sent as
    stubs and the current files go with the newest message, in at most FILES_SHARE of `ctx`."""
    road = road or root / ".requisition" / "road.db"
    road.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    meter, sandbox = Meter(backend), Sandbox(root)
    files = Artifacts(sandbox, int(FILES_SHARE * ctx), lambda: meter.per_char) if artifacts else None
    conv = Conversation(meter, system=system + (ARTIFACTS_SYSTEM if artifacts else ""), road=Road(str(road)),
                        merging=merging, files=files, conv_id=datetime.now().strftime(f"{name}-%Y%m%d-%H%M%S"))
    return Side(name, conv, sandbox, meter, ctx, reserve, runner, run_timeout, eyes)


def make_arm(name: str, backend: Backend, root: Path, ctx: int, reserve: int, **kwargs) -> Side:
    """One of ARMS, in <root>/<name>."""
    merging, artifacts = ARMS[name]
    return make_side(name, backend, root / name, merging, ctx, reserve, artifacts=artifacts, **kwargs)


def system_prompt(runs: bool, run_timeout: float, rules: str = "") -> str:
    """The system prompt for every side: files, then commands (or none), then the person's CR.md."""
    text = SYSTEM + (RUN.format(timeout=f"{run_timeout:.0f}") if runs else NO_RUN)
    return text + (f"\n\nThe person's standing instructions (CR.md):\n\n{rules.strip()}" if rules.strip() else "")


def summary_text(summary: dict) -> str:
    def cell(value) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, str):
            return value if len(value) <= 13 else "…" + value[-12:]
        return "-" if value is None else format(value, ",")
    names = list(summary["sides"])
    lines = [" " * 31 + "".join(f"{name:>14}" for name in names)]
    for label, key in SUMMARY_ROWS:
        lines.append(f"{label:<31}" + "".join(f"{cell(summary['sides'][name][key]):>14}" for name in names))
    return "\n".join(lines)


def minutes_since(start: float) -> float:
    return round((time.monotonic() - start) / 60, 1)
