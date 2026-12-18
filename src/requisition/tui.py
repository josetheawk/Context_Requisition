"""A full-screen terminal chat with a local model, kept as state, not history.

By default the screen is split in two, to compare: on the left a plain chat (merging off), on the right the same
chat with merging on. Each message goes to both, the left first, then the right, never at once: one graphics card
serves one request at a time. `--single` gives one chat instead.

    requisition-chat                                  # split; the files go in ./off/ and ./on/
    requisition-chat --single --dir ~/scratch         # one chat; the files go in ~/scratch

Across the top, for each side: the context used now, the messages, the tokens processed (side calls included) and
the seconds. A side whose next prompt would not fit in --ctx stops there ("out of context"); the other carries on
alone. Quitting (or Ctrl+S) prints a summary and saves it as <dir>/summary.json.

The model writes a file by answering with a ```file:path block (see sandbox.py). Code writes it only inside that
side's folder. Nothing the model writes is ever run."""
from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

try:
    from textual import events
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.screen import ModalScreen
    from textual.widgets import Collapsible, Footer, Header, Markdown, OptionList, Static, TextArea
    from textual.widgets.option_list import Option
except ImportError:
    raise SystemExit("The terminal chat needs Textual: pip install 'context-requisition[tui]'")

from . import MERGE, Conversation, Decision, OllamaBackend, OpenAICompatBackend, Road, Turn
from .backends.base import Backend
from .meter import Meter, Stopped, chars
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
shown to the user as usual. You cannot run code or commands, and nothing you write is run."""

ROAD_LABELS = ("the request", "its answer", "your message, merged in")   # a merge's road, in this order
CACHE_NOTE = ("Both sides take turns on one model, so each pushes the other's cached prefix out and both pay full "
              "prompt processing: compare tokens, not seconds.")
SUMMARY_ROWS = [("messages typed", "messages_typed"), ("messages in the final context", "messages_in_context"),
                ("turns merged away", "turns_merged_away"), ("peak context, tokens", "peak_context_tokens"),
                ("peak context, % of --ctx", "peak_context_percent"), ("tokens processed", "tokens_processed"),
                ("side calls", "side_calls"), ("seconds", "seconds"),
                ("out of context at message", "out_of_context_at_message")]


class Side:
    """One chat and what is known about it: its conversation, folder, meter, merges, files, and whether it ran out
    of context."""

    def __init__(self, name: str, conv: Conversation, sandbox: Sandbox, meter: Meter, ctx: int, reserve: int):
        self.name, self.conv, self.sandbox, self.meter = name, conv, sandbox, meter
        self.ctx = ctx                    # the context window, in tokens
        self.reserve = reserve            # room kept for the answer
        self.typed = 0                    # messages this side was sent and answered
        self.merges: list[tuple[str, list[Turn]]] = []   # (merged request id, the turns it took out)
        self.writes: list[Write] = []     # every file write, rejected ones included
        self.started: float | None = None   # when its model call began; None when it is not thinking
        self.waiting = False              # its turn comes after the other side's
        self.out_at: int | None = None    # the message it ran out of context at
        self.step = "thinking…"           # what the model is doing now
        self.thinking = ""                # the answer being streamed: the reasoning (never put in the chat) ...
        self.answer = ""                  # ... and the answer; both written by the worker thread
        meter.on_step, meter.on_stream = self._step, self._stream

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
        size = (chars(self.conv.messages()) + len(text)) * self.meter.per_char
        return size + self.reserve <= self.ctx

    def on_road(self) -> int:
        return sum(len(turns) for _, turns in self.merges)

    def tracker(self) -> str:
        """One line: context used now, then messages, then tokens processed and side calls, then seconds."""
        m, est = self.meter, "~" if self.meter.estimated else ""
        full = min(1.0, m.context / self.ctx)
        bar = "█" * round(10 * full) + "░" * (10 - round(10 * full))
        road = f", {self.on_road()} on the road" if self.merges or self.conv.merging else ""
        out = f"   OUT OF CONTEXT at message {self.out_at}" if self.out_at else ""
        return (f"{self.name:<5}{bar} {m.context / self.ctx:4.0%} {est}{m.context:,} tokens · messages: "
                f"{self.typed} typed, {len(self.conv.turns)} in context{road} · {est}{m.tokens:,} tokens processed, "
                f"{m.side_calls} side calls · {m.seconds:.0f} s{out}")

    def summary(self) -> dict:
        m = self.meter
        return {"messages_typed": self.typed, "messages_in_context": len(self.conv.turns),
                "turns_merged_away": self.on_road(), "peak_context_tokens": m.peak,
                "peak_context_percent": round(100 * m.peak / self.ctx, 1), "tokens_processed": m.tokens,
                "side_calls": m.side_calls, "seconds": round(m.seconds, 1), "out_of_context_at_message": self.out_at,
                "token_counts": "estimated (characters / 4)" if m.estimated else "the server's own"}


def make_side(name: str, backend: Backend, root: Path, merging: bool, ctx: int, reserve: int,
              road: Path | None = None) -> Side:
    """A side with its own folder, and its own road in <folder>/.requisition/road.db unless `road` is given."""
    road = road or root / ".requisition" / "road.db"
    road.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    meter = Meter(backend)
    conv = Conversation(meter, system=SYSTEM, road=Road(str(road)), merging=merging,
                        conv_id=datetime.now().strftime(f"{name}-%Y%m%d-%H%M%S"))
    return Side(name, conv, Sandbox(root), meter, ctx, reserve)


def summary_text(summary: dict) -> str:
    names = list(summary["sides"])
    lines = [" " * 31 + "".join(f"{name:>14}" for name in names)]
    for label, key in SUMMARY_ROWS:
        cells = [summary["sides"][name][key] for name in names]
        lines.append(f"{label:<31}" + "".join(f"{'no' if c is None else format(c, ','):>14}" for c in cells))
    return "\n".join(lines)


class Composer(TextArea):
    """The input. Enter sends; Shift+Enter (in terminals that report it) or Ctrl+J starts a new line."""

    BINDINGS = [Binding("enter", "app.send", "Send"),
                Binding("shift+enter,ctrl+j", "newline", "New line", key_display="shift+enter/^j")]

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":          # TextArea would take Enter as a new line before any binding is checked
            event.stop()
            event.prevent_default()
            await self.run_action("app.send")
        else:
            await super()._on_key(event)

    def action_newline(self) -> None:
        self.insert("\n")


class TurnView(Markdown):
    """One message in a chat. `turn` is None for a message still being sent."""

    def __init__(self, turn: Turn | None, text: str = ""):
        mine = turn is None or turn.role == "user"
        super().__init__(turn.content if turn else text, classes="you" if mine else "model")
        self.turn = turn
        if turn is None:
            self.border_title = "you · sending"
        elif mine:
            self.border_title = "you · merged request" if turn.merged else "you"
        else:
            self.border_title = "model" if turn.finished else "model · did not finish"


class TextModal(ModalScreen):
    """Plain text over the chat, exactly as it is, one box per (title, text); Escape closes it."""

    BINDINGS = [Binding("escape", "dismiss", "Close")]

    def __init__(self, *parts: tuple[str, str]):
        super().__init__()
        self.parts = parts

    def compose(self) -> ComposeResult:
        with Horizontal():
            for title, text in self.parts:
                area = TextArea(text, read_only=True)
                area.border_title = title
                yield area


class LiveView(Vertical):
    """An answer as it streams in: the model's thinking in dim text, folded once the answer starts, then the
    answer."""

    def compose(self) -> ComposeResult:
        with Collapsible(title="thinking", collapsed=False):
            yield Static(classes="thinking", markup=False)
        yield Markdown(classes="answer")

    def show(self, thinking: str, answer: str) -> None:
        self.query_one(".thinking", Static).update(thinking[-4000:])
        if answer and answer != getattr(self, "shown", ""):
            self.query_one(Collapsible).collapsed = True
            self.query_one(".answer", Markdown).update(answer)
            self.shown = answer


class Pane(Vertical):
    """One side on screen: its status line, its chat, and a panel with the last decision, the road and the files."""

    def __init__(self, side: Side, road: bool):
        super().__init__(id=f"pane-{side.name}")
        self.side = side
        self.has_road = road

    def compose(self) -> ComposeResult:
        yield Static(classes="status", markup=False)
        with Horizontal():
            yield VerticalScroll(classes="chat")
            with VerticalScroll(classes="panel"):
                yield Static("Nothing sent yet.", classes="decision", markup=False)
                if self.has_road:
                    yield OptionList(classes="road")
                yield Static(classes="files", markup=False)

    def on_mount(self) -> None:
        titles = {".decision": "Last decision", ".road": "Road (Enter opens)", ".files": "Files written"}
        for selector, title in titles.items():
            for widget in self.query(selector):
                widget.border_title = title
        self.query_one(".chat").anchor()
        self.show()

    def add_pending(self, text: str) -> None:
        self.query_one(".chat").mount(TurnView(None, text))

    def show(self) -> None:
        """Make the chat match the turns (only the tail ever changes, so only the tail is redrawn), then the panel."""
        chat, turns = self.query_one(".chat"), self.side.conv.turns
        shown = list(chat.query(TurnView))
        same = 0
        for view, turn in zip(shown, turns):
            if view.turn != turn:
                break
            same += 1
        for view in [*shown[same:], *chat.query(LiveView)]:
            view.remove()
        chat.mount_all([TurnView(turn) for turn in turns[same:]])
        for road in self.query(".road").results(OptionList):
            road.clear_options()         # each merge is listed by the message that was merged in
            road.add_options([Option(f"{n}. {taken[-1].content[:30]}") for n, (_, taken) in
                              enumerate(self.side.merges, 1)] or [Option("None yet.", disabled=True)])
        files = [f"{'+' if w.ok else 'x'} {w.path}: {w.note}" for w in self.side.writes]
        self.query_one(".files", Static).update("\n".join(files) or "None yet.")
        self.show_status()

    def show_live(self) -> None:
        """The answer streaming in, if any."""
        if not (self.side.thinking or self.side.answer):
            return
        chat = self.query_one(".chat")
        live = next(iter(chat.query(LiveView)), None)
        if live is None:
            live = LiveView()
            chat.mount(live)
            self.call_after_refresh(live.show, self.side.thinking, self.side.answer)
        else:
            live.show(self.side.thinking, self.side.answer)

    def show_decision(self, d: Decision) -> None:
        if d.action == MERGE:
            text = f"MERGED into one request:\n\n{d.request}"
            for drop in d.lost:
                text += (f"\n\nThe new answer has {drop['new']} {drop['kind']} pieces, the old had {drop['old']}. "
                         "The old answer is on the road.")
        else:
            text = f"KEPT as a new turn: {d.why}"
        self.query_one(".decision", Static).update(text)

    def show_status(self) -> None:
        s = self.side
        if s.out_at:
            line = (f"OUT OF CONTEXT at message {s.out_at} (peak {s.meter.peak / s.ctx:.0%} of {s.ctx:,}): "
                    "this side takes no more messages")
        elif s.started is not None:
            line = f"{s.step} {time.monotonic() - s.started:.0f} s"
        elif s.waiting:
            line = "waiting for the other side"
        elif s.conv.merging:
            line = "merging on: the model decides whether each message is new or refines the last"
        else:
            line = "merging off: every message is a new turn, as in a plain chat"
        status = self.query_one(".status", Static)
        status.update(f"{s.name.upper()} · {line}")
        status.set_class(bool(s.out_at), "out")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        _, turns = self.side.merges[event.option_index]
        text = "\n\n".join(f"── {label} ──\n{turn.content}" for label, turn in zip(ROAD_LABELS, turns))
        self.app.push_screen(TextModal((f"Merge {event.option_index + 1}: the turns it took out (Esc closes)", text)))


class ChatApp(App):
    TITLE = "Context Requisition"
    CSS = """
    #tracker { height: auto; border: round $primary; padding: 0 1; }
    #panes { height: 1fr; }
    Pane { width: 1fr; }
    #pane-off { border-right: solid $primary; }
    Pane .status { height: auto; padding: 0 1; color: $text-muted; }
    Pane .status.out { color: $error; text-style: bold; }
    Pane .chat { width: 1fr; padding: 0 1; }
    Pane .panel { width: 34%; max-width: 44; }
    Pane .panel > * { height: auto; border: round $primary; padding: 0 1; }
    Pane .road { max-height: 10; }
    TurnView { border: round $secondary; padding: 0 1; margin: 0 0 1 0; }
    TurnView.you { border: round $accent; }
    LiveView { height: auto; border: round $secondary; padding: 0 1; }
    LiveView .thinking { color: $text-muted; text-style: italic; }
    LiveView Collapsible { padding: 0; border: none; }
    Composer { height: 5; }
    TextModal { align: center middle; }
    TextModal Horizontal { width: 95%; height: 90%; }
    TextModal TextArea { width: 1fr; height: 100%; }
    """
    BINDINGS = [Binding("ctrl+n", "send('keep')", "Send as new"),
                Binding("ctrl+r", "send('merge')", "Send as refinement"),
                Binding("ctrl+b", "undo", "Undo merge"),
                Binding("ctrl+t", "model_sees", "Model sees"),
                Binding("ctrl+o", "toggle_merging", "Merging on/off"),
                Binding("ctrl+s", "summary", "Summary"),
                Binding("ctrl+x", "stop", "Stop"),
                Binding("ctrl+q", "quit", "Quit", priority=True)]

    def __init__(self, sides: list[Side], model: str = "", summary_path: Path | None = None):
        super().__init__()
        self.sides = sides
        self.main = sides[-1]             # the merging side: the keys act on it
        self.summary_path = summary_path
        self.model = model
        self.busy = False                 # a message is on its way to the sides
        self.only_main = False            # after an undo, the next send goes to the merging side alone
        folders = " and ".join(str(side.sandbox.root) for side in sides)
        self.sub_title = f"{model} · files go in {folders}"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="tracker", markup=False)
        with Horizontal(id="panes"):
            for side in self.sides:
                yield Pane(side, road=side is self.main)
        yield Composer(id="input")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#tracker").border_title = "Context used, messages, tokens processed, seconds"
        self.query_one(Composer).focus()
        self.set_interval(0.25, self.tick)
        self.show_tracker()

    def pane(self, side: Side) -> Pane:
        return self.query_one(f"#pane-{side.name}", Pane)

    def tick(self) -> None:
        for side in self.sides:
            if side.started is not None:
                self.pane(side).show_status()
                self.pane(side).show_live()

    def show_tracker(self) -> None:
        lines = [side.tracker() for side in self.sides]
        if len(self.sides) > 1:
            lines.append(CACHE_NOTE)
        self.query_one("#tracker", Static).update("\n".join(lines))

    # ---- sending ----------------------------------------------------------------------------------------------------
    def action_send(self, send_as: str | None = None) -> None:
        """Send the input to every side that still has room. `send_as` ("keep" or "merge") is for the merging side
        only; the plain side always keeps."""
        composer = self.query_one(Composer)
        text = composer.text.strip()
        if not text:
            return
        if self.busy:
            self.notify("Still thinking: wait for the answer.")
            return
        sides = [s for s in ([self.main] if self.only_main else self.sides) if s.out_at is None]
        if not sides:
            self.notify("Out of context: no side takes more messages. Ctrl+S shows the summary.")
            return
        composer.clear()
        self.busy, self.only_main = True, False
        for side in self.sides:
            side.meter.stop.clear()
        for side in sides:
            side.waiting = True
            self.pane(side).add_pending(text)
            self.pane(side).show_status()
        # a daemon thread, so quitting never waits for a slow model; the UI is only touched through call_from_thread
        threading.Thread(target=self.ask, args=(sides, text, send_as), daemon=True).start()

    def ask(self, sides: list[Side], text: str, send_as: str | None) -> None:
        """Runs in the worker thread: one side after the other, never two calls at once."""
        answered = 0
        for side in sides:
            if not side.fits(text):
                self.call_from_thread(self.ran_out, side)
                continue
            self.call_from_thread(self.begin, side)
            try:
                answer, decision = side.conv.send(text, send_as=send_as if side is self.main else None)
            except Exception as e:        # the server is down or answered with an error: nothing changed
                self.call_from_thread(self.failed, side, e)
            else:
                answered += 1
                self.call_from_thread(self.answered, side, answer, decision)
        self.call_from_thread(self.done, text, answered)

    def begin(self, side: Side) -> None:
        side.waiting, side.started = False, time.monotonic()
        side.step, side.thinking, side.answer = "thinking…", "", ""
        self.pane(side).show_status()

    def answered(self, side: Side, answer: str, decision: Decision) -> None:
        side.started = None
        side.thinking = side.answer = ""
        side.typed += 1
        if decision.action == MERGE:
            merged_id = side.conv.turns[-2].id
            side.merges.append((merged_id, side.conv.road(merged_id)))
        side.writes += side.sandbox.write_all(answer)
        if side.meter.context >= side.ctx:      # the server's own counts say the window is full
            side.out_at = side.typed
        self.pane(side).show_decision(decision)
        self.pane(side).show()
        self.show_tracker()

    def ran_out(self, side: Side) -> None:
        side.waiting, side.out_at = False, side.typed + 1
        self.pane(side).show()
        self.show_tracker()

    def failed(self, side: Side, error: Exception) -> None:
        side.started = None
        side.thinking = side.answer = ""
        if isinstance(error, Stopped):
            self.notify(f"{side.name}: stopped; nothing changed on this side.")
        else:
            self.notify(f"{side.name}: the model server did not answer: {error}", severity="error", timeout=10)
        self.pane(side).show()

    def done(self, text: str, answered: int) -> None:
        self.busy = False
        if not answered:
            self.give_back(text)          # no side took it
        self.show_tracker()

    def give_back(self, text: str) -> None:
        """Put a message back in the input, unless something new is being typed there."""
        composer = self.query_one(Composer)
        if not composer.text.strip():
            composer.text = text
            composer.move_cursor(composer.document.end)

    # ---- the other keys ---------------------------------------------------------------------------------------------
    def action_stop(self) -> None:
        """Cut the model off. The answer being written is dropped and nothing in the chat changes."""
        if self.busy:
            for side in self.sides:
                side.meter.stop.set()
    def action_undo(self) -> None:
        if self.busy:
            self.notify("Wait for the answer first.")
            return
        side = self.main
        merged_id = side.conv.turns[-2].id if len(side.conv.turns) >= 2 else ""
        try:
            typed = side.conv.undo()
        except ValueError as e:
            self.notify(str(e))
            return
        side.merges = [m for m in side.merges if m[0] != merged_id]
        side.typed -= 1
        self.give_back(typed)
        note = "Your message is in the input again."
        if len(self.sides) > 1:
            self.only_main = True
            note += f" The next send goes to {side.name.upper()} alone (the other side already has it)."
        self.pane(side).query_one(".decision", Static).update(f"UNDONE: the last pair is back as it was. {note}")
        self.pane(side).show()
        self.show_tracker()

    def action_model_sees(self) -> None:
        parts = []
        for side in self.sides:
            messages = side.conv.messages()
            text = "\n\n".join(f"── {m['role']} ──\n{m['content']}" for m in messages)
            parts.append((f"{side.name.upper()}: {len(messages)} messages, ~{chars(messages) // 4:,} tokens "
                          "(Esc closes)", text))
        self.push_screen(TextModal(*parts))

    def action_toggle_merging(self) -> None:
        self.main.conv.merging = not self.main.conv.merging
        self.notify(f"{self.main.name.upper()}: merging {'on' if self.main.conv.merging else 'off'} "
                    "from the next send.")
        self.pane(self.main).show_status()

    def summary(self) -> str:
        """The summary as text, saved as JSON to `summary_path` too."""
        summary = {"model": self.model, "ctx": self.main.ctx, "reserve": self.main.reserve,
                   "at": datetime.now().isoformat(timespec="seconds"),
                   "sides": {side.name: side.summary() for side in self.sides}}
        if self.summary_path:
            self.summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        return summary_text(summary)

    def action_summary(self) -> None:
        where = f"Saved to {self.summary_path}. " if self.summary_path else ""
        self.push_screen(TextModal((f"Summary. {where}(Esc closes)", self.summary())))

    async def action_quit(self) -> None:
        self.exit(self.summary())         # main() prints it once the screen is back to normal


OURS = {".requisition", "CR.md", "GOAL.md", "summary.json"}   # what the chat itself keeps in the start folder


def check_folder(root: Path, split: bool, ask=input) -> bool:
    """Say what is in the start folder before starting, and let the person choose. False means quit."""
    earlier = [name for name in ("off", "on") if split and (root / name).is_dir()]
    other = sorted(p for p in root.iterdir() if p.name not in OURS and p.name not in earlier)
    if not other and not earlier:
        print(f"Clean folder: {root}")
        return True
    if other:
        files = sum(p.is_file() for p in other)
        names = ", ".join(p.name + ("/" if p.is_dir() else "") for p in other[:6]) + (", ..." if len(other) > 6 else "")
        print(f"{root} is not empty: {files} files and {len(other) - files} folders ({names}).")
        print("In split mode the model writes only in off/ and on/; with --single it writes here, among them.")
    if earlier:
        print(f"{' and '.join(n + '/' for n in earlier)} from an earlier session are here.")
        choice = ask("[c]ontinue with them, start [f]resh (they move to .requisition/old-<time>/), or [q]uit? ")
        if choice.strip().lower().startswith("f"):
            old = root / ".requisition" / datetime.now().strftime("old-%Y%m%d-%H%M%S")
            old.mkdir(parents=True)
            for name in earlier:
                shutil.move(root / name, old / name)
            print(f"Moved to {old}")
            return True
    else:
        choice = ask("[c]ontinue or [q]uit? ")
    return choice.strip().lower().startswith(("c", "f"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="requisition-chat",
                                 description="A terminal chat kept as state, not history: by default merging off "
                                             "and on side by side.")
    ap.add_argument("--model", default="qwen4-gsq:q3_k")
    ap.add_argument("--url", help="the model server (default http://127.0.0.1:11434, or :8080/v1 with --openai)")
    ap.add_argument("--openai", action="store_true", help="the server speaks the OpenAI chat API (llama.cpp, vLLM)")
    ap.add_argument("--ctx", type=int, default=32768,
                    help="the context window in tokens, fixed for the whole chat (with Ollama a change reloads the "
                         "model); with --openai, give the server's own")
    ap.add_argument("--reserve", type=int, default=2048, help="tokens kept free for each answer")
    ap.add_argument("--dir", default=".", help="split: the sides write in <dir>/off and <dir>/on; single: in <dir>")
    ap.add_argument("--single", action="store_true", help="one chat instead of two side by side")
    ap.add_argument("--off", action="store_true", help="single: merging off at the start")
    ap.add_argument("--road", help="single: where the merged-away turns go (default <dir>/.requisition/road.db)")
    ap.add_argument("--think", choices=["on", "off"], default="on", help="the model's reasoning, shown dim (default on)")
    a = ap.parse_args(argv)

    root = Path(a.dir).expanduser().resolve()
    if not root.is_dir():
        ap.error(f"--dir {a.dir} is not a folder")
    if not check_folder(root, split=not a.single):
        return
    think = a.think == "on"
    if a.openai:            # llama.cpp and vLLM read enable_thinking from the chat template's arguments
        options = {} if think else {"chat_template_kwargs": {"enable_thinking": False}}
        backend = OpenAICompatBackend(a.model, a.url or "http://127.0.0.1:8080/v1", options=options)
    else:
        backend = OllamaBackend(a.model, a.url or "http://127.0.0.1:11434", options={"num_ctx": a.ctx}, think=think)
    if a.single:
        road = Path(a.road).expanduser() if a.road else None
        sides = [make_side("chat", backend, root, not a.off, a.ctx, a.reserve, road)]
    else:
        sides = [make_side(name, backend, root / name, name == "on", a.ctx, a.reserve) for name in ("off", "on")]
    summary = ChatApp(sides, a.model, root / "summary.json").run()
    if summary:
        print(f"{summary}\n\nSaved to {root / 'summary.json'}")


if __name__ == "__main__":
    main()
