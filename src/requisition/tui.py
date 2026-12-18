"""A full-screen terminal chat with a local model, kept as state, not history.

By default the screen is split in panes, to compare the same chat in up to four arms (--arms):

    off    a plain chat: every message is a new turn
    on     merging: a follow-up is merged with the last request into one request and one answer
    art    artifacts: past answers show a stub for each file, the newest message carries the current files
    both   merging and artifacts

Each message goes to every arm, one after the other, never at once: one graphics card serves one request at a time.
`--single` gives one chat instead.

    requisition-chat                                  # off, on and art; the files go in ./off/, ./on/ and ./art/
    requisition-chat --arms off,on,art,both           # four panes
    requisition-chat --single --dir ~/scratch         # one chat; the files go in ~/scratch

Across the top, for each arm: the context used now, the messages, the tokens processed (side calls included) and
the seconds. An arm whose next prompt would not fit in --ctx stops there ("out of context"); the others carry on.
Quitting (or Ctrl+S) prints a summary and saves it as <dir>/summary.json.

The model writes a file by answering with a ```file:path block (see sandbox.py). Code writes it only inside that
arm's folder. Commands in ```run blocks run in a jail (jail.py), and with --eyes a vision model describes the
pictures they make (eyes.py)."""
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
    from textual.widgets import Collapsible, Footer, Header, Input, Markdown, OptionList, Static, TextArea
    from textual.widgets.option_list import Option
except ImportError:
    raise SystemExit("The terminal chat needs Textual: pip install 'context-requisition[tui]'")

from . import MERGE, Decision, OllamaBackend, OpenAICompatBackend, Turn
from .eyes import Eyes
from .jail import available, run
from .meter import Stopped, chars
from .sandbox import runs
from .session import ARMS, Side, computer_message, make_arm, make_side, minutes_since, summary_text, system_prompt

ROAD_LABELS = ("the request", "its answer", "your message, merged in")   # a merge's road, in this order
CACHE_NOTE = ("The arms take turns on one model, so each pushes the others' cached prefix out and all pay full "
              "prompt processing: compare tokens, not seconds.")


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

    def __init__(self, turn: Turn | None, text: str = "", who: str = "you"):
        mine = turn is None or turn.role == "user"
        super().__init__(turn.content if turn else text, classes="you" if mine else "model")
        self.turn = turn
        if turn is None:
            self.border_title = f"{who} · sending"
        elif mine:
            self.border_title = f"{who} · merged request" if turn.merged else who
        else:
            self.border_title = "model" if turn.finished else "model · did not finish"
        self.set_class(who == "the computer", "computer")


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


class GoalModal(ModalScreen):
    """Asks for the goal of auto mode. Enter starts, Escape cancels."""

    BINDINGS = [Binding("escape", "dismiss", "Cancel")]

    def __init__(self, goal: str = ""):
        super().__init__()
        self.goal = goal

    def compose(self) -> ComposeResult:
        field = Input(self.goal, placeholder="The goal, as you would tell a person (Enter starts, Esc cancels)")
        field.border_title = "Auto mode: each side gets a simulated user working toward this goal"
        yield field

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip())


class LiveView(Vertical):
    """An answer as it streams in: the model's thinking in dim text, folded once the answer starts, then the
    answer."""

    def compose(self) -> ComposeResult:
        with Collapsible(title="thinking", collapsed=False):
            yield Static(classes="thinking", markup=False)
        yield Markdown(classes="answer")

    def show(self, thinking: str, answer: str) -> None:
        if not self.query(".thinking"):       # not composed yet: the next tick shows it
            return
        self.query_one(".thinking", Static).update(thinking[-4000:])
        if answer and answer != getattr(self, "shown", ""):
            self.query_one(Collapsible).collapsed = True
            self.query_one(".answer", Markdown).update(answer)
            self.shown = answer


class Pane(Vertical):
    """One side on screen: its status line, its chat, and a panel with the last decision, the road and the files."""

    def __init__(self, side: Side, road: bool, notes: list[str] = (), classes: str = ""):
        super().__init__(id=f"pane-{side.name}", classes=classes)
        self.side = side
        self.has_road = road
        self.notes = list(notes)

    def compose(self) -> ComposeResult:
        yield Static(classes="status", markup=False)
        with Horizontal():
            yield VerticalScroll(classes="chat")
            with VerticalScroll(classes="panel"):
                if self.notes:
                    yield Static("\n".join(self.notes), classes="notes", markup=False)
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

    def add_pending(self, text: str, who: str = "you") -> None:
        self.query_one(".chat").mount(TurnView(None, text, who))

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
        chat.mount_all([TurnView(turn, who=self.side.labels.get(turn.id, "you")) for turn in turns[same:]])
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
            line = "waiting for the other arms"
        else:
            line = ("merging on: the model decides whether each message is new or refines the last" if s.conv.merging
                    else "merging off: every message is a new turn")
            if s.conv.files:
                line += "; artifacts: old answers show file stubs, the newest message the current files"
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
    Pane.divided { border-right: solid $primary; }
    Pane .status { height: auto; padding: 0 1; color: $text-muted; }
    Pane .status.out { color: $error; text-style: bold; }
    Pane .chat { width: 1fr; padding: 0 1; }
    Pane .panel { width: 34%; max-width: 44; }
    Pane .panel > * { height: auto; border: round $primary; padding: 0 1; }
    Pane .road { max-height: 10; }
    TurnView { border: round $secondary; padding: 0 1; margin: 0 0 1 0; }
    TurnView.you { border: round $accent; }
    TurnView.computer { border: round $warning; }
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
                Binding("ctrl+g", "goal", "Auto mode"),
                Binding("ctrl+q", "quit", "Quit", priority=True)]

    def __init__(self, sides: list[Side], model: str = "", summary_path: Path | None = None, max_steps: int = 8,
                 goal: str = "", minutes: float = 60, notes: list[str] = ()):
        super().__init__()
        self.sides = sides
        self.max_steps = max_steps        # command runs per message, at most
        self.goal = goal                  # auto mode starts with it when given
        self.minutes = minutes            # auto mode stops after this
        self.notes = list(notes)          # shown in each pane's panel ("CR.md loaded (12 lines)")
        self.started_at = time.monotonic()   # the start of the session, or of auto mode
        # the merging arm the keys act on (undo, merging on/off): the last one with merging on
        self.main = next((s for s in reversed(sides) if s.conv.merging), sides[-1])
        self.summary_path = summary_path
        self.model = model
        self.busy = False                 # a message is on its way to the sides
        self.only_main = False            # after an undo, the next send goes to the main arm alone
        folders = " and ".join(str(side.sandbox.root) for side in sides)
        self.sub_title = f"{model} · files go in {folders}"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="tracker", markup=False)
        with Horizontal(id="panes"):
            for n, side in enumerate(self.sides, 1):
                yield Pane(side, road=side.conv.merging, notes=self.notes,
                           classes="divided" if n < len(self.sides) else "")
        yield Composer(id="input")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#tracker").border_title = "Context used, messages, tokens processed, seconds"
        self.query_one(Composer).focus()
        self.set_interval(0.25, self.tick)
        self.show_tracker()
        if self.goal:
            self.call_after_refresh(self.start_auto, self.goal)

    def pane(self, side: Side) -> Pane:
        return self.query_one(f"#pane-{side.name}", Pane)

    def tick(self) -> None:
        for side in self.sides:
            if side.started is not None:
                self.pane(side).show_status()
                self.pane(side).show_live()

    def show_tracker(self) -> None:
        lines = [side.tracker() for side in self.sides]
        if any(side.auto_meter.calls for side in self.sides):
            lines.append("auto  simulated user, counted apart: " + " · ".join(
                f"{s.name} {s.auto_meter.calls} calls, {s.auto_meter.tokens:,} tokens" for s in self.sides))
        if any(side.eyes_calls for side in self.sides):
            lines.append("eyes  pictures described, counted apart: " + " · ".join(
                f"{s.name} {s.eyes_calls} calls, {s.eyes_seconds:.0f} s" for s in self.sides))
        if len(self.sides) > 1:
            lines.append(CACHE_NOTE)
        self.query_one("#tracker", Static).update("\n".join(lines))

    # ---- sending ----------------------------------------------------------------------------------------------------
    def action_send(self, send_as: str | None = None) -> None:
        """Send the input to every arm that still has room. `send_as` ("keep" or "merge") counts on the merging arms
        only; the others always keep."""
        composer = self.query_one(Composer)
        text = composer.text.strip()
        if not text:
            return
        if self.busy:
            self.notify("Still working: wait, or Ctrl+X to stop.")
            return
        sides = [s for s in ([self.main] if self.only_main else self.sides) if s.out_at is None]
        if not sides:
            self.notify("Out of context: no side takes more messages. Ctrl+S shows the summary.")
            return
        composer.clear()
        self.only_main = False
        self.start_work(self.ask, sides, text, send_as)

    def start_work(self, work, *args) -> None:
        """Run `work` in the worker thread: a daemon, so quitting never waits for a slow model or command. The screen
        is only touched through call_from_thread."""
        self.busy = True
        for side in self.sides:
            side.meter.stop.clear()
            side.auto_meter.stop.clear()
            side.waiting = side.out_at is None
            self.pane(side).show_status()
        threading.Thread(target=work, args=args, daemon=True).start()

    def ask(self, sides: list[Side], text: str, send_as: str | None) -> None:
        """Runs in the worker thread: one side after the other, never two calls at once."""
        answered = 0
        for side in sides:
            answered += self.exchange(side, text, send_as, "you")
        self.call_from_thread(self.done, text, answered)

    def exchange(self, side: Side, message: str, send_as: str | None, who: str) -> bool:
        """Runs in the worker thread. Send one message to one side; then, while its answers ask for commands, run
        them in the jail and send the results back as a message from the computer, at most `max_steps` times. On the
        merging side those results go through the keep-or-merge decision like any message. True when the first
        message was answered."""
        for step in range(self.max_steps + 1):
            if side.meter.stop.is_set():
                return step > 0
            if not side.fits(message):
                self.call_from_thread(self.ran_out, side)
                return step > 0
            self.call_from_thread(self.begin, side, message, who)
            try:
                answer, decision = side.conv.send(message, send_as=send_as)
            except Exception as e:        # the server is down, or stopped: nothing changed
                self.call_from_thread(self.failed, side, e)
                return step > 0
            self.call_from_thread(self.answered, side, answer, decision, who)
            commands = runs(answer) if side.runner else []
            if not commands or side.out_at or side.meter.stop.is_set():
                return True
            if step == self.max_steps:
                self.call_from_thread(self.notify, f"{side.name}: {self.max_steps} runs for this message; "
                                                   "the last commands were not run.")
                return True
            self.call_from_thread(self.running, side)
            side.last_runs = [side.run(command) for command in commands]
            side.steps += 1
            side.last_seen = side.look()
            seen = f"\n{side.last_seen}\n" if side.last_seen else ""
            room = side.conv.long_chars - 100 - len(seen)    # under the merge's size limit, the picture included
            message, send_as, who = computer_message(side.last_runs, room) + seen, None, "the computer"
        return True

    def begin(self, side: Side, message: str, who: str) -> None:
        side.waiting, side.started = False, time.monotonic()
        side.step, side.thinking, side.answer = "thinking…", "", ""
        self.pane(side).add_pending(message, who)
        self.pane(side).show_status()

    def answered(self, side: Side, answer: str, decision: Decision, who: str) -> None:
        side.started = None
        side.thinking = side.answer = ""
        if who != "the computer":
            side.typed += 1
        request_id = side.conv.turns[-2].id
        if decision.action == MERGE:
            side.merges.append((request_id, side.conv.road(request_id)))
        if who != "you":
            side.labels[request_id] = who if decision.action != MERGE else f"you, with {who}"
        side.writes += side.sandbox.write_all(answer)
        if side.meter.context >= side.ctx:      # the server's own counts say the window is full
            side.out_at, side.out_minute = side.typed, minutes_since(self.started_at)
        self.pane(side).show_decision(decision)
        self.pane(side).show()
        self.show_tracker()

    def running(self, side: Side) -> None:
        side.started, side.step = time.monotonic(), "running the commands…"
        self.pane(side).show_status()

    def ran_out(self, side: Side) -> None:
        side.waiting, side.out_at, side.out_minute = False, side.typed + 1, minutes_since(self.started_at)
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
        for side in self.sides:
            side.waiting, side.started = False, None
            self.pane(side).show_status()
        if not answered:
            self.give_back(text)          # no side took it
        self.show_tracker()

    def give_back(self, text: str) -> None:
        """Put a message back in the input, unless something new is being typed there."""
        composer = self.query_one(Composer)
        if text and not composer.text.strip():
            composer.text = text
            composer.move_cursor(composer.document.end)

    # ---- auto mode --------------------------------------------------------------------------------------------------
    def action_goal(self) -> None:
        if self.busy:
            self.notify("Still working: wait, or Ctrl+X to stop.")
            return
        self.push_screen(GoalModal(self.goal), self.start_auto)

    def start_auto(self, goal: str | None) -> None:
        if not goal:
            return
        self.goal, self.started_at = goal, time.monotonic()
        self.notify(f"Auto mode for up to {self.minutes:g} minutes. Ctrl+X stops it.")
        self.start_work(self.auto, goal)

    def auto(self, goal: str) -> None:
        """Runs in the worker thread. Each side's simulated user writes the next message and the side works on it,
        the sides taking turns, until every side is done or out of context, the time is up, or stop."""
        end = time.monotonic() + self.minutes * 60
        while time.monotonic() < end and not any(s.meter.stop.is_set() for s in self.sides):
            active = [s for s in self.sides if s.out_at is None and s.done_minute is None]
            if not active:
                break
            for side in active:
                if side.meter.stop.is_set() or time.monotonic() >= end:
                    break
                try:
                    reply = side.next_auto(goal)
                except Exception as e:
                    self.call_from_thread(self.failed, side, e)
                    self.call_from_thread(self.done, "", 1)
                    return
                if reply["done"]:
                    self.call_from_thread(self.auto_done, side, reply)
                elif reply["message"]:
                    self.exchange(side, reply["message"], None, "you (auto)")
        self.call_from_thread(self.done, "", 1)

    def auto_done(self, side: Side, reply: dict) -> None:
        side.done_minute, side.goal_done = minutes_since(self.started_at), not reply.get("unreadable")
        note = ("GOAL DONE, says the simulated user." if side.goal_done
                else "The simulated user's reply could not be read; this side stops here.")
        self.pane(side).query_one(".decision", Static).update(note)
        self.show_tracker()

    # ---- the other keys ---------------------------------------------------------------------------------------------
    def action_stop(self) -> None:
        """Cut the model or the command off. The answer being written is dropped and nothing in the chat changes."""
        if self.busy:
            for side in self.sides:
                side.meter.stop.set()
                side.auto_meter.stop.set()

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
        if "the computer" in side.labels.pop(merged_id, ""):
            note = "The computer's results that were merged in are dropped."
        else:
            side.typed -= 1
            self.give_back(typed)
            note = "Your message is in the input again."
        if len(self.sides) > 1:
            self.only_main = True
            note += f" The next send goes to {side.name.upper()} alone (the other arms already have it)."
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
        summary = {"model": self.model, "ctx": self.main.ctx, "reserve": self.main.reserve, "goal": self.goal,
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


def check_folder(root: Path, arms: list[str], ask=input) -> bool:
    """Say what is in the start folder before starting, and let the person choose. `arms` are the arms' folder
    names ([] for one chat in the folder itself). False means quit."""
    earlier = [name for name in ARMS if (root / name).is_dir()] if arms else []
    other = sorted(p for p in root.iterdir() if p.name not in OURS and p.name not in earlier)
    if not other and not earlier:
        print(f"Clean folder: {root}")
        return True
    if other:
        files = sum(p.is_file() for p in other)
        names = ", ".join(p.name + ("/" if p.is_dir() else "") for p in other[:6]) + (", ..." if len(other) > 6 else "")
        print(f"{root} is not empty: {files} files and {len(other) - files} folders ({names}).")
        print(f"Split, the model writes only in {', '.join(n + '/' for n in arms or ARMS)}; with --single it "
              "writes here, among them.")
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
                                 description="A terminal chat kept as state, not history: by default the arms off, on "
                                             "and art side by side.")
    ap.add_argument("--model", default="qwen4-gsq:q3_k")
    ap.add_argument("--url", help="the model server (default http://127.0.0.1:11434, or :8080/v1 with --openai)")
    ap.add_argument("--openai", action="store_true", help="the server speaks the OpenAI chat API (llama.cpp, vLLM)")
    ap.add_argument("--ctx", type=int, default=32768,
                    help="the context window in tokens, fixed for the whole chat (with Ollama a change reloads the "
                         "model); with --openai, give the server's own")
    ap.add_argument("--reserve", type=int, default=2048, help="tokens kept free for each answer")
    ap.add_argument("--dir", default=".", help="split: each arm writes in <dir>/<arm>; single: in <dir>")
    ap.add_argument("--arms", default="off,on,art",
                    help="the arms side by side, 1 to 4 of off, on, art, both (default off,on,art)")
    ap.add_argument("--single", action="store_true", help="one chat instead of arms side by side")
    ap.add_argument("--off", action="store_true", help="single: merging off at the start")
    ap.add_argument("--road", help="single: where the merged-away turns go (default <dir>/.requisition/road.db)")
    ap.add_argument("--think", choices=["on", "off"], default="on", help="the model's reasoning, shown dim (default on)")
    ap.add_argument("--no-run", action="store_true", help="the model may not run commands")
    ap.add_argument("--run-timeout", type=float, default=30, help="seconds a command may run (default 30)")
    ap.add_argument("--max-steps", type=int, default=8, help="command runs per message, at most (default 8)")
    ap.add_argument("--auto", metavar="GOAL", help="auto mode: a simulated user per side works toward GOAL "
                                                   "(or put the goal in GOAL.md; Ctrl+G asks for one)")
    ap.add_argument("--minutes", type=float, default=60, help="auto mode stops after this (default 60)")
    ap.add_argument("--eyes", metavar="MODEL", help="a vision model in Ollama that describes the pictures the "
                                                    "commands make (default: none, and the model cannot see them)")
    a = ap.parse_args(argv)

    arms = [] if a.single else [name.strip() for name in a.arms.split(",") if name.strip()]
    if not a.single and (not 1 <= len(arms) <= 4 or len(set(arms)) < len(arms) or not set(arms) <= set(ARMS)):
        ap.error(f"--arms {a.arms}: 1 to 4 different names out of {', '.join(ARMS)}")
    root = Path(a.dir).expanduser().resolve()
    if not root.is_dir():
        ap.error(f"--dir {a.dir} is not a folder")
    if not check_folder(root, arms):
        return
    think = a.think == "on"
    if a.openai:            # llama.cpp and vLLM read enable_thinking from the chat template's arguments
        options = {} if think else {"chat_template_kwargs": {"enable_thinking": False}}
        backend = OpenAICompatBackend(a.model, a.url or "http://127.0.0.1:8080/v1", options=options)
    else:
        backend = OllamaBackend(a.model, a.url or "http://127.0.0.1:11434", options={"num_ctx": a.ctx}, think=think)
    runner = None
    if not a.no_run:
        if available():
            runner = run
        else:
            print("Commands are off: they need bwrap, prlimit and a systemd user session (systemd-run --user).")
    eyes = None
    if a.eyes:
        try:
            import PIL  # noqa: F401
        except ImportError:
            ap.error("--eyes needs Pillow: pip install 'context-requisition[tui]'")
        eyes = Eyes(a.eyes, a.url if a.url and not a.openai else "http://127.0.0.1:11434")
    rules = (root / "CR.md").read_text() if (root / "CR.md").is_file() else ""
    notes = [f"CR.md loaded ({len(rules.splitlines())} lines)"] if rules.strip() else []
    goal = a.auto or ((root / "GOAL.md").read_text().strip() if (root / "GOAL.md").is_file() else "")
    side = dict(ctx=a.ctx, reserve=a.reserve, system=system_prompt(runner is not None, a.run_timeout, rules),
                runner=runner, run_timeout=a.run_timeout, eyes=eyes)
    if a.single:
        road = Path(a.road).expanduser() if a.road else None
        sides = [make_side("chat", backend, root, not a.off, road=road, **side)]
    else:
        sides = [make_arm(name, backend, root, **side) for name in arms]
    summary = ChatApp(sides, a.model, root / "summary.json", a.max_steps, goal, a.minutes, notes).run()
    if summary:
        print(f"{summary}\n\nSaved to {root / 'summary.json'}")


if __name__ == "__main__":
    main()
