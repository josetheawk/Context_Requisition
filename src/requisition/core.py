"""A conversation kept as state, not history.

Only the tail ever changes. Each new message either KEEPs the last pair (the pair is frozen and the message starts a
new one) or MERGEs with it (the last request and the new message are rewritten as one request, and one new answer
takes the place of the old one). The merge is decided before the answer is written, so the answer call reuses the
model's cached reading of the whole chat and is written once, with no rewrite pass afterwards."""
from __future__ import annotations

import uuid
from dataclasses import asdict
from typing import TYPE_CHECKING

from .backends.base import Backend, Reply
from .checks import lost
from .decide import KEEP, MERGE, Decision, decide
from .road import Road, Turn

if TYPE_CHECKING:
    from .artifacts import Artifacts

LONG = 1500     # characters: longer text is not retyped into a merged request (slow, and it corrupts silently)
FENCE = "```"   # text holding code is not retyped either

ANSWER = ("My request as it now stands:\n\n{request}\n\n"
          "Write the complete answer; it replaces your previous one. Keep unchanged everything in it the request still "
          "wants.")


class Conversation:
    def __init__(self, backend: Backend, system: str = "", road: Road | None = None, conv_id: str = "chat",
                 merging: bool = True, long_chars: int = LONG, files: Artifacts | None = None):
        """`road` stores what merges take out (in memory when not given). `merging=False` makes every send a KEEP,
        which sends the model exactly what a plain chat would. With `files`, file blocks in past answers are sent as
        stubs and the newest message carries the current files (artifacts.py); the stored turns stay whole."""
        self.backend = backend
        self.system = system
        self.store = road or Road()
        self.conv_id = conv_id
        self.merging = merging
        self.long_chars = long_chars
        self.files = files
        self.unsent = 0                   # characters the file stubs kept out of the answer calls, summed
        self.turns: list[Turn] = []

    def messages(self) -> list[dict]:
        """The condensed state the model gets: the system prompt, then each turn as it now stands (with file stubs,
        when `files` is set)."""
        head = [{"role": "system", "content": self.system}] if self.system else []
        turns = [t.message() for t in self.turns]
        return head + ([self.files.stubbed(m) for m in turns] if self.files else turns)

    def new_message(self, text: str) -> dict:
        """A new message as it is sent: with `files`, the current files go with it."""
        current = self.files.current(self.turns) if self.files else ""
        return {"role": "user", "content": f"{text}\n\n{current}" if current else text}

    def send(self, text: str, send_as: str | None = None) -> tuple[str, Decision]:
        """Send a message and return the answer and the decision. `send_as` is KEEP or MERGE to override the model's
        verdict (a forced merge is still written and checked). If the answer call raises, nothing changes."""
        if send_as not in (None, KEEP, MERGE):
            raise ValueError(f"send_as must be None, {KEEP!r} or {MERGE!r}")
        why = self._structure(text, send_as)
        if why:
            decision = Decision(KEEP, why)
        else:
            decision = decide(self.backend, self.messages(), text, self._originals(self.turns[-2]), send_as)
        if decision.action == MERGE:
            return self._merge(text, decision)
        return self._keep(text, decision)

    def road(self, msg_id: str) -> list[Turn]:
        """The turns a merged request replaced (old request, old answer, new message), or [] for any other id."""
        return self.store.turns(self.conv_id, msg_id)

    def undo(self) -> str:
        """Undo the last merge, tail only: the old pair comes back exactly, with its own ids, and the typed message
        is returned (to go back into the composer). Older merges stay; their road can still be read."""
        if len(self.turns) < 2 or not self.turns[-2].merged:
            raise ValueError("nothing to undo: the last pair is not a merge")
        merged, answer = self.turns[-2:]
        old_request, old_answer, typed = self.store.take_back(
            self.conv_id, merged.id, {"request": merged.content, "answer": answer.content})
        self.turns[-2:] = [old_request, old_answer]
        return typed.content

    def _structure(self, text: str, send_as: str | None) -> str:
        """Why this send KEEPs without asking the model, or "" when the model decides. Code checks only shape and
        size here, never meaning."""
        if not self.merging:
            return "merging is off"
        if send_as == KEEP:
            return "sent as new"
        if len(self.turns) < 2:
            return "the first message"
        old_request, old_answer = self.turns[-2:]
        if not old_answer.finished:
            return "the last answer did not finish"
        if len(old_request.content) > self.long_chars or len(text) > self.long_chars:
            return f"over {self.long_chars} characters"
        if FENCE in old_request.content or FENCE in text:
            return "it holds code"
        return ""

    def _originals(self, request: Turn) -> list[str]:
        """The user's own words behind a request: a merged request is opened through its road, all the way down."""
        if not request.merged:
            return [request.content]
        words: list[str] = []
        for turn in self.road(request.id):
            if turn.role == "user":
                words += self._originals(turn)
        return words

    def _keep(self, text: str, decision: Decision) -> tuple[str, Decision]:
        """A plain chat turn: the messages so far plus the new one, byte for byte what a chat without merging sends."""
        reply = self._answer(text)
        self._append(text, reply)
        self.store.log(self.conv_id, KEEP, asdict(decision))
        return reply.text, decision

    def _merge(self, text: str, decision: Decision) -> tuple[str, Decision]:
        """Answer the merged request after the chat through the old pair (so the old answer can be edited, not
        rewritten from nothing), then commit. Until the answer has finished, the old pair stays: a stopped or cut-off
        answer is kept as a plain answer to the typed message, and nothing is merged."""
        reply = self._answer(ANSWER.format(request=decision.request))
        if not reply.finished:
            decision.action = KEEP
            decision.why = f"no merge: the answer did not finish ({reply.finish or 'no reason given'})"
            self._append(text, reply)
            self.store.log(self.conv_id, "abandoned", asdict(decision))
            return reply.text, decision

        old_request, old_answer = self.turns[-2:]
        typed = Turn(_new_id(), "user", text)
        decision.lost = lost(old_answer.content, reply.text)
        self.store.commit(self.conv_id, typed.id, [old_request, old_answer, typed], asdict(decision))
        # the merged request takes the typed message's id, so its road is found under the id the user sent
        self.turns[-2:] = [Turn(typed.id, "user", decision.request, merged=True),
                           Turn(_new_id(), "assistant", reply.text)]
        return reply.text, decision

    def _answer(self, text: str) -> Reply:
        """The answer call: the chat as it now stands, then the new message."""
        if self.files:
            self.unsent += self.files.unsent(self.turns)
        return self.backend.chat(self.messages() + [self.new_message(text)])

    def _append(self, text: str, reply: Reply) -> None:
        self.turns += [Turn(_new_id(), "user", text), Turn(_new_id(), "assistant", reply.text, finished=reply.finished)]


def _new_id() -> str:
    return uuid.uuid4().hex[:12]
