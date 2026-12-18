"""Count what a chat costs: every call to the model, the side calls included.

A merge costs extra calls (decide, list, cover). A fair comparison with a plain chat has to count them, so the meter
sits between the conversation and the backend and sees every call."""
from __future__ import annotations

import threading
import time
from typing import Callable

from .backends.base import Backend, Reply, Stream
from .decide import COVER_SHAPE, DECIDE_SHAPE, LIST_SHAPE

STEPS = [(DECIDE_SHAPE, "deciding keep or merge…"), (LIST_SHAPE, "listing what still stands…"),
         (COVER_SHAPE, "checking the merge…")]
PER_CHAR = 0.25     # tokens per character when the server gives no count (chars / 4), and the least ever assumed


def chars(messages: list[dict]) -> int:
    return sum(len(m["content"]) for m in messages)


class Stopped(Exception):
    """The person pressed stop: the call was not made, or was cut off. Nothing in the chat changes."""


class Meter:
    """A backend that passes each call on and counts it. Token counts are the server's own when it reports them;
    otherwise characters / 4, and `estimated` is set.

    It also reports what is going on: `on_step` gets the name of each step as it starts, and with `on_stream` the
    answer calls (not the side calls) are streamed to it. Setting `stop` cuts the current call off and refuses the
    next ones until it is cleared."""

    def __init__(self, backend: Backend):
        self.backend = backend
        self.on_step: Callable[[str], None] | None = None
        self.on_stream: Stream | None = None
        self.stop = threading.Event()
        self.calls = 0
        self.side_calls = 0               # calls that asked for JSON: the decide, list and cover calls
        self.tokens = 0                   # prompt + output, summed over every call
        self.seconds = 0.0
        self.context = 0                  # prompt + output of the last answer call: how full the window got
        self.peak = 0                     # the most `context` has been
        self.per_char = PER_CHAR          # tokens per character in the last answer call, by the server's count
        self.estimated = False

    def chat(self, messages: list[dict], json_schema: dict | None = None, options: dict | None = None,
             stream: Stream | None = None) -> Reply:
        if self.stop.is_set():
            raise Stopped()
        if self.on_step:
            self.on_step(next((name for shape, name in STEPS if json_schema is shape), "answering…"))
        if json_schema is None and self.on_stream:
            stream = self._forward
        start = time.monotonic()
        try:
            reply = self.backend.chat(messages, json_schema, options, **({"stream": stream} if stream else {}))
        finally:
            self.seconds += time.monotonic() - start
        counted = reply.prompt_tokens is not None and reply.output_tokens is not None
        prompt = reply.prompt_tokens if counted else int(chars(messages) * PER_CHAR)
        output = reply.output_tokens if counted else int(len(reply.text) * PER_CHAR)
        self.estimated = self.estimated or not counted
        self.calls += 1
        self.tokens += prompt + output
        if json_schema is not None:
            self.side_calls += 1
            return reply
        self.context = prompt + output
        self.peak = max(self.peak, self.context)
        if counted:
            self.per_char = max(PER_CHAR, self.context / max(1, chars(messages) + len(reply.text)))
        return reply

    def _forward(self, kind: str, piece: str) -> None:
        if self.stop.is_set():
            raise Stopped()               # ends the stream: the server stops when the connection closes
        self.on_stream(kind, piece)
