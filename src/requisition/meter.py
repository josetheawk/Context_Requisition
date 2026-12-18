"""Count what a chat costs: every call to the model, the side calls included.

A merge costs extra calls (decide, list, cover). A fair comparison with a plain chat has to count them, so the meter
sits between the conversation and the backend and sees every call."""
from __future__ import annotations

import time

from .backends.base import Backend, Reply

PER_CHAR = 0.25     # tokens per character when the server gives no count (chars / 4), and the least ever assumed


def chars(messages: list[dict]) -> int:
    return sum(len(m["content"]) for m in messages)


class Meter:
    """A backend that passes each call on and counts it. Token counts are the server's own when it reports them;
    otherwise characters / 4, and `estimated` is set."""

    def __init__(self, backend: Backend):
        self.backend = backend
        self.calls = 0
        self.side_calls = 0               # calls that asked for JSON: the decide, list and cover calls
        self.tokens = 0                   # prompt + output, summed over every call
        self.seconds = 0.0
        self.context = 0                  # prompt + output of the last answer call: how full the window got
        self.peak = 0                     # the most `context` has been
        self.per_char = PER_CHAR          # tokens per character in the last answer call, by the server's count
        self.estimated = False

    def chat(self, messages: list[dict], json_schema: dict | None = None, options: dict | None = None) -> Reply:
        start = time.monotonic()
        try:
            reply = self.backend.chat(messages, json_schema, options)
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
