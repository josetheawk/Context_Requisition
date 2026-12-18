"""A scripted fake model, so the tests need no network and no GPU, plus small builders for side-call replies."""
from __future__ import annotations

import copy
import json

import pytest

from requisition import Conversation, Reply


class FakeBackend:
    """Plays the model from a script: each call takes the next reply in order. A str is a finished answer, a dict
    is sent as JSON, a Reply is sent as is, an exception is raised. Every call is recorded."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, messages, json_schema=None, options=None, stream=None):
        self.calls.append({"messages": copy.deepcopy(messages), "json_schema": json_schema, "options": options,
                           "streamed": stream is not None})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            reply = Reply(json.dumps(reply))
        reply = reply if isinstance(reply, Reply) else Reply(reply)
        if stream:                                    # streamed in two pieces each, thinking first
            for kind, text in (("thinking", reply.thinking), ("answer", reply.text)):
                for piece in (text[:len(text) // 2], text[len(text) // 2:]):
                    if piece:
                        stream(kind, piece)
        return reply


def verdict(request: str, said: str = "refine") -> dict:
    return {"last_asked_for": "", "new_message_asks": "", "verdict": said, "request": request}


def listed(*items: tuple[str, int, str]) -> dict:
    return {"items": [{"need": need, "from": n, "quote": quote} for need, n, quote in items]}


def covered(*wheres: str) -> dict:
    """A cover reply: requirement i is claimed covered at `wheres[i]`, or not covered when that is ""."""
    return {"checks": [{"n": i, "covered": bool(w), "where": w} for i, w in enumerate(wheres, 1)], "extra": []}


FIRST = "Explain DNS"
FIRST_ANSWER = "DNS turns names into addresses."
REFINE = "Make it simpler, for a child"
MERGED = "Explain DNS simply, for a child"

# the three side calls of a clean merge of REFINE into FIRST
MERGE_SCRIPT = (verdict(MERGED),
                listed(("explain DNS", 1, "Explain DNS"), ("simple, for a child", 2, "for a child")),
                covered("Explain DNS", "for a child"))


@pytest.fixture
def started():
    """Build a conversation that has one finished pair (FIRST and its answer), with `replies` scripted after it."""
    def build(*replies, **kwargs):
        fake = FakeBackend(FIRST_ANSWER, *replies)
        conv = Conversation(fake, system="Be brief.", **kwargs)
        conv.send(FIRST)
        return conv, fake
    return build
