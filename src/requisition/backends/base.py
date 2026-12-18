"""What the conversation needs from a model server: one chat call, nothing more.

Keeping the protocol this small means a backend is a few lines of HTTP, and the tests can play the model with a
scripted fake instead of a server."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

FINISHED = "stop"   # the finish reason both APIs give when the model ended its answer by itself


@dataclass(frozen=True)
class Reply:
    """A model's reply. `finish` is the server's own reason ("stop", "length", ...): only "stop" counts as a finished
    answer, because a merge must never replace a whole answer with a cut-off one. `prompt_tokens` and `output_tokens`
    are the server's own counts, when it reports them. `thinking` is the model's reasoning, kept apart: it never goes
    into the chat."""
    text: str
    finish: str = FINISHED
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    thinking: str = ""

    @property
    def finished(self) -> bool:
        return self.finish == FINISHED and bool(self.text.strip())


Stream = Callable[[str, str], None]   # called with ("thinking" or "answer", the next piece of text)


class Backend(Protocol):
    def chat(self, messages: list[dict], json_schema: dict | None = None, options: dict | None = None,
             stream: Stream | None = None) -> Reply:
        """Send `messages` ({"role", "content"} dicts) and return the reply.

        `json_schema` forces the reply into that JSON shape (used by the side calls). `options` takes "temperature"
        and "max_tokens"; each backend maps them to its own names. With `stream`, the reply is streamed and each
        piece is passed to it as it comes; the Reply returned is the same. Errors from the server are raised."""
        ...


def take(stream: Stream, kind: str, piece: str | None, into: list[str]) -> None:
    """Keep a streamed piece and pass it on."""
    if piece:
        into.append(piece)
        stream(kind, piece)
