"""What the conversation needs from a model server: one chat call, nothing more.

Keeping the protocol this small means a backend is a few lines of HTTP, and the tests can play the model with a
scripted fake instead of a server."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

FINISHED = "stop"   # the finish reason both APIs give when the model ended its answer by itself


@dataclass(frozen=True)
class Reply:
    """A model's reply. `finish` is the server's own reason ("stop", "length", ...): only "stop" counts as a finished
    answer, because a merge must never replace a whole answer with a cut-off one. `prompt_tokens` and `output_tokens`
    are the server's own counts, when it reports them."""
    text: str
    finish: str = FINISHED
    prompt_tokens: int | None = None
    output_tokens: int | None = None

    @property
    def finished(self) -> bool:
        return self.finish == FINISHED and bool(self.text.strip())


class Backend(Protocol):
    def chat(self, messages: list[dict], json_schema: dict | None = None, options: dict | None = None) -> Reply:
        """Send `messages` ({"role", "content"} dicts) and return the reply.

        `json_schema` forces the reply into that JSON shape (used by the side calls). `options` takes "temperature"
        and "max_tokens"; each backend maps them to its own names. Errors from the server are raised."""
        ...
