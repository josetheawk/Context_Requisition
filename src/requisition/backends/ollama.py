"""Ollama's own API (/api/chat). JSON is forced with `format`, which takes a JSON schema. A streamed reply comes as
one JSON object per line; the last one (`done`) carries the finish reason and the token counts."""
from __future__ import annotations

import json

import httpx

from .base import Reply, Stream, take


class OllamaBackend:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", options: dict | None = None,
                 timeout: float = 600.0, transport: httpx.BaseTransport | None = None, think: bool | None = None):
        """`options` go to every call (num_ctx, say). Keep num_ctx fixed for a chat: a change reloads the model and
        throws away the cached prefix this project is built to keep. `think` turns the model's reasoning on or off
        (None: the model's default). `transport` is for tests."""
        self.model = model
        self.options = dict(options or {})
        self.think = think
        self.client = httpx.Client(base_url=url, timeout=timeout, transport=transport)

    def chat(self, messages: list[dict], json_schema: dict | None = None, options: dict | None = None,
             stream: Stream | None = None) -> Reply:
        opts = {**self.options, **(options or {})}
        if "max_tokens" in opts:
            opts["num_predict"] = opts.pop("max_tokens")
        body = {"model": self.model, "messages": messages, "stream": stream is not None, "options": opts}
        if self.think is not None:
            body["think"] = self.think
        if json_schema is not None:
            body["format"] = json_schema
        if stream is None:
            response = self.client.post("/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
            return _reply(data, data["message"].get("content") or "", data["message"].get("thinking") or "")
        text, thinking, data = [], [], {}
        with self.client.stream("POST", "/api/chat", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(data["error"])
                message = data.get("message") or {}
                take(stream, "thinking", message.get("thinking"), thinking)
                take(stream, "answer", message.get("content"), text)
                if data.get("done"):
                    break
        return _reply(data, "".join(text), "".join(thinking))


def _reply(data: dict, text: str, thinking: str) -> Reply:
    """A stream that ends without its `done` line has no finish reason, so it does not count as finished."""
    return Reply(text=text, finish=data.get("done_reason") or "", prompt_tokens=data.get("prompt_eval_count"),
                 output_tokens=data.get("eval_count"), thinking=thinking)
