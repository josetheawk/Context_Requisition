"""Ollama's own API (/api/chat). JSON is forced with `format`, which takes a JSON schema."""
from __future__ import annotations

import httpx

from .base import Reply


class OllamaBackend:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", options: dict | None = None,
                 timeout: float = 600.0, transport: httpx.BaseTransport | None = None):
        """`options` go to every call (num_ctx, say). Keep num_ctx fixed for a chat: a change reloads the model and
        throws away the cached prefix this project is built to keep. `transport` is for tests."""
        self.model = model
        self.options = dict(options or {})
        self.client = httpx.Client(base_url=url, timeout=timeout, transport=transport)

    def chat(self, messages: list[dict], json_schema: dict | None = None, options: dict | None = None) -> Reply:
        opts = {**self.options, **(options or {})}
        if "max_tokens" in opts:
            opts["num_predict"] = opts.pop("max_tokens")
        body = {"model": self.model, "messages": messages, "stream": False, "options": opts}
        if json_schema is not None:
            body["format"] = json_schema
        response = self.client.post("/api/chat", json=body)
        response.raise_for_status()
        data = response.json()
        return Reply(text=data["message"]["content"], finish=data.get("done_reason") or "",
                     prompt_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count"))
