"""The common chat API format (/v1/chat/completions) that llama.cpp's server, vLLM, Ollama and others speak.

Nothing here talks to OpenAI unless you point `url` there. JSON is forced with `response_format` of type
"json_schema"."""
from __future__ import annotations

import httpx

from .base import Reply


class OpenAICompatBackend:
    def __init__(self, model: str, url: str = "http://127.0.0.1:8080/v1", api_key: str | None = None,
                 options: dict | None = None, timeout: float = 600.0, transport: httpx.BaseTransport | None = None):
        """`url` is the API root, ending in /v1. `options` are top-level request fields sent with every call.
        `transport` is for tests."""
        self.model = model
        self.options = dict(options or {})
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(base_url=url.rstrip("/") + "/", headers=headers, timeout=timeout,
                                   transport=transport)

    def chat(self, messages: list[dict], json_schema: dict | None = None, options: dict | None = None) -> Reply:
        body = {"model": self.model, "messages": messages, "stream": False, **self.options, **(options or {})}
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": json_schema}}
        response = self.client.post("chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        choice, usage = data["choices"][0], data.get("usage") or {}
        return Reply(text=choice["message"].get("content") or "", finish=choice.get("finish_reason") or "",
                     prompt_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"))
