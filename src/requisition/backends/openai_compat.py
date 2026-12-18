"""The common chat API format (/v1/chat/completions) that llama.cpp's server, vLLM, Ollama and others speak.

Nothing here talks to OpenAI unless you point `url` there. JSON is forced with `response_format` of type
"json_schema". A streamed reply comes as server-sent events ("data: {...}"); the reasoning is in
`reasoning_content` (llama.cpp) or `reasoning` (Ollama), and the token counts in a last chunk with `usage`."""
from __future__ import annotations

import json

import httpx

from .base import Reply, Stream, take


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

    def chat(self, messages: list[dict], json_schema: dict | None = None, options: dict | None = None,
             stream: Stream | None = None) -> Reply:
        body = {"model": self.model, "messages": messages, "stream": stream is not None, **self.options,
                **(options or {})}
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": json_schema}}
        if stream is None:
            response = self.client.post("chat/completions", json=body)
            response.raise_for_status()
            data = response.json()
            choice, usage = data["choices"][0], data.get("usage") or {}
            return Reply(text=choice["message"].get("content") or "", finish=choice.get("finish_reason") or "",
                         prompt_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                         thinking=_reasoning(choice["message"]))
        body["stream_options"] = {"include_usage": True}
        text, thinking, finish, usage = [], [], "", {}
        with self.client.stream("POST", "chat/completions", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                data = json.loads(line[5:])
                usage = data.get("usage") or usage
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    take(stream, "thinking", _reasoning(delta), thinking)
                    take(stream, "answer", delta.get("content"), text)
                    finish = choice.get("finish_reason") or finish
        return Reply(text="".join(text), finish=finish, prompt_tokens=usage.get("prompt_tokens"),
                     output_tokens=usage.get("completion_tokens"), thinking="".join(thinking))


def _reasoning(message: dict) -> str:
    return message.get("reasoning_content") or message.get("reasoning") or ""
