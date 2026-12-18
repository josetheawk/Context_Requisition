"""The backends against a fake HTTP transport: no server is called."""
import json

import httpx

from requisition import OllamaBackend, OpenAICompatBackend, Reply

SHAPE = {"type": "object"}


def recorder(answer: dict):
    seen = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.update(url=str(request.url), body=json.loads(request.content), auth=request.headers.get("authorization"))
        return httpx.Response(200, json=answer)
    return seen, httpx.MockTransport(handle)


def test_ollama_forces_json_with_format():
    seen, transport = recorder({"message": {"role": "assistant", "content": "{}"}, "done": True, "done_reason": "stop"})
    backend = OllamaBackend("m", url="http://test", options={"num_ctx": 8192}, transport=transport)
    reply = backend.chat([{"role": "user", "content": "hi"}], json_schema=SHAPE,
                         options={"temperature": 0, "max_tokens": 5})
    assert reply == Reply("{}", "stop")
    assert seen["url"] == "http://test/api/chat"
    assert seen["body"]["format"] == SHAPE and seen["body"]["stream"] is False
    assert seen["body"]["options"] == {"num_ctx": 8192, "temperature": 0, "num_predict": 5}


def test_openai_compat_forces_json_with_response_format():
    seen, transport = recorder({"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]})
    backend = OpenAICompatBackend("m", url="http://test/v1", api_key="k", transport=transport)
    reply = backend.chat([{"role": "user", "content": "hi"}], json_schema=SHAPE, options={"max_tokens": 5})
    assert reply == Reply("{}", "length") and not reply.finished
    assert seen["url"] == "http://test/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["body"]["response_format"] == {"type": "json_schema", "json_schema": {"name": "reply", "schema": SHAPE}}
    assert seen["body"]["max_tokens"] == 5


def test_ollama_reports_the_servers_token_counts():
    _, transport = recorder({"message": {"content": "hi"}, "done_reason": "stop",
                             "prompt_eval_count": 120, "prompt_eval_cached_count": 100, "eval_count": 7})
    reply = OllamaBackend("m", url="http://test", transport=transport).chat([{"role": "user", "content": "hi"}])
    assert (reply.prompt_tokens, reply.output_tokens) == (120, 7)


def test_openai_compat_reports_usage():
    _, transport = recorder({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 50, "completion_tokens": 3, "total_tokens": 53}})
    reply = OpenAICompatBackend("m", url="http://test/v1", transport=transport).chat([{"role": "user", "content": "x"}])
    assert (reply.prompt_tokens, reply.output_tokens) == (50, 3)


def test_counts_are_none_when_the_server_gives_none():
    _, transport = recorder({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]})
    reply = OpenAICompatBackend("m", url="http://test/v1", transport=transport).chat([{"role": "user", "content": "x"}])
    assert reply.prompt_tokens is None and reply.output_tokens is None
