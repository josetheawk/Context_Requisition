"""Model servers the conversation can talk to. Each one is plain httpx, non-streaming."""
from .base import Backend, Reply
from .ollama import OllamaBackend
from .openai_compat import OpenAICompatBackend

__all__ = ["Backend", "Reply", "OllamaBackend", "OpenAICompatBackend"]
