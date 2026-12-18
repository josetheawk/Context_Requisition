"""Context Requisition: keep a chat as state, not history."""
from .backends import Backend, OllamaBackend, OpenAICompatBackend, Reply
from .core import Conversation
from .decide import KEEP, MERGE, Decision
from .road import Road, Turn

__version__ = "0.1.0"
__all__ = ["Backend", "Conversation", "Decision", "KEEP", "MERGE", "OllamaBackend", "OpenAICompatBackend", "Reply",
           "Road", "Turn"]
