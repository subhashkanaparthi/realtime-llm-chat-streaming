"""Realtime LLM chat streaming — portfolio demo with a mock LLM.

The core logic in this package (mock adapter, conversation memory, token
streaming, SSE formatting) uses only the Python standard library so it can
be tested without installing anything. ``app.main`` is the thin FastAPI
layer on top of it.
"""

from app.adapter import LLMAdapter, Message, MockLLMAdapter
from app.memory import ConversationStore
from app.streaming import format_sse_event, iter_sse_events, stream_reply_tokens

__all__ = [
    "ConversationStore",
    "LLMAdapter",
    "Message",
    "MockLLMAdapter",
    "format_sse_event",
    "iter_sse_events",
    "stream_reply_tokens",
]
