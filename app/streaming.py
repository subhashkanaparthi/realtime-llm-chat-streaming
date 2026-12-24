"""Token streaming and Server-Sent Events (SSE) formatting.

This is the transport-agnostic core behind ``POST /chat/stream``: it
records the user message, asks the adapter for tokens one at a time,
formats each token as an SSE event, and — once the stream is exhausted —
records the assembled assistant reply in the conversation memory and
emits a final ``done`` event.

SSE wire format per event (https://html.spec.whatwg.org/#server-sent-events)::

    event: token
    data: {"index": 0, "token": "[Mock "}

    event: done
    data: {"conversation_id": "...", "reply": "...", "turn_count": 1}

The payload is JSON-encoded, so tokens containing newlines or quotes can
never break the ``data:`` framing. Standard library only.
"""

from __future__ import annotations

import json
from typing import Iterator

from app.adapter import LLMAdapter
from app.memory import ConversationStore


def format_sse_event(data: object, event: str | None = None) -> str:
    """Format one SSE event: optional ``event:`` line, ``data:`` line(s),
    and the blank line that terminates the event.

    ``data`` is JSON-encoded unless it is already a string, in which case
    each line of it becomes its own ``data:`` line (per the SSE spec).
    """
    lines: list[str] = []
    if event is not None:
        if "\n" in event or "\r" in event:
            raise ValueError("event name must not contain newlines")
        lines.append(f"event: {event}")
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    for line in payload.splitlines() or [""]:
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


def stream_reply_tokens(
    store: ConversationStore,
    adapter: LLMAdapter,
    conversation_id: str,
    user_message: str,
) -> Iterator[str]:
    """Yield reply tokens in order, updating conversation memory.

    The user message is appended before generation (so the adapter sees
    it, plus the retained prior turns, as context) and the assembled
    assistant reply is appended once the token stream is exhausted.
    """
    store.append(conversation_id, "user", user_message)
    history = store.get_history(conversation_id)
    parts: list[str] = []
    for token in adapter.generate_tokens(history):
        parts.append(token)
        yield token
    store.append(conversation_id, "assistant", "".join(parts))


def iter_sse_events(
    store: ConversationStore,
    adapter: LLMAdapter,
    conversation_id: str,
    user_message: str,
) -> Iterator[str]:
    """Yield the full SSE event stream for one chat turn.

    One ``token`` event per token (with its zero-based ``index``), then a
    single ``done`` event carrying the conversation id, the complete
    reply, and how many turns are now retained in memory.
    """
    parts: list[str] = []
    tokens = stream_reply_tokens(store, adapter, conversation_id, user_message)
    for index, token in enumerate(tokens):
        parts.append(token)
        yield format_sse_event({"index": index, "token": token}, event="token")
    yield format_sse_event(
        {
            "conversation_id": conversation_id,
            "reply": "".join(parts),
            "turn_count": store.turn_count(conversation_id),
            "mock": adapter.is_mock,
        },
        event="done",
    )
