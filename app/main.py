"""FastAPI layer for the realtime LLM chat streaming demo.

Portfolio project — the LLM behind this API is
:class:`app.adapter.MockLLMAdapter`, a deterministic mock/demo adapter.
No real LLM is called and no API key is needed. Swapping in a real
Gemini/Claude adapter means constructing that adapter (which implements
the same ``LLMAdapter`` protocol) instead of ``MockLLMAdapter`` below;
the endpoints and streaming code would not change.

Run locally::

    pip install -r requirements.txt
    uvicorn app.main:app --reload

Then stream a reply token by token::

    curl -N -X POST http://127.0.0.1:8000/chat/stream \\
        -H 'Content-Type: application/json' \\
        -d '{"conversation_id": "demo-1", "message": "Hello there"}'
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.adapter import MockLLMAdapter
from app.memory import ConversationStore
from app.streaming import iter_sse_events

app = FastAPI(
    title="Realtime LLM Chat Streaming (Mock LLM Demo)",
    description=(
        "Portfolio demo: FastAPI + Server-Sent Events token streaming "
        "with a deterministic mock LLM adapter. Not production; no real "
        "LLM is called."
    ),
    version="0.1.0",
)

# Single-process, in-memory demo state (lost on restart — see
# app/memory.py). A real deployment would inject a shared store and a
# real provider adapter here.
store = ConversationStore(max_turns=10)
adapter = MockLLMAdapter()


class ChatRequest(BaseModel):
    conversation_id: str = Field(..., min_length=1, examples=["demo-1"])
    message: str = Field(..., min_length=1, examples=["Hello there"])


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness check; also states plainly that the LLM is a mock."""
    return {"status": "ok", "llm": adapter.name, "mock": adapter.is_mock}


@app.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Stream the (mock) reply token by token as Server-Sent Events.

    Emits one ``token`` event per token, then a final ``done`` event
    with the complete reply. Use ``curl -N`` to see tokens arrive live.
    """
    events = iter_sse_events(
        store, adapter, request.conversation_id, request.message
    )
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # Ask reverse proxies (e.g. nginx) not to buffer the stream.
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str) -> dict[str, object]:
    """Return the retained history for a conversation (last N turns)."""
    history = store.get_history(conversation_id)
    return {
        "conversation_id": conversation_id,
        "turn_count": store.turn_count(conversation_id),
        "messages": [message.to_dict() for message in history],
    }
