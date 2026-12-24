# Realtime LLM Chat Streaming (FastAPI + SSE)

A portfolio project by **Manu Subhash Kanaparthi**
([LinkedIn](https://linkedin.com/in/subhashkanaparthi)) demonstrating
token-by-token chat streaming over HTTP with FastAPI and Server-Sent
Events (SSE), plus bounded in-memory conversation history.

> **Honest scope:** this is a portfolio/demo project, **not production
> software**. The "LLM" is a clearly labelled **mock adapter**
> (`MockLLMAdapter`) that returns deterministic, templated, echo-style
> replies. **No real LLM is called and no API key is needed.** The point
> of the project is the streaming plumbing — SSE framing, token
> generation, conversation memory, and a clean adapter interface a real
> provider could slot into — not model quality.

## What it does

| Endpoint | Description |
| --- | --- |
| `POST /chat/stream` | Accepts `{"conversation_id": "...", "message": "..."}` and streams the reply token by token as Server-Sent Events: one `token` event per token, then a final `done` event with the complete reply. |
| `GET /health` | Liveness check; also reports `{"llm": "mock-llm-demo", "mock": true}`. |
| `GET /conversations/{id}` | Returns the retained history for a conversation (last N turns). |

Conversation memory is an in-memory store keyed by `conversation_id`
that keeps the last **10 turns** (a turn = one user message + one
assistant reply). The retained history is passed to the adapter as
context, and the mock reply summarises it (e.g. *"Context: 1 previous
turn(s) in this conversation (2 previous message(s))"*), so you can see
memory working across requests.

## Architecture

```
curl / client
     │  POST /chat/stream  {"conversation_id", "message"}
     ▼
app/main.py          FastAPI layer: request validation, StreamingResponse
     │               (text/event-stream, no-cache, X-Accel-Buffering: no)
     ▼
app/streaming.py     iter_sse_events(): appends user msg → yields one
     │               SSE "token" event per token → appends assembled
     │               reply → yields final "done" event
     ├──────────────► app/memory.py    ConversationStore: dict keyed by
     │                                 conversation_id, last-N-turns
     │                                 truncation, context summary
     ▼
app/adapter.py       LLMAdapter protocol  ◄── the provider seam
                     MockLLMAdapter: deterministic templated/echo reply,
                     token-by-token generator, no network, no API key
```

Design notes:

- **Core logic is standard-library only.** `app/adapter.py`,
  `app/memory.py`, and `app/streaming.py` import nothing outside the
  stdlib, so the tests run with zero installs. Only the thin
  `app/main.py` FastAPI layer needs `requirements.txt`.
- **Adapter interface, described not faked.** `LLMAdapter` is a
  `typing.Protocol` with `generate_reply(messages) -> str` and
  `generate_tokens(messages) -> Iterator[str]`. A real Gemini or Claude
  adapter would implement the same two methods — forwarding the message
  history to that provider's streaming API and yielding tokens as they
  arrive — and would be constructed with the provider client/credentials
  in `app/main.py` in place of `MockLLMAdapter()`. No such adapter is
  included or simulated here; the mock says so in every reply.
- **SSE framing is JSON-safe.** Each event's payload is JSON-encoded, so
  tokens containing newlines or quotes cannot break the `data:` framing.
  Token events carry a zero-based `index`; joining all tokens in order
  reproduces the `reply` in the `done` event exactly (asserted in tests).

### Limitations (deliberate, for a demo)

- In-memory state: history is lost on restart and not shared across
  workers. Production would use Redis/PostgreSQL with expiry.
- No authentication, rate limiting, or per-user isolation beyond the
  caller-chosen `conversation_id`.
- The mock reply is an echo template — it demonstrates streaming and
  memory, not language understanding.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Stream a reply (note `-N` to disable curl's output buffering so tokens
arrive live):

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
    -H 'Content-Type: application/json' \
    -d '{"conversation_id": "demo-1", "message": "Hello there"}'
```

```text
event: token
data: {"index": 0, "token": "[Mock "}

event: token
data: {"index": 1, "token": "LLM "}

event: token
data: {"index": 2, "token": "demo] "}

... (one token event per token) ...

event: done
data: {"conversation_id": "demo-1", "reply": "[Mock LLM demo] I received: \"Hello there\" ...", "turn_count": 1, "mock": true}
```

Send a second message with the same `conversation_id` and the reply's
context summary will report `1 previous turn(s)`. Inspect the retained
history and health with:

```bash
curl http://127.0.0.1:8000/conversations/demo-1
curl http://127.0.0.1:8000/health
```

Interactive API docs are at <http://127.0.0.1:8000/docs> while the
server is running.

## Tests

Standard-library `unittest`, no installs required:

```bash
python3 -m unittest discover -s tests -v
```

Coverage:

- **Token streaming** — tokens arrive in order, none are empty, and
  joining them reproduces the complete reply exactly.
- **SSE format** — `event:`/`data:` framing, terminating blank line,
  JSON payloads, newline-containing tokens cannot break framing, final
  `done` event contents.
- **Conversation memory** — append/history round-trip, isolation between
  conversation ids, truncation to the last N turns (oldest dropped
  first), context summary, input validation.
- **Mock determinism** — same input → same reply and same token stream,
  across calls and adapter instances; replies are labelled as mock and
  include the prior-turn context summary.
- **End-to-end stream flow** — a streamed turn is written to memory, the
  next turn sees it as context, and truncation applies during streaming.

## Skills demonstrated

- Python (typing, `Protocol`-based interfaces, dataclasses, generators)
- FastAPI + Pydantic request validation, `StreamingResponse`
- Server-Sent Events (SSE) token streaming and event framing
- LLM application architecture: provider adapter pattern, conversation
  memory/context management, bounded history truncation
- Test-driven core design: stdlib-only logic, `unittest` coverage of
  streaming order/completeness and determinism

## License

[MIT](LICENSE) © 2026 Manu Subhash Kanaparthi
