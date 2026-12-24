"""LLM adapter interface and a clearly labelled mock implementation.

Portfolio / demo code — there is **no real LLM call anywhere in this
project** and no API key is needed or read.

The :class:`LLMAdapter` protocol is the seam where a real provider would
slot in. A production adapter for, say, Gemini or Claude would implement
the same two methods — ``generate_reply`` for a complete response and
``generate_tokens`` yielding the response piece by piece as the provider
streams it — and would be constructed with that provider's client and
credentials. That adapter is *described* here, not faked: this repository
ships only :class:`MockLLMAdapter`, which produces deterministic,
templated, echo-style replies locally.

Standard library only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Protocol, Sequence, runtime_checkable

# A "token" for demo purposes: a run of non-whitespace characters plus any
# trailing whitespace (or a standalone run of whitespace). Joining the
# tokens reproduces the original text exactly, which the tests assert.
_TOKEN_RE = re.compile(r"\S+\s*|\s+")


def tokenize(text: str) -> list[str]:
    """Split ``text`` into demo tokens whose join is ``text`` itself."""
    return _TOKEN_RE.findall(text)


@dataclass(frozen=True)
class Message:
    """One chat message. ``role`` is ``"user"`` or ``"assistant"``."""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@runtime_checkable
class LLMAdapter(Protocol):
    """Interface every LLM backend (mock or real) must satisfy.

    ``messages`` is the conversation so far, oldest first, ending with the
    latest user message. Implementations must not mutate it.
    """

    name: str
    is_mock: bool

    def generate_reply(self, messages: Sequence[Message]) -> str:
        """Return the complete reply text for ``messages``."""
        ...

    def generate_tokens(self, messages: Sequence[Message]) -> Iterator[str]:
        """Yield the reply token by token, in order.

        Joining every yielded token must give the same text as
        :meth:`generate_reply` for the same input.
        """
        ...


class MockLLMAdapter:
    """Deterministic mock/demo LLM. **Not a real model.**

    Replies are templated and echo the latest user message back, together
    with a short summary of the conversation context it was given (how
    many previous turns it can "remember"). The same input always produces
    the same output — no randomness, no clock, no network, no API key —
    which is what makes the streaming behaviour easy to test.
    """

    name = "mock-llm-demo"
    is_mock = True

    def generate_reply(self, messages: Sequence[Message]) -> str:
        last_user = self._last_user_message(messages)
        # Everything before the latest user message is prior context.
        prior = list(messages[:-1]) if messages else []
        prior_turns = len(prior) // 2
        if last_user is None:
            return (
                "[Mock LLM demo] Hello! Send me a message and I will echo "
                "it back. This is a deterministic, templated reply — no "
                "real LLM was called."
            )
        return (
            f'[Mock LLM demo] I received: "{last_user}" '
            "This is a deterministic, templated reply — no real LLM was "
            f"called. Context: {prior_turns} previous turn(s) in this "
            f"conversation ({len(prior)} previous message(s)). "
            "In a real deployment, a Gemini or Claude adapter implementing "
            "the same LLMAdapter interface would generate this response "
            "instead."
        )

    def generate_tokens(self, messages: Sequence[Message]) -> Iterator[str]:
        """Yield the mock reply one token at a time, in order."""
        yield from tokenize(self.generate_reply(messages))

    @staticmethod
    def _last_user_message(messages: Sequence[Message]) -> str | None:
        for message in reversed(messages):
            if message.role == "user":
                return message.content
        return None
