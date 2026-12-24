"""In-memory conversation store.

Portfolio / demo code: conversations live in a plain dict in this
process, keyed by ``conversation_id``. They are lost on restart, are not
shared between workers, and there is no persistence, auth, or expiry —
all things a production service would need (e.g. Redis/PostgreSQL with a
TTL). Each conversation keeps only the last ``max_turns`` turns, where a
turn is one user message plus one assistant reply, so the context handed
to the LLM adapter stays bounded.

Standard library only.
"""

from __future__ import annotations

from app.adapter import Message

VALID_ROLES = ("user", "assistant")


class ConversationStore:
    """Bounded, in-memory chat history keyed by conversation id."""

    def __init__(self, max_turns: int = 10) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.max_turns = max_turns
        self._conversations: dict[str, list[Message]] = {}

    # -- writing ---------------------------------------------------------

    def append(self, conversation_id: str, role: str, content: str) -> Message:
        """Append one message, truncating to the last ``max_turns`` turns."""
        conversation_id = self._validate_id(conversation_id)
        if role not in VALID_ROLES:
            raise ValueError(f"role must be one of {VALID_ROLES}, got {role!r}")
        if not content or not content.strip():
            raise ValueError("content must not be empty")
        message = Message(role=role, content=content)
        history = self._conversations.setdefault(conversation_id, [])
        history.append(message)
        # A turn is a user+assistant pair, so keep at most 2*max_turns
        # messages, dropping the oldest first.
        overflow = len(history) - 2 * self.max_turns
        if overflow > 0:
            del history[:overflow]
        return message

    def add_turn(
        self, conversation_id: str, user_content: str, assistant_content: str
    ) -> None:
        """Append a complete user/assistant turn."""
        self.append(conversation_id, "user", user_content)
        self.append(conversation_id, "assistant", assistant_content)

    def clear(self, conversation_id: str) -> None:
        self._conversations.pop(conversation_id, None)

    # -- reading ---------------------------------------------------------

    def get_history(self, conversation_id: str) -> list[Message]:
        """Return a copy of the history (empty for unknown ids)."""
        return list(self._conversations.get(conversation_id, []))

    def turn_count(self, conversation_id: str) -> int:
        """Number of complete user/assistant turns currently retained."""
        return len(self._conversations.get(conversation_id, [])) // 2

    def context_summary(self, conversation_id: str) -> str:
        """Short human-readable summary of the retained context."""
        history = self.get_history(conversation_id)
        if not history:
            return "No previous messages in this conversation."
        last_user = next(
            (m.content for m in reversed(history) if m.role == "user"), None
        )
        summary = (
            f"{self.turn_count(conversation_id)} previous turn(s), "
            f"{len(history)} message(s) retained "
            f"(keeping last {self.max_turns} turn(s))."
        )
        if last_user is not None:
            summary += f' Last user message: "{last_user}"'
        return summary

    def __contains__(self, conversation_id: str) -> bool:
        return conversation_id in self._conversations

    def __len__(self) -> int:
        return len(self._conversations)

    @staticmethod
    def _validate_id(conversation_id: str) -> str:
        if not conversation_id or not conversation_id.strip():
            raise ValueError("conversation_id must not be empty")
        return conversation_id.strip()
