"""Tests for the in-memory conversation store."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.memory import ConversationStore


class TestConversationMemory(unittest.TestCase):
    def test_append_and_history_round_trip(self) -> None:
        store = ConversationStore()
        store.add_turn("c1", "Hello", "Hi there")
        store.add_turn("c1", "How are you?", "Fine, thanks")
        history = store.get_history("c1")
        self.assertEqual(
            [(m.role, m.content) for m in history],
            [
                ("user", "Hello"),
                ("assistant", "Hi there"),
                ("user", "How are you?"),
                ("assistant", "Fine, thanks"),
            ],
        )
        self.assertEqual(store.turn_count("c1"), 2)

    def test_unknown_conversation_is_empty(self) -> None:
        store = ConversationStore()
        self.assertEqual(store.get_history("nope"), [])
        self.assertEqual(store.turn_count("nope"), 0)
        self.assertNotIn("nope", store)

    def test_conversations_are_isolated_by_id(self) -> None:
        store = ConversationStore()
        store.add_turn("a", "for a", "reply a")
        store.add_turn("b", "for b", "reply b")
        self.assertEqual(store.get_history("a")[0].content, "for a")
        self.assertEqual(store.get_history("b")[0].content, "for b")
        self.assertEqual(len(store), 2)

    def test_truncation_keeps_only_last_n_turns(self) -> None:
        store = ConversationStore(max_turns=2)
        for i in range(5):
            store.add_turn("c1", f"user {i}", f"assistant {i}")
        history = store.get_history("c1")
        self.assertEqual(len(history), 4)  # 2 turns = 4 messages
        self.assertEqual(
            [m.content for m in history],
            ["user 3", "assistant 3", "user 4", "assistant 4"],
        )
        self.assertEqual(store.turn_count("c1"), 2)

    def test_truncation_drops_oldest_messages_first(self) -> None:
        store = ConversationStore(max_turns=1)
        store.append("c1", "user", "first")
        store.append("c1", "assistant", "reply")
        store.append("c1", "user", "second")
        self.assertEqual(
            [m.content for m in store.get_history("c1")], ["reply", "second"]
        )

    def test_history_is_a_copy(self) -> None:
        store = ConversationStore()
        store.add_turn("c1", "Hello", "Hi")
        store.get_history("c1").clear()
        self.assertEqual(len(store.get_history("c1")), 2)

    def test_context_summary_mentions_turns_and_last_user_message(self) -> None:
        store = ConversationStore(max_turns=10)
        self.assertIn("No previous messages", store.context_summary("c1"))
        store.add_turn("c1", "Remember this", "Okay")
        summary = store.context_summary("c1")
        self.assertIn("1 previous turn(s)", summary)
        self.assertIn('"Remember this"', summary)

    def test_invalid_inputs_raise(self) -> None:
        store = ConversationStore()
        with self.assertRaises(ValueError):
            store.append("", "user", "hi")
        with self.assertRaises(ValueError):
            store.append("c1", "system", "hi")
        with self.assertRaises(ValueError):
            store.append("c1", "user", "   ")
        with self.assertRaises(ValueError):
            ConversationStore(max_turns=0)

    def test_clear_removes_conversation(self) -> None:
        store = ConversationStore()
        store.add_turn("c1", "Hello", "Hi")
        store.clear("c1")
        self.assertEqual(store.get_history("c1"), [])


if __name__ == "__main__":
    unittest.main()
