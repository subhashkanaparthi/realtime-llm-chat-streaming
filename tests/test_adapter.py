"""Tests for the mock LLM adapter: determinism and token streaming."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.adapter import LLMAdapter, Message, MockLLMAdapter, tokenize


def history(*pairs: tuple[str, str]) -> list[Message]:
    messages: list[Message] = []
    for user, assistant in pairs:
        messages.append(Message("user", user))
        messages.append(Message("assistant", assistant))
    return messages


class TestMockDeterminism(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = MockLLMAdapter()
        self.messages = history(("Hi", "Hello!")) + [Message("user", "How are you?")]

    def test_reply_is_deterministic_across_calls_and_instances(self) -> None:
        first = self.adapter.generate_reply(self.messages)
        second = self.adapter.generate_reply(self.messages)
        third = MockLLMAdapter().generate_reply(list(self.messages))
        self.assertEqual(first, second)
        self.assertEqual(first, third)

    def test_reply_is_clearly_labelled_mock_and_echoes_user(self) -> None:
        reply = self.adapter.generate_reply(self.messages)
        self.assertTrue(self.adapter.is_mock)
        self.assertIn("[Mock LLM demo]", reply)
        self.assertIn("no real LLM was called", reply)
        self.assertIn('"How are you?"', reply)

    def test_reply_includes_context_summary_of_prior_turns(self) -> None:
        reply = self.adapter.generate_reply(self.messages)
        self.assertIn("1 previous turn(s)", reply)
        self.assertIn("2 previous message(s)", reply)

        fresh = self.adapter.generate_reply([Message("user", "First message")])
        self.assertIn("0 previous turn(s)", fresh)

    def test_empty_history_greets_without_crashing(self) -> None:
        reply = self.adapter.generate_reply([])
        self.assertIn("[Mock LLM demo]", reply)

    def test_adapter_satisfies_protocol(self) -> None:
        self.assertIsInstance(self.adapter, LLMAdapter)


class TestTokenStreaming(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = MockLLMAdapter()
        self.messages = [Message("user", "Stream this reply please")]

    def test_tokens_join_to_complete_reply_in_order(self) -> None:
        tokens = list(self.adapter.generate_tokens(self.messages))
        self.assertGreater(len(tokens), 1)
        self.assertTrue(all(tokens), "no empty tokens")
        self.assertEqual("".join(tokens), self.adapter.generate_reply(self.messages))

    def test_first_and_last_tokens(self) -> None:
        tokens = list(self.adapter.generate_tokens(self.messages))
        self.assertEqual(tokens[0].strip(), "[Mock")
        self.assertTrue(tokens[-1].strip().endswith("instead."))

    def test_token_stream_is_deterministic(self) -> None:
        self.assertEqual(
            list(self.adapter.generate_tokens(self.messages)),
            list(MockLLMAdapter().generate_tokens(self.messages)),
        )

    def test_tokenize_round_trips_arbitrary_text(self) -> None:
        for text in ["", "one", "a  b\n c ", "  leading and trailing  "]:
            self.assertEqual("".join(tokenize(text)), text)


if __name__ == "__main__":
    unittest.main()
