"""Tests for SSE formatting and the end-to-end token stream."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.adapter import MockLLMAdapter
from app.memory import ConversationStore
from app.streaming import format_sse_event, iter_sse_events, stream_reply_tokens


def parse_sse(raw: str) -> list[tuple[str | None, object]]:
    """Parse an SSE stream into (event, json-decoded data) pairs."""
    events = []
    for block in raw.strip().split("\n\n"):
        event, data_lines = None, []
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: ") :])
            else:  # pragma: no cover - guards the format itself
                raise AssertionError(f"unexpected SSE line: {line!r}")
        events.append((event, json.loads("\n".join(data_lines))))
    return events


class TestSSEFormat(unittest.TestCase):
    def test_event_shape_and_terminating_blank_line(self) -> None:
        raw = format_sse_event({"token": "hi "}, event="token")
        self.assertEqual(raw, 'event: token\ndata: {"token": "hi "}\n\n')

    def test_event_without_name(self) -> None:
        self.assertEqual(format_sse_event({"a": 1}), 'data: {"a": 1}\n\n')

    def test_newlines_in_token_cannot_break_framing(self) -> None:
        raw = format_sse_event({"token": "line1\nline2"}, event="token")
        # JSON escaping keeps it on a single data: line.
        self.assertEqual(raw.count("\n"), 3)  # event line, data line, blank line
        [(event, data)] = parse_sse(raw)
        self.assertEqual(event, "token")
        self.assertEqual(data, {"token": "line1\nline2"})

    def test_multiline_string_data_gets_one_data_line_each(self) -> None:
        self.assertEqual(
            format_sse_event("one\ntwo", event="note"),
            "event: note\ndata: one\ndata: two\n\n",
        )

    def test_event_name_with_newline_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_sse_event({}, event="bad\nname")


class TestStreamingFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ConversationStore(max_turns=10)
        self.adapter = MockLLMAdapter()

    def test_sse_stream_tokens_in_order_then_done(self) -> None:
        raw = "".join(
            iter_sse_events(self.store, self.adapter, "demo-1", "Hello there")
        )
        events = parse_sse(raw)

        token_events, (done_event, done_data) = events[:-1], events[-1]
        self.assertTrue(all(event == "token" for event, _ in token_events))
        self.assertEqual(
            [data["index"] for _, data in token_events],
            list(range(len(token_events))),
        )

        streamed = "".join(data["token"] for _, data in token_events)
        self.assertEqual(done_event, "done")
        self.assertEqual(done_data["reply"], streamed)  # completeness
        self.assertEqual(done_data["conversation_id"], "demo-1")
        self.assertEqual(done_data["turn_count"], 1)
        self.assertTrue(done_data["mock"])
        self.assertIn('"Hello there"', streamed)

    def test_stream_updates_memory_and_second_turn_sees_context(self) -> None:
        first = "".join(stream_reply_tokens(self.store, self.adapter, "c1", "First"))
        second = "".join(stream_reply_tokens(self.store, self.adapter, "c1", "Second"))
        self.assertIn("0 previous turn(s)", first)
        self.assertIn("1 previous turn(s)", second)

        history = self.store.get_history("c1")
        self.assertEqual(
            [(m.role, m.content) for m in history],
            [
                ("user", "First"),
                ("assistant", first),
                ("user", "Second"),
                ("assistant", second),
            ],
        )

    def test_stream_respects_memory_truncation(self) -> None:
        store = ConversationStore(max_turns=1)
        for i in range(3):
            "".join(stream_reply_tokens(store, self.adapter, "c1", f"msg {i}"))
        self.assertEqual(store.turn_count("c1"), 1)
        self.assertEqual(store.get_history("c1")[0].content, "msg 2")

    def test_empty_message_rejected_before_any_event(self) -> None:
        with self.assertRaises(ValueError):
            list(iter_sse_events(self.store, self.adapter, "c1", "   "))
        self.assertEqual(self.store.get_history("c1"), [])


if __name__ == "__main__":
    unittest.main()
