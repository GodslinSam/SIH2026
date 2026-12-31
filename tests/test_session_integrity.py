import importlib
import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

from session_integrity import (
    MAX_CONVERSATION_CHARS, MAX_VISIBLE_MESSAGES, append_conversation,
    assessment_record, trim_messages,
)


class SessionTests(unittest.TestCase):
    def test_bounded_history_keeps_latest_message(self):
        history = append_conversation("x" * 20000, "Newest answer", "Newest question")
        self.assertLessEqual(len(history), MAX_CONVERSATION_CHARS)
        self.assertTrue(history.endswith("Tutor: Newest question\n"))

    def test_visible_chat_bound(self):
        messages = [{"role": "user", "content": str(i)} for i in range(100)]
        trimmed = trim_messages(messages)
        self.assertEqual(len(trimmed), MAX_VISIBLE_MESSAGES)
        self.assertEqual(trimmed[-1]["content"], "99")

    def test_assessment_record_has_no_answer_key(self):
        record = assessment_record({"id": 1, "question": "Question", "expected_expression": "10 N"},
                                   "5 N", False, "Review the concept.")
        self.assertEqual(record["answer"], "5 N")
        self.assertFalse(record["correct"])
        self.assertNotIn("expected_expression", record)

    def test_focus_reminder_does_not_navigate_or_monitor_blur(self):
        st, components, v1 = (ModuleType(n) for n in (
            "streamlit", "streamlit.components", "streamlit.components.v1"))
        v1.html = Mock()
        with patch.dict(sys.modules, {
            "streamlit": st, "streamlit.components": components, "streamlit.components.v1": v1,
        }):
            focus = importlib.import_module("focus_integrity")
            markup = focus.focus_reminder_html("sample")
            self.assertIn("visibilitychange", markup)
            self.assertNotIn("location.href", markup)
            self.assertNotIn('"blur"', markup)
            self.assertIn("Your progress is preserved", markup)
