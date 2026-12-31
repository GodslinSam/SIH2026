import unittest
from cognitive_load import calculate_cognitive_load, update_tutoring_signals


class CognitiveLoadTests(unittest.TestCase):
    def test_bounds_and_latency_alone(self):
        self.assertEqual(calculate_cognitive_load(-10, -1, -1, -1), 0)
        self.assertEqual(calculate_cognitive_load(999, 999, 999, 999), 1)
        self.assertEqual(calculate_cognitive_load(180, 0, 0), 0.3)

    def test_fast_repeated_errors_still_trigger_support(self):
        signals = dict(attempts=0, consecutive_errors=0, repeated_hints=0)
        for _ in range(3):
            signals = update_tutoring_signals(
                **{k: signals[k] for k in ("attempts", "consecutive_errors", "repeated_hints")},
                elapsed_seconds=5, intent="ANSWER_ATTEMPT",
                correct=False, student_message="Incorrect answer",
            )
        self.assertEqual(signals["attempts"], 3)
        self.assertEqual(signals["consecutive_errors"], 3)
        self.assertGreaterEqual(signals["cognitive_load"], 0.75)

    def test_correct_answer_resets_streak(self):
        result = update_tutoring_signals(
            attempts=3, consecutive_errors=3, repeated_hints=2,
            elapsed_seconds=10, intent="ANSWER_ATTEMPT", correct=True,
            student_message="Correct answer",
        )
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["consecutive_errors"], 0)
        self.assertEqual(result["repeated_hints"], 0)
        self.assertLess(result["cognitive_load"], 0.75)

    def test_hint_requests_are_not_wrong_answers(self):
        result = update_tutoring_signals(
            attempts=1, consecutive_errors=1, repeated_hints=2,
            elapsed_seconds=5, intent="HAS_DOUBT", correct=False,
            student_message="Could I have another hint?",
        )
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["consecutive_errors"], 1)
        self.assertEqual(result["repeated_hints"], 3)
        self.assertGreaterEqual(result["cognitive_load"], 0.75)

    def test_normal_doubt_not_counted_as_hint_or_error(self):
        result = update_tutoring_signals(
            attempts=0, consecutive_errors=0, repeated_hints=0,
            elapsed_seconds=5, intent="HAS_DOUBT", correct=False,
            student_message="Why does mass affect acceleration?",
        )
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["repeated_hints"], 0)
        self.assertEqual(result["consecutive_errors"], 0)
