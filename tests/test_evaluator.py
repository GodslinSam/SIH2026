"""Test actual evaluator validation and prompts with a mocked model."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


def load_evaluator():
    # The real Pydantic models are exercised, with no Groq account required.
    service = ModuleType("langchain_groq")
    service.ChatGroq = Mock
    spec = importlib.util.spec_from_file_location(
        "offline_evaluator", Path(__file__).resolve().parents[1] / "evaluator.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"langchain_groq": service, spec.name: module}):
        spec.loader.exec_module(module)
    return module


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.module = load_evaluator()
        self.model = Mock()
        self.evaluator = self.module.GroundedEvaluator(llm=self.model)

    def output(self, **fields):
        self.model.invoke.return_value = SimpleNamespace(content=json.dumps(fields))

    def turn(self):
        return self.evaluator.analyze_turn(
            "NCERT evidence", "force", "SOCRATIC", "student's response",
            question="What causes acceleration?",
        )

    def test_question_and_context_are_separate_from_system_policy(self):
        self.output(intent="ANSWER_ATTEMPT", prerequisite_needed=False,
                    prerequisite_concept="", correct_enough=True,
                    gradable=True, confidence=0.9)
        self.assertEqual(self.turn().status, "ok")
        messages = self.model.invoke.call_args.args[0]
        self.assertEqual(messages[0][0], "system")
        self.assertEqual(messages[1][0], "human")
        data = json.loads(messages[1][1])
        self.assertEqual(data["question"], "What causes acceleration?")
        self.assertEqual(data["ncert_context"], "NCERT evidence")
        self.assertEqual(data["student_message"], "student's response")
        self.assertNotIn("student's response", messages[0][1])

    def test_invalid_or_incomplete_schema_is_unavailable(self):
        valid = dict(intent="ANSWER_ATTEMPT", prerequisite_needed=False,
                     prerequisite_concept="", correct_enough=True,
                     gradable=True, confidence=0.9)
        variants = [
            {**valid, "intent": "MASTERY"},
            {**valid, "confidence": 1.5},
            {**valid, "confidence": "0.9"},
            {**valid, "correct_enough": "true"},
            {**valid, "intent": "READY"},
            {**valid, "status": "ok"},
            {k: v for k, v in valid.items() if k != "correct_enough"},
        ]
        with self.assertLogs("offline_evaluator", level="WARNING"):
            for data in variants:
                self.output(**data)
                self.assertEqual(self.turn().status, "unavailable")

    def test_low_confidence_or_ungradable_abstains(self):
        for confidence, gradable in [(0.3, True), (0.9, False)]:
            self.output(intent="ANSWER_ATTEMPT", prerequisite_needed=False,
                        prerequisite_concept="", correct_enough=False,
                        gradable=gradable, confidence=confidence)
            self.assertEqual(self.turn().status, "uncertain")

    def test_supported_wrong_answer_is_a_valid_grade(self):
        self.output(intent="ANSWER_ATTEMPT", prerequisite_needed=False,
                    prerequisite_concept="", correct_enough=False,
                    gradable=True, confidence=0.9)
        result = self.turn()
        self.assertEqual(result.status, "ok")
        self.assertFalse(result.correct_enough)

    def test_failed_provider_is_not_an_incorrect_grade(self):
        self.model.invoke.side_effect = RuntimeError("provider unavailable")
        with self.assertLogs("offline_evaluator", level="WARNING"):
            result = self.evaluator.evaluate_assessment_answer("context", "question", "answer")
        self.assertEqual(result.status, "unavailable")

    def test_question_missing_does_not_call_model(self):
        result = self.evaluator.evaluate_feynman("context", "topic", "answer")
        self.assertEqual(result.status, "unavailable")
        self.model.invoke.assert_not_called()

    def test_counterfactual_uses_scenario_not_only_topic(self):
        self.output(passed=False, feedback="Consider the changed condition.",
                    gradable=True, confidence=0.9)
        result = self.evaluator.evaluate_counterfactual(
            "context", "force", "my answer", question="What if mass doubles?"
        )
        self.assertEqual(result.status, "ok")
        self.assertFalse(result.passed)
        self.assertEqual(json.loads(self.model.invoke.call_args.args[0][1][1])["question"],
                         "What if mass doubles?")

    def test_json_parser_rejects_extra_objects_and_non_objects(self):
        self.assertEqual(self.module.extract_json('```json\n{"a":1}\n```'), {"a": 1})
        for text in ['{"a":1} {"a":2}', 'some text {"a":1}', '[]']:
            with self.assertRaises(ValueError):
                self.module.extract_json(text)
