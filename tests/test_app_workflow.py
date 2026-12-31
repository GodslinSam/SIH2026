"""Exercise the real Streamlit+LangGraph workflow with deterministic service mocks."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit not installed")
@unittest.skipUnless(importlib.util.find_spec("langgraph"), "LangGraph not installed")
class AppWorkflowTests(unittest.TestCase):
    def test_complete_lesson_and_assessment(self):
        from streamlit.testing.v1 import AppTest
        evidence = "Force is mass times acceleration."
        retriever = Mock()
        retriever.retrieve.return_value = {"context": evidence, "sources": []}
        evaluator = Mock()
        evaluator.analyze_turn.return_value = SimpleNamespace(
            status="ok", intent="ANSWER_ATTEMPT", prerequisite_needed=False,
            prerequisite_concept="", correct_enough=True,
        )
        evaluator.evaluate_feynman.return_value = SimpleNamespace(status="ok", passed=True)
        evaluator.evaluate_counterfactual.return_value = SimpleNamespace(status="ok", passed=True)
        evaluator.evaluate_assessment_answer.side_effect = [
            SimpleNamespace(status="unavailable", correct=False, feedback=""),
            SimpleNamespace(status="ok", correct=True, feedback=""),
        ]
        teacher = Mock()
        teacher.teach_concept.return_value = "Force is mass times acceleration. What is mass?"
        teacher.socratic.side_effect = ["Practice question 1?", "Practice question 2?", "Practice question 3?"]
        teacher.feynman.return_value = "Explain the concept in your own words."
        teacher.counterfactual.return_value = "What happens if the mass doubles?"
        assessment = Mock()
        assessment.generate.return_value = [
            {"id": i+1, "type":"numerical", "question":f"Numerical test question {i+1}?",
             "concept":"force", "expected_expression":"6 N", "evidence_excerpt":evidence}
            for i in range(5)
        ]
        assessment.generate.return_value[0].update(type="conceptual", expected_expression="")
        ocr = Mock(available=False)
        mocked = {}
        for module, name, instance in [
            ("rag_engine", "NCERTRetriever", retriever),
            ("evaluator", "GroundedEvaluator", evaluator),
            ("teaching_engine", "PedagogicalEngine", teacher),
            ("assessment_engine", "AssessmentEngine", assessment),
            ("ocr_processor", "ScratchpadOCRProcessor", ocr),
        ]:
            mocked[module] = ModuleType(module)
            setattr(mocked[module], name, Mock(return_value=instance))
        mocked["ocr_processor"].prepare_uploaded_image = Mock()
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with patch.dict(sys.modules, mocked):
            # Ensure a fresh graph is compiled with the mocked external services.
            sys.modules.pop("state_router", None)
            app = AppTest.from_file(str(app_path), default_timeout=15)
            app.run()
            self.assertFalse(app.exception, str(app.exception))
            def chat(message):
                app.chat_input[0].set_value(message).run()
                self.assertFalse(app.exception, str(app.exception))
            chat("Newton's second law")
            self.assertEqual(app.session_state["phase"], "TEACH")
            chat("Mass")
            self.assertEqual(app.session_state["phase"], "SOCRATIC")
            for i in range(3):
                chat(f"Correct answer {i+1}")
            self.assertEqual(app.session_state["phase"], "FEYNMAN")
            chat("My explanation")
            self.assertEqual(app.session_state["phase"], "COUNTERFACTUAL")
            chat("My prediction and reasoning")
            self.assertEqual(app.session_state["phase"], "ASSESSMENT_READY")
            start = next(button for button in app.button if "Start Assessment" in button.label)
            start.click().run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertTrue(app.session_state["assessment_active"])
            mastery_before = app.session_state["mastery_prob"]
            app.text_area[0].set_value("My conceptual answer")
            next(button for button in app.button if button.label == "Submit Answer").click().run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertEqual(app.session_state["assessment_index"], 0)
            self.assertEqual(app.session_state["assessment_results"], [])
            self.assertEqual(app.session_state["mastery_prob"], mastery_before)
            for index in range(5):
                app.text_area[0].set_value("My conceptual answer" if index == 0 else "6 N")
                next(button for button in app.button if button.label == "Submit Answer").click().run()
                self.assertFalse(app.exception, str(app.exception))
            self.assertEqual(app.session_state["phase"], "COMPLETED")
            self.assertEqual(sum(app.session_state["assessment_results"]), 5)
            self.assertEqual(len(app.session_state["assessment_review"]), 5)
            app.run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertEqual(app.session_state["phase"], "COMPLETED")
            self.assertEqual(sum(app.session_state["assessment_results"]), 5)
            next(button for button in app.button if button.label == "Start New Learning Session").click().run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertEqual(app.session_state["phase"], "INITIAL")
            self.assertEqual(app.session_state["assessment_results"], [])
