"""Offline tests for state router decisions, with external services mocked."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from bkt_engine import BKTEngine


def load_router():
    # Avoid model initialization and network calls. If LangGraph is installed,
    # compile the real graph; otherwise still exercise the actual node functions.
    services = {}
    for module, name in [
        ("evaluator", "GroundedEvaluator"),
        ("rag_engine", "NCERTRetriever"),
        ("teaching_engine", "PedagogicalEngine"),
    ]:
        services[module] = ModuleType(module)
        setattr(services[module], name, Mock)
    has_langgraph = importlib.util.find_spec("langgraph") is not None
    if not has_langgraph:
        services["langgraph"] = ModuleType("langgraph")
        services["langgraph.graph"] = ModuleType("langgraph.graph")
        services["langgraph.graph"].StateGraph = lambda *_: Mock()
        services["langgraph.graph"].END = "__end__"
    path = Path(__file__).resolve().parents[1] / "state_router.py"
    spec = importlib.util.spec_from_file_location("transition_test_router", path)
    router = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, services):
        spec.loader.exec_module(router)
    return router, has_langgraph


class LearningTransitionTests(unittest.TestCase):
    def setUp(self):
        self.router, self.has_langgraph = load_router()
        self.state = {
            "topic": "force", "student_query": "My answer",
            "ncert_context": "Force is mass times acceleration.",
            "phase": "SOCRATIC", "mastery_prob": 0.5,
            "last_learning_prompt": "What is the net force?",
            "last_learning_context": "NCERT evidence for the previous question.",
            "bkt_engine": BKTEngine(), "feynman_passed": False,
            "counterfactual_passed": False,
        }
        self.router.evaluator.analyze_turn.return_value = SimpleNamespace(
            intent="ANSWER_ATTEMPT", prerequisite_needed=False,
            prerequisite_concept="", correct_enough=True, status="ok",
        )
        self.router.evaluator.evaluate_feynman.return_value = SimpleNamespace(
            passed=True, confidence=0.9, status="ok",
        )
        self.router.evaluator.evaluate_counterfactual.return_value = SimpleNamespace(
            passed=True, confidence=0.9, status="ok",
        )
        self.router.teacher.feynman.return_value = "Explain force in your own words."
        self.router.teacher.counterfactual.return_value = "What if the mass doubles?"

    def seed_two_correct_practice_answers(self):
        engine = self.state["bkt_engine"]
        engine.observe_practice("force", "Define mass.", True)
        self.state["mastery_prob"] = engine.observe_practice(
            "force", "Define acceleration.", True
        )

    def test_mastery_updates_before_checkpoint_selection(self):
        self.seed_two_correct_practice_answers()
        self.router.analyze_node(self.state)
        self.assertEqual(self.state["mastery_prob"], 0.945)
        self.assertEqual(self.router.route_analysis_node(self.state), "feynman")
        self.router.feynman_node(self.state)
        self.assertEqual(self.state["phase"], "FEYNMAN")
        self.assertEqual(self.state["response"], "Explain force in your own words.")
        self.router.evaluator.evaluate_feynman.assert_not_called()

    def test_checkpoints_then_ready(self):
        self.seed_two_correct_practice_answers()
        self.router.analyze_node(self.state)
        self.router.feynman_node(self.state)
        self.router.analyze_node(self.state)
        self.assertEqual(self.router.route_analysis_node(self.state), "evaluate_checkpoint")
        self.router.evaluate_checkpoint_node(self.state)
        self.assertEqual(self.state["mastery_prob"], 0.978)
        self.assertEqual(self.router.route_after_analysis(self.state), "counterfactual")
        self.router.counterfactual_node(self.state)
        self.assertEqual(self.state["response"], "What if the mass doubles?")
        self.router.evaluate_checkpoint_node(self.state)
        self.assertEqual(self.router.route_after_analysis(self.state), "stop")
        self.router.stop_node(self.state)
        self.assertEqual(self.state["phase"], "ASSESSMENT_READY")
        self.assertTrue(self.state["feynman_passed"])
        self.assertTrue(self.state["counterfactual_passed"])
        self.router.evaluator.analyze_turn.assert_called_once()

    def test_one_correct_answer_cannot_unlock_checkpoint(self):
        self.router.analyze_node(self.state)
        self.assertEqual(self.state["mastery_prob"], 0.723)
        self.assertEqual(self.router.route_analysis_node(self.state), "socratic")

    def test_missing_socratic_prompt_does_not_change_mastery(self):
        self.state["last_learning_prompt"] = ""
        self.router.analyze_node(self.state)
        self.assertEqual(self.state["mastery_prob"], 0.5)

    def test_doubt_does_not_change_mastery(self):
        self.router.evaluator.analyze_turn.return_value.intent = "HAS_DOUBT"
        self.router.analyze_node(self.state)
        self.assertEqual(self.state["mastery_prob"], 0.5)
        self.assertEqual(self.router.route_analysis_node(self.state), "socratic")

    def test_failed_retrieval_preserves_checkpoint(self):
        self.state.update(phase="COUNTERFACTUAL", ncert_context="", feynman_passed=True)
        self.router.analyze_node(self.state)
        self.assertEqual(self.router.route_analysis_node(self.state), "stop")
        self.router.stop_node(self.state)
        self.assertEqual(self.state["phase"], "COUNTERFACTUAL")
        self.assertTrue(self.state["feynman_passed"])
        self.assertEqual(self.state["mastery_prob"], 0.5)
        self.router.evaluator.evaluate_counterfactual.assert_not_called()

    def test_failed_checkpoint_generation_is_retried_not_graded(self):
        self.seed_two_correct_practice_answers()
        self.router.teacher.feynman.return_value = "I could not generate a response safely because the tutoring model failed."
        self.router.analyze_node(self.state)
        self.router.feynman_node(self.state)
        self.assertEqual(self.state["phase"], "FEYNMAN_PENDING")
        self.router.analyze_node(self.state)
        self.assertEqual(self.router.route_analysis_node(self.state), "feynman")
        self.assertEqual(self.state["mastery_prob"], 0.945)
        self.router.evaluator.evaluate_feynman.assert_not_called()

    def test_third_incorrect_answer_routes_to_adaptive_fallback(self):
        self.state.update(attempts=2, consecutive_errors=2, repeated_hints=0,
                          response_elapsed_seconds=5)
        self.router.evaluator.analyze_turn.return_value.correct_enough = False
        self.router.analyze_node(self.state)
        self.assertEqual(self.state["consecutive_errors"], 3)
        self.assertGreaterEqual(self.state["cognitive_load"], 0.75)
        self.assertEqual(self.router.route_analysis_node(self.state), "adaptive_fallback")
        self.router.teacher.adaptive_fallback.return_value = "Let's start with a simpler question."
        self.router.adaptive_fallback_node(self.state)
        self.assertEqual(self.state["phase"], "ADAPTIVE_FALLBACK")
        self.assertEqual(self.state["consecutive_errors"], 0)
        self.assertEqual(self.state["cognitive_load"], 0.0)

    def test_failed_fallback_keeps_counters_and_phase(self):
        self.state.update(attempts=3, consecutive_errors=3, cognitive_load=0.75)
        self.router.teacher.adaptive_fallback.return_value = (
            "I could not generate a response safely because the tutoring model failed."
        )
        self.router.adaptive_fallback_node(self.state)
        self.assertEqual(self.state["phase"], "SOCRATIC")
        self.assertEqual(self.state["consecutive_errors"], 3)

    def test_socratic_evaluation_uses_original_question_and_context(self):
        self.router.analyze_node(self.state)
        self.router.evaluator.analyze_turn.assert_called_once_with(
            "NCERT evidence for the previous question.", "force", "SOCRATIC",
            "My answer", question="What is the net force?",
        )

    def test_failed_socratic_evaluation_preserves_progress(self):
        self.state.update(attempts=2, consecutive_errors=2, cognitive_load=0.6)
        self.router.evaluator.analyze_turn.return_value.status = "unavailable"
        self.router.analyze_node(self.state)
        self.assertEqual(self.state["mastery_prob"], 0.5)
        self.assertEqual(self.state["consecutive_errors"], 2)
        self.assertEqual(self.router.route_analysis_node(self.state), "stop")
        self.router.stop_node(self.state)
        self.assertEqual(self.state["phase"], "SOCRATIC")
        self.assertEqual(self.state["last_learning_prompt"], "What is the net force?")
        self.assertIn("unchanged", self.state["response"])

    def test_counterfactual_uncertainty_preserves_checkpoint_and_mastery(self):
        self.seed_two_correct_practice_answers()
        self.router.analyze_node(self.state)
        self.router.feynman_node(self.state)
        self.router.evaluate_checkpoint_node(self.state)
        self.router.counterfactual_node(self.state)
        before = self.state["mastery_prob"]
        self.state["ncert_context"] = "New unrelated retrieval"
        self.router.evaluator.evaluate_counterfactual.return_value.status = "uncertain"
        self.router.evaluate_checkpoint_node(self.state)
        self.router.evaluator.evaluate_counterfactual.assert_called_once_with(
            "Force is mass times acceleration.", "force", "My answer",
            question="What if the mass doubles?",
        )
        self.assertEqual(self.state["mastery_prob"], before)
        self.assertTrue(self.state["feynman_passed"])
        self.assertFalse(self.state["counterfactual_passed"])
        self.assertEqual(self.router.route_after_analysis(self.state), "stop")
        self.router.stop_node(self.state)
        self.assertEqual(self.state["phase"], "COUNTERFACTUAL")
        self.assertEqual(self.state["last_learning_prompt"], "What if the mass doubles?")

    def test_missing_checkpoint_question_regenerates_instead_of_grading(self):
        self.state.update(phase="FEYNMAN", last_learning_prompt="")
        self.router.evaluate_checkpoint_node(self.state)
        self.assertEqual(self.state["phase"], "FEYNMAN_PENDING")
        self.assertEqual(self.router.route_after_analysis(self.state), "feynman")
        self.router.evaluator.evaluate_feynman.assert_not_called()

    def test_prerequisite_retrieves_own_evidence_and_does_not_pollute_main_mastery(self):
        self.state.update(topic="Explain Newton's second law", prerequisite_concept="force",
                          prerequisite_needed=True)
        self.router.retriever.retrieve.return_value = {
            "context": "NCERT prerequisite evidence", "sources": [{"page": 3}]
        }
        self.router.teacher.teach_prerequisite.return_value = "What is force?"
        self.router.prerequisite_node(self.state)
        self.router.retriever.retrieve.assert_called_once_with("force", k=5)
        self.router.teacher.teach_prerequisite.assert_called_once_with("NCERT prerequisite evidence", "force")
        self.assertEqual(self.state["phase"], "PREREQUISITE_CHECK")
        self.assertEqual(self.state["active_prerequisite"], "force")
        self.router.analyze_node(self.state)
        self.assertEqual(self.state["mastery_prob"], 0.5)
        self.assertEqual(self.state["bkt_engine"].get_mastery("force"), 0.723)
        self.assertEqual(self.router.route_analysis_node(self.state), "socratic")

    def test_invalid_prerequisite_marker_is_not_executed(self):
        self.state["topic"] = "projectile motion"
        self.router.teacher.socratic.return_value = "What is velocity?\nPREREQUISITE_NEEDED: electric charge"
        self.router.socratic_node(self.state)
        self.assertEqual(self.state["response"], "What is velocity?")
        self.router.retriever.retrieve.assert_not_called()

    def test_prerequisite_without_evidence_never_teaches(self):
        self.state.update(topic="Explain Newton's second law", prerequisite_concept="force")
        self.router.retriever.retrieve.return_value = {"context": "", "sources": []}
        self.router.prerequisite_node(self.state)
        self.router.teacher.teach_prerequisite.assert_not_called()
        self.assertEqual(self.state["last_learning_prompt"], "")

    def test_compiled_workflow_when_langgraph_installed(self):
        if not self.has_langgraph:
            self.skipTest("LangGraph not installed in this offline environment")
        self.seed_two_correct_practice_answers()
        self.router.retriever.retrieve.return_value = {
            "context": self.state["ncert_context"], "sources": [],
        }
        result = self.router.app.invoke(self.state)
        self.assertEqual(result["phase"], "FEYNMAN")
        self.assertEqual(result["mastery_prob"], 0.945)
        self.assertEqual(result["response"], "Explain force in your own words.")


if __name__ == "__main__":
    unittest.main()
