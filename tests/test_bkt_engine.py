import unittest
from bkt_engine import BKTEngine


class BKTEngineTests(unittest.TestCase):
    def test_progression_requires_probability_and_three_distinct_correct_prompts(self):
        engine = BKTEngine()
        self.assertEqual(engine.observe_practice("force", "Question one", True), 0.723)
        self.assertFalse(engine.ready_for_checkpoint("force"))
        self.assertEqual(engine.observe_practice("force", "Question two", True), 0.871)
        self.assertFalse(engine.ready_for_checkpoint("force"))
        self.assertEqual(engine.observe_practice("force", "Question three", True), 0.945)
        self.assertTrue(engine.ready_for_checkpoint("force"))

    def test_repeated_or_missing_prompt_cannot_inflate_mastery(self):
        engine = BKTEngine()
        first = engine.observe_practice("force", "What is force?", True)
        self.assertEqual(engine.observe_practice(" FORCE ", "  what IS force? ", True), first)
        self.assertEqual(engine.observe_practice("force", "", True), first)
        self.assertEqual(engine.correct_practice_count("force"), 1)

    def test_concept_isolation(self):
        engine = BKTEngine()
        engine.observe_practice("force", "First", True)
        self.assertEqual(engine.get_mastery("energy"), 0.5)
        self.assertEqual(engine.correct_practice_count("energy"), 0)

    def test_incorrect_answers_reduce_mastery_and_do_not_count(self):
        engine = BKTEngine()
        before = engine.observe_practice("force", "First", True)
        after = engine.observe_practice("force", "Second", False)
        self.assertLess(after, before)
        self.assertEqual(engine.correct_practice_count("force"), 1)

    def test_checkpoint_observation_is_not_practice_evidence(self):
        engine = BKTEngine()
        engine.update("force", True)
        engine.update("force", True)
        self.assertGreater(engine.get_mastery("force"), 0.8)
        self.assertFalse(engine.ready_for_checkpoint("force"))

    def test_invalid_parameters(self):
        for kwargs in [{"p_guess": -0.1}, {"p_slip": float("nan")}, {"min_correct_practice": 0}]:
            with self.assertRaises(ValueError):
                BKTEngine(**kwargs)
