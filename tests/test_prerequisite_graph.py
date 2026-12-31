import unittest
from prerequisite_graph import PrerequisiteGraph


class PrerequisiteGraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = PrerequisiteGraph()

    def test_known_relationship_with_alias_and_full_topic(self):
        self.assertTrue(self.graph.is_known_prerequisite("Explain Newton’s second law", "Force"))
        self.assertEqual(self.graph.validated_prerequisite("electric field", "Coulombs law"),
                         "coulomb's law")

    def test_unknown_or_unrelated_concept_rejected(self):
        self.assertFalse(self.graph.is_known_prerequisite("projectile motion", "electric charge"))
        self.assertFalse(self.graph.is_known_prerequisite("unknown topic", "force"))
        self.assertIsNone(self.graph.resolve("massive", allow_phrase=True))
