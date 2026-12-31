import base64
import importlib
import io
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image


def load_module(name):
    groq = ModuleType("langchain_groq")
    groq.ChatGroq = Mock
    with patch.dict(sys.modules, {"langchain_groq": groq}):
        return importlib.import_module(name)


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.module = load_module("assessment_engine")
        self.engine = self.module.AssessmentEngine(llm=self.model)
        self.context = "Force is mass times acceleration. Electric charge is measured in coulombs."
        self.questions = [
            {"id": i+1, "type": "conceptual", "question": f"Distinct question {i+1}?",
             "concept": "force", "expected_expression": "",
             "evidence_excerpt": "Force is mass times acceleration."}
            for i in range(5)
        ]

    def generate(self):
        self.model.invoke.return_value = SimpleNamespace(content=json.dumps({"questions": self.questions}))
        return self.engine.generate(self.context, "force", count=5)

    def test_valid_questions_and_evidence(self):
        self.assertEqual(len(self.generate()), 5)

    def test_invalid_evidence_rejects_set(self):
        self.questions[0]["evidence_excerpt"] = "This passage was invented."
        self.assertEqual(self.generate(), [])

    def test_duplicate_question_rejects_set(self):
        self.questions[1]["question"] = self.questions[0]["question"]
        self.assertEqual(self.generate(), [])

    def test_numerical_answer_key_validation(self):
        self.questions[0].update(type="numerical", expected_expression="2 µC")
        self.assertEqual(len(self.generate()), 5)
        self.questions[0]["expected_expression"] = "unsupported expression"
        self.assertEqual(self.generate(), [])

    def test_invalid_first_set_retries_with_conceptual_only(self):
        invalid = [dict(q) for q in self.questions]
        invalid[0]["evidence_excerpt"] = "Invented evidence."
        self.model.invoke.side_effect = [
            SimpleNamespace(content=json.dumps({"questions": invalid})),
            SimpleNamespace(content=json.dumps({"questions": self.questions})),
        ]
        self.assertEqual(len(self.engine.generate(self.context, "force", count=5)), 5)
        self.assertEqual(self.model.invoke.call_count, 2)
        self.assertIn("conceptual questions ONLY", self.model.invoke.call_args.args[0][0][1])

    def test_conceptual_question_cannot_have_numeric_key(self):
        self.questions[0]["expected_expression"] = "1 N"
        self.assertEqual(self.generate(), [])


class OCRTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module("ocr_processor")
        self.model = Mock()
        self.processor = self.module.ScratchpadOCRProcessor(vision_llm=self.model)

    def response(self, expression="2 C", confidence=0.9):
        self.model.invoke.return_value = SimpleNamespace(content=json.dumps({
            "steps": [{"latex":"2 C","text":"2 C"}],
            "final_expression": expression, "confidence": confidence
        }))
        return self.processor.process_scratchpad_image("aW1hZ2U=")

    def test_reviewable_and_uncertain_transcription(self):
        self.assertEqual(self.response()["status"], "success")
        self.assertEqual(self.response(confidence=0.3)["status"], "uncertain")
        self.assertEqual(self.response(expression="")["status"], "uncertain")

    def test_invalid_confidence(self):
        self.assertEqual(self.response(confidence="0.9")["status"], "parse_error")
        self.assertEqual(self.response(confidence=2)["status"], "parse_error")

    def test_disabled_ocr_is_optional(self):
        with patch.dict("os.environ", {"GROQ_VISION_MODEL": ""}):
            processor = self.module.ScratchpadOCRProcessor()
        self.assertFalse(processor.available)
        self.assertEqual(processor.process_scratchpad_image("aW1hZ2U=")["status"], "unavailable")

    def test_uploaded_image_conversion_and_limits(self):
        buffer = io.BytesIO()
        Image.new("RGB", (10, 10), "white").save(buffer, format="PNG")
        converted = base64.b64decode(self.module.prepare_uploaded_image(buffer.getvalue()))
        self.assertTrue(converted.startswith(b"\xff\xd8"))
        with self.assertRaises(ValueError):
            self.module.prepare_uploaded_image(b"x" * (self.module.MAX_IMAGE_BYTES + 1))
