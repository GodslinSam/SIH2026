"""Read-only service smoke test. Run from the repo root: python -m scripts.live_smoke."""
import argparse
import io
import os
import sys

from dotenv import load_dotenv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="Coulomb's law electric charge")
    args = parser.parse_args()
    load_dotenv()
    missing = [name for name in (
        "GROQ_API_KEY", "CHROMA_TENANT", "CHROMA_DATABASE", "CHROMA_API_KEY"
    ) if not os.getenv(name)]
    if missing:
        print("Missing environment variables:", ", ".join(missing))
        return 1

    from assessment_engine import AssessmentEngine
    from evaluator import GroundedEvaluator
    from rag_engine import NCERTRetriever
    from teaching_engine import PedagogicalEngine
    from ocr_processor import ScratchpadOCRProcessor, prepare_uploaded_image
    from math_verifier import verify_numeric_answer
    from PIL import Image, ImageDraw, ImageFont

    failed = []
    try:
        result = NCERTRetriever().retrieve(args.query)
        context = result["context"]
        if not context or not result["sources"]:
            raise ValueError("No relevant indexed NCERT evidence")
        print("PASS: Chroma Cloud retrieval")
    except Exception as exc:
        print("FAIL: Chroma Cloud retrieval:", type(exc).__name__)
        return 1

    try:
        answer = PedagogicalEngine().teach_concept(context, args.query)
        if not answer.strip() or answer.startswith(("I could not", "I do not have enough")):
            raise ValueError("No successful lesson")
        print("PASS: Groq grounded lesson")
    except Exception as exc:
        print("FAIL: Groq grounded lesson:", type(exc).__name__)
        failed.append("lesson")

    try:
        evaluator = GroundedEvaluator()
        evidence = "For a fixed mass, acceleration is directly proportional to net force."
        question = "What happens to acceleration when net force doubles while mass is fixed?"
        correct = evaluator.analyze_turn(evidence, "Force", "SOCRATIC", "It doubles.",
                                         question=question)
        wrong = evaluator.analyze_turn(evidence, "Force", "SOCRATIC", "It halves.",
                                       question=question)
        if not (correct.status == wrong.status == "ok" and
                correct.correct_enough and not wrong.correct_enough and
                correct.intent == wrong.intent == "ANSWER_ATTEMPT"):
            raise ValueError("Unexpected evaluator result")
        print("PASS: Live evaluator correct and incorrect responses")
    except Exception as exc:
        print("FAIL: Live evaluator:", type(exc).__name__)
        failed.append("evaluator")

    try:
        questions = AssessmentEngine().generate(context, args.query, count=5)
        if len(questions) != 5:
            raise ValueError("Could not generate five valid questions")
        print("PASS: Live assessment generation")
    except Exception as exc:
        print("FAIL: Live assessment generation:", type(exc).__name__)
        failed.append("assessment")

    if not os.getenv("GROQ_VISION_MODEL", "").strip():
        print("PENDING: optional handwriting vision model not configured")
    else:
        try:
            image = Image.new("RGB", (640, 200), "white")
            ImageDraw.Draw(image).text((40, 55), "2 C", fill="black", font=ImageFont.load_default(size=64))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            result = ScratchpadOCRProcessor().process_scratchpad_image(
                prepare_uploaded_image(buffer.getvalue())
            )
            if result["status"] != "success" or not verify_numeric_answer(result["final_expression"], "2 C"):
                raise ValueError("OCR synthetic text was not transcribed correctly")
            print("PASS: Groq vision synthetic-image OCR (handwriting still requires manual validation)")
        except Exception as exc:
            print("FAIL: Groq vision OCR:", type(exc).__name__)
            failed.append("OCR")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
