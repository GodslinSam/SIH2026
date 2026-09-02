import json
import os
import re

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq

load_dotenv()


# ============================================================
# PYDANTIC MODELS
# ============================================================

class StudentTurnAnalysis(BaseModel):

    intent: str = Field(
        default="OTHER"
    )

    prerequisite_needed: bool = False

    prerequisite_concept: str = ""

    correct_enough: bool = False


class FeynmanEvaluation(BaseModel):

    passed: bool = False

    feedback: str = ""

    confidence: float = 0.0


class CounterfactualEvaluation(BaseModel):

    passed: bool = False

    feedback: str = ""

    confidence: float = 0.0


class AnswerEvaluation(BaseModel):

    correct: bool = False

    conceptual_error: bool = False

    calculation_error: bool = False

    feedback: str = ""

    confidence: float = 0.0


# ============================================================
# JSON PARSER
# ============================================================

def extract_json(text: str) -> dict:

    match = re.search(
        r"\{.*\}",
        text,
        flags=re.S
    )

    if not match:
        raise ValueError(
            "Model did not return JSON."
        )

    return json.loads(
        match.group(0)
    )


# ============================================================
# EVALUATOR
# ============================================================

class GroundedEvaluator:

    def __init__(self):

        self.llm = ChatGroq(
            model=os.getenv(
                "GROQ_TEXT_MODEL",
                "openai/gpt-oss-120b"
            ),
            temperature=0.0,
            groq_api_key=os.getenv(
                "GROQ_API_KEY"
            ),
        )

    def _call(
        self,
        prompt: str
    ) -> dict:

        response = self.llm.invoke(
            prompt
        )

        return extract_json(
            response.content
        )

    # ========================================================
    # STUDENT TURN
    # ========================================================

    def analyze_turn(
        self,
        context: str,
        topic: str,
        phase: str,
        student_message: str
    ) -> StudentTurnAnalysis:

        if not context:

            return StudentTurnAnalysis()

        prompt = f"""
You are a strict educational state evaluator.

VERIFIED NCERT CONTEXT:
{context}

TOPIC:
{topic}

CURRENT PHASE:
{phase}

STUDENT MESSAGE:
{student_message}

Return ONLY JSON:

{{
    "intent": "HAS_DOUBT|ANSWER_ATTEMPT|READY|OTHER",
    "prerequisite_needed": false,
    "prerequisite_concept": "",
    "correct_enough": false
}}

Rules:

- Use only the supplied NCERT context.
- Do not answer the student.
- If the student explicitly demonstrates that they do not understand
  a prerequisite concept, set prerequisite_needed=true.
- Only name a prerequisite if it is supported by the supplied context.
- A doubt is not automatically an incorrect answer.
- Do not treat "I understand" as mastery.
- For ANSWER_ATTEMPT, set correct_enough=true ONLY when the
  student's answer demonstrates a conceptually correct understanding
  supported by the NCERT context.
- For ANSWER_ATTEMPT, set correct_enough=false when the answer is
  conceptually incorrect, substantially incomplete, or unsupported
  by the NCERT context.
- If the student is asking a question rather than attempting an
  answer, use HAS_DOUBT and keep correct_enough=false.
"""

        try:

            result = self._call(
                prompt
            )

            return StudentTurnAnalysis(
                **result
            )

        except Exception as exc:

            print(
                f"Turn evaluation failed: {exc}"
            )

            return StudentTurnAnalysis()

    # ========================================================
    # FEYNMAN EVALUATION
    # ========================================================

    def evaluate_feynman(
        self,
        context: str,
        topic: str,
        answer: str
    ) -> FeynmanEvaluation:

        if not context:

            return FeynmanEvaluation()

        prompt = f"""
Evaluate the student's Feynman explanation.

VERIFIED NCERT CONTEXT:
{context}

TOPIC:
{topic}

STUDENT EXPLANATION:
{answer}

Return ONLY JSON:

{{
    "passed": true,
    "feedback": "",
    "confidence": 0.0
}}

Rules:

- Compare ONLY against the supplied NCERT context.
- The student must demonstrate conceptual understanding.
- Do not require wording to exactly match NCERT.
- Do not reward unsupported claims.
- Do not reveal the correct answer.
- confidence must be between 0 and 1.
"""

        try:

            return FeynmanEvaluation(
                **self._call(prompt)
            )

        except Exception as exc:

            print(
                f"Feynman evaluation failed: {exc}"
            )

            return FeynmanEvaluation()

    # ========================================================
    # COUNTERFACTUAL EVALUATION
    # ========================================================

    def evaluate_counterfactual(
        self,
        context: str,
        topic: str,
        answer: str
    ) -> CounterfactualEvaluation:

        if not context:

            return CounterfactualEvaluation()

        prompt = f"""
Evaluate the student's counterfactual reasoning.

VERIFIED NCERT CONTEXT:
{context}

TOPIC:
{topic}

STUDENT RESPONSE:
{answer}

Return ONLY JSON:

{{
    "passed": true,
    "feedback": "",
    "confidence": 0.0
}}

Rules:

- Evaluate ONLY against the supplied context.
- Check whether the student understands the causal relationship.
- Do not reward unsupported facts.
- Do not reveal the correct answer.
- confidence must be between 0 and 1.
"""

        try:

            return CounterfactualEvaluation(
                **self._call(prompt)
            )

        except Exception as exc:

            print(
                f"Counterfactual evaluation failed: {exc}"
            )

            return CounterfactualEvaluation()

    # ========================================================
    # ASSESSMENT EVALUATION
    # ========================================================

    def evaluate_assessment_answer(
        self,
        context: str,
        question: str,
        student_answer: str
    ) -> AnswerEvaluation:

        if not context:

            return AnswerEvaluation()

        prompt = f"""
You are evaluating an independent student assessment.

VERIFIED NCERT CONTEXT:
{context}

QUESTION:
{question}

STUDENT ANSWER:
{student_answer}

Return ONLY JSON:

{{
    "correct": false,
    "conceptual_error": false,
    "calculation_error": false,
    "feedback": "",
    "confidence": 0.0
}}

Rules:

- Use only the supplied verified NCERT context.
- Do not use outside knowledge.
- Do not reveal the correct answer.
- Do not include the correct answer in feedback.
- confidence must be between 0 and 1.
- Distinguish conceptual errors from calculation errors when possible.
"""

        try:

            return AnswerEvaluation(
                **self._call(prompt)
            )

        except Exception as exc:

            print(
                f"Assessment evaluation failed: {exc}"
            )

            return AnswerEvaluation()