import json
import os
import re

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()


class AssessmentQuestion(BaseModel):

    id: int

    type: str = "conceptual"

    question: str

    concept: str

    expected_expression: str = ""


class AssessmentSet(BaseModel):

    questions: list[
        AssessmentQuestion
    ] = Field(
        default_factory=list
    )


def extract_json(
    text: str
) -> dict:

    match = re.search(
        r"\{.*\}",
        text,
        flags=re.S
    )

    if not match:

        raise ValueError(
            "No JSON returned."
        )

    return json.loads(
        match.group(0)
    )


class AssessmentEngine:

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

    def generate(
        self,
        context: str,
        topic: str,
        count: int = 10
    ) -> list[dict]:

        if not context:

            return []

        count = max(
            5,
            min(count, 10)
        )

        prompt = f"""
You are generating an independent Physics assessment.

VERIFIED NCERT CONTEXT:
{context}

TOPIC:
{topic}

Generate exactly {count} questions.

Return ONLY JSON:

{{
    "questions": [
        {{
            "id": 1,
            "type": "numerical",
            "question": "...",
            "concept": "...",
            "expected_expression": "..."
        }}
    ]
}}

Rules:

1. Use ONLY information in the NCERT context.
2. Do not use outside Physics knowledge.
3. Do not provide solutions.
4. Do not provide answers.
5. Do not create unsupported numerical values.
6. Questions should test understanding rather than memorization only.
7. Mix conceptual and numerical questions where the context supports this.
8. expected_expression must contain ONLY the expected mathematical result
   for a numerical question.
9. For conceptual questions use:
   "expected_expression": ""
10. Every question must be independently answerable.
"""

        try:

            raw = self.llm.invoke(
                prompt
            ).content

            data = extract_json(
                raw
            )

            assessment = AssessmentSet(
                **data
            )

            questions = [
                q.model_dump()
                for q in assessment.questions
            ]

            return questions[:count]

        except Exception as exc:

            print(
                f"Assessment generation failed: {exc}"
            )

            return []