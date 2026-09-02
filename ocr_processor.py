import json
import os
import re

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

load_dotenv()


OCR_PROMPT = """
You are a strict handwriting transcription engine.

Your job is ONLY to read what is visibly written in the student's
handwritten Physics solution.

You MUST NOT:

- solve the problem
- correct the student
- infer missing mathematics
- complete unfinished equations
- invent values
- change the student's reasoning

If something cannot be read clearly, leave it uncertain.

Return ONLY valid JSON:

{
    "steps": [
        {
            "latex": "...",
            "text": "..."
        }
    ],
    "final_expression": "...",
    "confidence": 0.0
}

Rules:

1. Transcribe visible work only.
2. final_expression must contain the final answer/expression that is
   visibly written by the student.
3. If no final expression can be identified, return an empty string.
4. confidence must be between 0 and 1.
"""


class ScratchpadOCRProcessor:

    def __init__(self):

        self.vision_llm = ChatGroq(
            model=os.getenv(
                "GROQ_VISION_MODEL",
                "qwen/qwen3.6-27b"
            ),
            temperature=0.0,
            groq_api_key=os.getenv(
                "GROQ_API_KEY"
            ),
        )

    def process_scratchpad_image(
        self,
        image_base64: str
    ) -> dict:

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": OCR_PROMPT
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            "data:image/jpeg;base64,"
                            f"{image_base64}"
                        )
                    },
                },
            ]
        )

        try:

            response = (
                self.vision_llm.invoke(
                    [message]
                )
            )

            raw = response.content.strip()

        except Exception as exc:

            return {
                "status": "model_error",
                "steps": [],
                "final_expression": "",
                "confidence": 0.0,
                "error": str(exc)
            }

        try:

            match = re.search(
                r"\{.*\}",
                raw,
                flags=re.S
            )

            if not match:
                raise ValueError(
                    "OCR model did not return JSON."
                )

            data = json.loads(
                match.group(0)
            )

            return {
                "status": "success",
                "steps": data.get(
                    "steps",
                    []
                ),
                "final_expression": str(
                    data.get(
                        "final_expression",
                        ""
                    )
                ),
                "confidence": float(
                    data.get(
                        "confidence",
                        0.0
                    )
                ),
            }

        except Exception as exc:

            return {
                "status": "parse_error",
                "steps": [],
                "final_expression": "",
                "confidence": 0.0,
                "raw_ocr_text": raw,
                "error": str(exc)
            }