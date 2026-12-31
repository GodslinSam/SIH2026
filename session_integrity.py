"""Bounded tutoring memory and assessment records kept in Streamlit session state."""

MAX_CONVERSATION_CHARS = 8000
MAX_VISIBLE_MESSAGES = 60


def append_conversation(history: str, student: str, tutor: str) -> str:
    """Keep a bounded recent transcript; exact current prompt is stored separately."""
    return (history + f"\nStudent: {student}\nTutor: {tutor}\n")[-MAX_CONVERSATION_CHARS:]


def trim_messages(messages: list[dict]) -> list[dict]:
    return messages[-MAX_VISIBLE_MESSAGES:]


def assessment_record(question: dict, answer: str, correct: bool, feedback: str,
                      ocr_result: dict | None = None) -> dict:
    # Never store the answer key or raw OCR/provider response in a review record.
    return {
        "question_id": question["id"], "question": question["question"],
        "answer": answer, "correct": bool(correct),
        "feedback": feedback,
        "ocr_status": ocr_result.get("status") if ocr_result else None,
    }
