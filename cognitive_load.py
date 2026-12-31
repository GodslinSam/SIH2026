"""Deterministic tutoring-struggle heuristic, not a clinical measurement."""
import re


def _scaled(value: float, limit: float) -> float:
    return max(0.0, min(1.0, value / limit))


def calculate_cognitive_load(
    elapsed_seconds: float,
    attempts: int,
    consecutive_errors: int,
    repeated_hints: int = 0,
) -> float:
    load = (
        0.30 * _scaled(elapsed_seconds, 180.0)
        + 0.20 * _scaled(attempts, 4.0)
        + 0.35 * _scaled(consecutive_errors, 3.0)
        + 0.15 * _scaled(repeated_hints, 3.0)
    )
    # A repeated struggle signal is enough to offer support, even when the
    # student responds quickly. These thresholds are prototype assumptions.
    if consecutive_errors >= 3 or repeated_hints >= 3:
        load = max(load, 0.75)
    return round(min(1.0, load), 2)


def update_tutoring_signals(
    *, attempts: int, consecutive_errors: int, repeated_hints: int,
    elapsed_seconds: float, intent: str, correct: bool, student_message: str,
) -> dict:
    """Track the current struggle streak rather than lifetime attempts.

    Only evaluated attempts count as attempts. A correctly answered prompt
    clears the streak. Explicit hint/clue requests are counted heuristically
    when the evaluator identifies a doubt, not inferred from mere latency.
    """
    if intent == "ANSWER_ATTEMPT":
        if correct:
            attempts = consecutive_errors = repeated_hints = 0
        else:
            attempts += 1
            consecutive_errors += 1
    elif intent == "HAS_DOUBT" and re.search(
        r"\b(?:hints?|clues?)\b", student_message, re.IGNORECASE
    ):
        repeated_hints += 1

    return {
        "attempts": attempts,
        "consecutive_errors": consecutive_errors,
        "repeated_hints": repeated_hints,
        "cognitive_load": calculate_cognitive_load(
            elapsed_seconds, attempts, consecutive_errors, repeated_hints
        ),
    }
