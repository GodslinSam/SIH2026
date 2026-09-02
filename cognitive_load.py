def calculate_cognitive_load(
    elapsed_seconds: float,
    attempts: int,
    consecutive_errors: int,
    repeated_hints: int = 0
) -> float:
    """
    Deterministic demo cognitive-load model.

    This is NOT a clinical measurement.
    It is only a tutoring-state signal.
    """

    latency_score = min(
        1.0,
        elapsed_seconds / 180.0
    )

    attempt_score = min(
        1.0,
        attempts / 4.0
    )

    error_score = min(
        1.0,
        consecutive_errors / 3.0
    )

    hint_score = min(
        1.0,
        repeated_hints / 3.0
    )

    load = (
        0.30 * latency_score
        + 0.20 * attempt_score
        + 0.35 * error_score
        + 0.15 * hint_score
    )

    return round(
        min(1.0, load),
        2
    )