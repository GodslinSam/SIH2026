class BKTEngine:
    """
    Concept-specific Bayesian-style mastery tracker.

    Each Physics concept has its own P(L).
    """

    def __init__(
        self,
        default_mastery: float = 0.50,
        p_guess: float = 0.20,
        p_slip: float = 0.10,
        p_transit: float = 0.10,
    ):

        self.default_mastery = default_mastery

        self.p_guess = p_guess
        self.p_slip = p_slip
        self.p_transit = p_transit

        self.mastery = {}

    def get_mastery(
        self,
        concept: str
    ) -> float:

        return round(
            self.mastery.get(
                concept,
                self.default_mastery
            ),
            3
        )

    def update(
        self,
        concept: str,
        is_correct: bool
    ) -> float:

        p_know = self.get_mastery(
            concept
        )

        if is_correct:

            numerator = (
                p_know *
                (1 - self.p_slip)
            )

            denominator = (
                numerator +
                (1 - p_know) *
                self.p_guess
            )

        else:

            numerator = (
                p_know *
                self.p_slip
            )

            denominator = (
                numerator +
                (1 - p_know) *
                (1 - self.p_guess)
            )

        if denominator == 0:

            posterior = p_know

        else:

            posterior = (
                numerator /
                denominator
            )

        # Learning transition.
        updated = (
            posterior +
            (1 - posterior) *
            self.p_transit
        )

        updated = max(
            0.0,
            min(1.0, updated)
        )

        self.mastery[concept] = updated

        return round(
            updated,
            3
        )

    def update_mastery(
        self,
        is_correct: bool,
        concept: str = "current"
    ) -> float:

        return self.update(
            concept,
            is_correct
        )