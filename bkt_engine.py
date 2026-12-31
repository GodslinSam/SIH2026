"""Concept-specific Bayesian knowledge tracing with a practice evidence gate."""

import math


class BKTEngine:
    """Track estimated mastery and distinct practice prompts for each concept.

    Defaults are conservative prototype assumptions, not fitted to learners.
    Practice readiness is a separate policy from the BKT probability.
    """

    def __init__(
        self,
        default_mastery: float = 0.50,
        p_guess: float = 0.35,
        p_slip: float = 0.15,
        p_transit: float = 0.05,
        min_correct_practice: int = 3,
    ):
        for name, value in {
            "default_mastery": default_mastery, "p_guess": p_guess,
            "p_slip": p_slip, "p_transit": p_transit,
        }.items():
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if type(min_correct_practice) is not int or min_correct_practice < 1:
            raise ValueError("min_correct_practice must be a positive integer")
        self.default_mastery = default_mastery
        self.p_guess = p_guess
        self.p_slip = p_slip
        self.p_transit = p_transit
        self.min_correct_practice = min_correct_practice
        self.mastery = {}
        self._practice_observations = {}
        self._correct_practice = {}

    @staticmethod
    def _key(text: str) -> str:
        return " ".join(text.casefold().split())

    def get_mastery(self, concept: str) -> float:
        return round(self.mastery.get(self._key(concept), self.default_mastery), 3)

    def update(self, concept: str, is_correct: bool) -> float:
        key = self._key(concept)
        # Keep full precision between observations; round only for display.
        prior = self.mastery.get(key, self.default_mastery)
        known_likelihood = (1 - self.p_slip) if is_correct else self.p_slip
        unknown_likelihood = self.p_guess if is_correct else (1 - self.p_guess)
        numerator = prior * known_likelihood
        denominator = numerator + (1 - prior) * unknown_likelihood
        posterior = numerator / denominator if denominator else prior
        updated = posterior + (1 - posterior) * self.p_transit
        self.mastery[key] = max(0.0, min(1.0, updated))
        return self.get_mastery(concept)

    def observe_practice(self, concept: str, prompt: str, is_correct: bool) -> float:
        """Count each normalized practice prompt at most once.

        Exact repeat detection is not semantic deduplication. Missing prompts
        cannot provide identifiable practice evidence.
        """
        key, evidence = self._key(concept), self._key(prompt)
        if not key or not evidence:
            return self.get_mastery(concept)
        observed = self._practice_observations.setdefault(key, set())
        if evidence in observed:
            return self.get_mastery(concept)
        observed.add(evidence)
        if is_correct:
            self._correct_practice.setdefault(key, set()).add(evidence)
        return self.update(concept, is_correct)

    def correct_practice_count(self, concept: str) -> int:
        return len(self._correct_practice.get(self._key(concept), set()))

    def ready_for_checkpoint(self, concept: str, threshold: float = 0.80) -> bool:
        return (
            self.mastery.get(self._key(concept), self.default_mastery) >= threshold
            and self.correct_practice_count(concept) >= self.min_correct_practice
        )

    def update_mastery(self, is_correct: bool, concept: str = "current") -> float:
        return self.update(concept, is_correct)
