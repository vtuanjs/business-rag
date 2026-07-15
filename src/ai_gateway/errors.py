class GatewayError(Exception):
    """Base error for the AI gateway."""


class AllProvidersFailedError(GatewayError):
    """Every model in the fallback chain failed or was skipped.

    Carries the per-model failure reasons so callers (and logs) can see
    exactly why each candidate was unusable.
    """

    def __init__(self, attempts: dict[str, str]):
        self.attempts = attempts
        detail = "; ".join(f"{model}: {reason}" for model, reason in attempts.items())
        super().__init__(f"All models in the chain failed — {detail}")
