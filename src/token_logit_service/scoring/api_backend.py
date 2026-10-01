import math

from openai import APIError, APIStatusError, APITimeoutError, OpenAI

from token_logit_service.prompts import SCALE_STRINGS, SCALE_VALUES, build_messages
from token_logit_service.scoring.base import ScoreBackend, ScoreResult


class ApiBackendError(RuntimeError):
    """Raised when the upstream OpenAI-compatible API call fails or returns unusable data."""


class ApiBackend(ScoreBackend):
    """Generic OpenAI-compatible chat-completions backend (defaults target Groq)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        top_logprobs: int,
        timeout_s: float,
    ) -> None:
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s)
        self._model = model
        self._top_logprobs = top_logprobs

    async def score(self, message: str) -> ScoreResult:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=build_messages(message),
                max_tokens=1,
                temperature=0.0,
                logprobs=True,
                top_logprobs=self._top_logprobs,
            )
        except (APIError, APIStatusError, APITimeoutError) as exc:
            raise ApiBackendError(f"Upstream API call failed: {exc}") from exc

        content = response.choices[0].logprobs.content
        if not content:
            raise ApiBackendError("Upstream response contained no logprob data")

        # Whitespace-variant tokens (e.g. "1" vs " 1") must have their probability mass
        # summed rather than overwritten when collapsed to the same digit.
        digit_probabilities: dict[str, float] = dict.fromkeys(SCALE_STRINGS, 0.0)
        for candidate in content[0].top_logprobs:
            stripped = candidate.token.strip()
            if stripped in digit_probabilities:
                digit_probabilities[stripped] += math.exp(candidate.logprob)

        total = sum(digit_probabilities.values())
        if total <= 0.0:
            raise ApiBackendError(
                "None of the scale digits '1'-'5' appeared in the top_logprobs response"
            )

        probabilities = [digit_probabilities[s] / total for s in SCALE_STRINGS]
        expected_value = sum(v * p for v, p in zip(SCALE_VALUES, probabilities))
        normalized_score = (expected_value - 1.0) / 4.0

        return ScoreResult(
            score=normalized_score,
            raw_expected_value=expected_value,
            backend="api",
            model=self._model,
        )
