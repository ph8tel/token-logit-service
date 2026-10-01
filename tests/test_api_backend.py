import math
from types import SimpleNamespace

import pytest

from token_logit_service.scoring.api_backend import ApiBackend, ApiBackendError


def _make_logprob_content(tokens_and_logprobs):
    top_logprobs = [
        SimpleNamespace(token=token, logprob=logprob) for token, logprob in tokens_and_logprobs
    ]
    return [SimpleNamespace(top_logprobs=top_logprobs)]


class _FakeCompletions:
    def __init__(self, content):
        self._content = content

    def create(self, **kwargs):
        logprobs = SimpleNamespace(content=self._content)
        choice = SimpleNamespace(logprobs=logprobs)
        return SimpleNamespace(choices=[choice])


class _FakeClient:
    def __init__(self, content):
        self.chat = SimpleNamespace(completions=_FakeCompletions(content))


def _make_backend(content) -> ApiBackend:
    backend = ApiBackend(
        api_key="x", base_url="http://unused", model="test-model", top_logprobs=5, timeout_s=1.0
    )
    backend._client = _FakeClient(content)
    return backend


async def test_sums_whitespace_variant_duplicate_tokens():
    # "1" and " 1" both represent digit "1" and must be summed, not overwritten.
    content = _make_logprob_content(
        [
            ("1", math.log(0.3)),
            (" 1", math.log(0.3)),
            ("5", math.log(0.4)),
        ]
    )
    backend = _make_backend(content)

    result = await backend.score("hello")

    assert result.raw_expected_value == pytest.approx(1 * 0.6 + 5 * 0.4)


async def test_raises_when_no_digits_present():
    content = _make_logprob_content([("foo", math.log(1.0))])
    backend = _make_backend(content)

    with pytest.raises(ApiBackendError):
        await backend.score("hello")


async def test_ignores_non_digit_candidates_but_normalizes_remaining():
    content = _make_logprob_content(
        [
            ("2", math.log(0.5)),
            ("not-a-digit", math.log(0.5)),
        ]
    )
    backend = _make_backend(content)

    result = await backend.score("hello")

    assert result.raw_expected_value == pytest.approx(2.0)
