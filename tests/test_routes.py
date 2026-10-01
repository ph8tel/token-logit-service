import pytest
from fastapi.testclient import TestClient

from token_logit_service.main import app
from token_logit_service.scoring.base import ScoreResult


class _FakeBackend:
    async def score(self, message: str) -> ScoreResult:
        return ScoreResult(score=0.5, raw_expected_value=3.0, backend="fake", model="fake-model")


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        # Real lifespan builds an ApiBackend with the dummy test key; swap in a fake
        # backend so tests never make a real network call.
        app.state.backend = _FakeBackend()
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready(client):
    response = client.get("/ready")
    assert response.status_code == 200


def test_score(client):
    response = client.post("/v1/score", json={"message": "hello"})
    assert response.status_code == 200
    body = response.json()
    assert body["score"] == 0.5
    assert body["backend"] == "fake"


def test_score_rejects_too_long_message(client):
    app.state.settings.max_message_length = 5
    response = client.post("/v1/score", json={"message": "hello world"})
    assert response.status_code == 422


def test_score_rejects_empty_message(client):
    response = client.post("/v1/score", json={"message": ""})
    assert response.status_code == 422
