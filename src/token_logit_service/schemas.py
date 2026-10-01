from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10_000)


class ScoreResponse(BaseModel):
    score: float
    raw_expected_value: float
    backend: str
    model: str
