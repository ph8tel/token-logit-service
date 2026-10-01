from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ScoreResult:
    score: float
    raw_expected_value: float
    backend: str
    model: str


class ScoreBackend(ABC):
    @abstractmethod
    async def score(self, message: str) -> ScoreResult: ...
