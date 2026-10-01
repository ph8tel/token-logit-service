import asyncio

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from token_logit_service.prompts import SCALE_STRINGS, SCALE_VALUES, build_messages
from token_logit_service.scoring.base import ScoreBackend, ScoreResult


class LocalHFBackend(ScoreBackend):
    """In-process HF transformers backend. Heavy deps (torch/transformers) are optional extras."""

    def __init__(self, model_id: str, max_concurrent_inference: int = 1) -> None:
        self._model_id = model_id
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._target_token_ids = self._resolve_scale_token_ids()
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        self._model.eval()
        self._semaphore = asyncio.Semaphore(max_concurrent_inference)

    def _resolve_scale_token_ids(self) -> list[int]:
        token_ids = []
        for scale_string in SCALE_STRINGS:
            encoded = self._tokenizer.encode(scale_string, add_special_tokens=False)
            if len(encoded) != 1:
                raise RuntimeError(
                    f"Tokenizer for '{self._model_id}' encodes scale value '{scale_string}' as "
                    f"{len(encoded)} tokens ({encoded}); expected exactly 1. "
                    "Choose a different model or scale representation."
                )
            token_ids.append(encoded[0])
        return token_ids

    async def score(self, message: str) -> ScoreResult:
        async with self._semaphore:
            return await asyncio.to_thread(self._score_sync, message)

    def _score_sync(self, message: str) -> ScoreResult:
        prompt = self._tokenizer.apply_chat_template(
            build_messages(message), tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        with torch.inference_mode():
            next_token_logits = self._model(**inputs).logits[0, -1, :]

        candidate_logits = next_token_logits[self._target_token_ids]
        probabilities = torch.softmax(candidate_logits, dim=-1)
        scale_values = torch.tensor(SCALE_VALUES, device=candidate_logits.device)
        expected_value = torch.sum(probabilities * scale_values).item()
        normalized_score = (expected_value - 1.0) / 4.0

        return ScoreResult(
            score=normalized_score,
            raw_expected_value=expected_value,
            backend="local",
            model=self._model_id,
        )
