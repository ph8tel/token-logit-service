from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    inference_backend: Literal["local", "api"] = "api"

    # Generic OpenAI-compatible API backend (defaults target Groq).
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "llama-3.1-8b-instant"
    top_logprobs: int = 5

    # In-process HF transformers backend.
    local_model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    max_concurrent_inference: int = 1

    # Shared.
    max_message_length: int = 4000
    request_timeout_s: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
