import os

# Must be set before token_logit_service.config.get_settings() is first called so lifespan
# startup can construct an ApiBackend (no network call happens at construction time).
os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("INFERENCE_BACKEND", "api")
