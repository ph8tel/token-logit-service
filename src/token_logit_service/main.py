import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from token_logit_service.api.routes import router
from token_logit_service.config import Settings, get_settings
from token_logit_service.scoring.api_backend import ApiBackend
from token_logit_service.scoring.base import ScoreBackend

logger = logging.getLogger("token_logit_service")


def _build_backend(settings: Settings) -> ScoreBackend:
    if settings.inference_backend == "api":
        if not settings.groq_api_key:
            raise RuntimeError("groq_api_key must be set when inference_backend='api'")
        return ApiBackend(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
            model=settings.groq_model,
            top_logprobs=settings.top_logprobs,
            timeout_s=settings.request_timeout_s,
        )

    # Imported lazily: the local backend pulls in torch/transformers (optional extra).
    from token_logit_service.scoring.local_backend import LocalHFBackend

    return LocalHFBackend(
        model_id=settings.local_model_id,
        max_concurrent_inference=settings.max_concurrent_inference,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.backend = _build_backend(settings)
    yield


app = FastAPI(title="Token Logit Service", lifespan=lifespan)
app.include_router(router)
