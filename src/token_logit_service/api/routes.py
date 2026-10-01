import logging

from fastapi import APIRouter, HTTPException, Request

from token_logit_service.schemas import ScoreRequest, ScoreResponse
from token_logit_service.scoring.api_backend import ApiBackendError

logger = logging.getLogger("token_logit_service")
router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request) -> dict[str, str]:
    if getattr(request.app.state, "backend", None) is None:
        raise HTTPException(status_code=503, detail="backend not initialized")
    return {"status": "ready"}


@router.post("/v1/score", response_model=ScoreResponse)
async def score(payload: ScoreRequest, request: Request) -> ScoreResponse:
    settings = request.app.state.settings
    if len(payload.message) > settings.max_message_length:
        raise HTTPException(status_code=422, detail="message exceeds maximum allowed length")

    try:
        result = await request.app.state.backend.score(payload.message)
    except ApiBackendError:
        logger.exception("Upstream scoring backend failed")
        raise HTTPException(status_code=502, detail="upstream scoring backend failed")
    except Exception:
        logger.exception("Unexpected error while scoring message")
        raise HTTPException(status_code=500, detail="internal error")

    return ScoreResponse(
        score=result.score,
        raw_expected_value=result.raw_expected_value,
        backend=result.backend,
        model=result.model,
    )
