# token-logit-service

A FastAPI service that scores a message's frustration/anger level (1-5 scale) as a
continuous float, derived from the expected value over token log-probabilities rather
than a single generated token.

Two pluggable scoring backends, selected via config:
- **`api`** (default) — calls an OpenAI-compatible chat-completions endpoint (defaults to
  [Groq](https://groq.com)) with `logprobs`/`top_logprobs` enabled.
- **`local`** — runs a Hugging Face `transformers` model in-process with PyTorch.

## Requirements
- Python >= 3.10
- A Groq API key (if using the `api` backend) — https://console.groq.com

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"      # add ".[local]" too if you want the local HF backend
cp .env.example .env         # then set GROQ_API_KEY
```

## Run
```bash
uvicorn token_logit_service.main:app --reload
```

## API
- `GET /health` — liveness check.
- `GET /ready` — readiness check (backend initialized).
- `POST /v1/score` — body `{"message": "..."}`, returns `score`, `raw_expected_value`,
  `backend`, and `model`.

```bash
curl -X POST localhost:8000/v1/score \
  -H "Content-Type: application/json" \
  -d '{"message": "THIS APP KEEPS CRASHING!!"}'
```

## Configuration
See [.env.example](.env.example) for all available environment variables
(`INFERENCE_BACKEND`, `GROQ_API_KEY`, `GROQ_BASE_URL`, `GROQ_MODEL`, `TOP_LOGPROBS`,
`LOCAL_MODEL_ID`, `MAX_CONCURRENT_INFERENCE`, `MAX_MESSAGE_LENGTH`, `REQUEST_TIMEOUT_S`).

## Tests
```bash
pytest
```

## Docker
```bash
docker compose up --build
```
