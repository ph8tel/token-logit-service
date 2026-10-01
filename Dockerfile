FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src

ARG INSTALL_LOCAL_BACKEND=false
RUN pip install --no-cache-dir . && \
    if [ "$INSTALL_LOCAL_BACKEND" = "true" ]; then pip install --no-cache-dir ".[local]"; fi

ENV INFERENCE_BACKEND=api \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "token_logit_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
