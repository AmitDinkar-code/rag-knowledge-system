# syntax=docker/dockerfile:1
#
# CPU-only image. The reference measurements in this repository were taken on
# Apple Silicon with the MPS backend, which is not available inside Linux
# containers, so latency in this image will be substantially worse than the
# figures in LATENCY_RESULTS.csv. That is stated here rather than left for
# someone to discover: the container is for portability and deployment shape,
# not for reproducing the benchmark numbers.
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    TOKENIZERS_PARALLELISM=false \
    RAGKB_LOG_LEVEL=INFO

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Dependencies first so application edits do not invalidate the wheel layer.
COPY requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.* \
 && pip install -r requirements.txt

COPY pyproject.toml ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY eval/ ./eval/
RUN pip install --no-deps -e .

# Run as a non-root user; the model cache and index must be writable by it.
RUN useradd --create-home --uid 10001 ragkb \
 && mkdir -p /models /app/data \
 && chown -R ragkb:ragkb /models /app
USER ragkb

EXPOSE 8000

# Readiness, not liveness: the process answers /health long before the models
# are warm, and routing traffic during warmup would produce misleading latency.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
  CMD curl -fsS http://127.0.0.1:8000/health | grep -q '"ready":true' || exit 1

CMD ["uvicorn", "ragkb.api:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--timeout-keep-alive", "65"]
