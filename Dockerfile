ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ARG INSTALL_TORCH_CUDA="0"
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
ARG TORCH_PACKAGES="torch==2.8.0 torchaudio==2.8.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    VIENEU_MODEL_DIR=/models \
    VIENEU_SAMPLE_RATE=48000 \
    HF_HOME=/models \
    HUGGINGFACE_HUB_CACHE=/models/hub \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        libgomp1 \
        libsndfile1 \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python3 -m venv "$VIRTUAL_ENV" \
    && pip install --upgrade pip \
    && if [ "$INSTALL_TORCH_CUDA" = "1" ]; then \
         pip install --no-cache-dir $TORCH_PACKAGES --index-url "$TORCH_INDEX_URL"; \
       fi \
    && pip install --no-cache-dir -r requirements.txt

COPY app.py voices.json ./
COPY static ./static

EXPOSE 8004

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python3 -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8004\")}/health', timeout=4)"

CMD ["sh", "-c", "exec python3 -m uvicorn app:app --host 0.0.0.0 --port ${PORT:-8004} --limit-concurrency ${UVICORN_LIMIT_CONCURRENCY:-64} --timeout-keep-alive ${UVICORN_KEEPALIVE:-15} --backlog ${UVICORN_BACKLOG:-128}"]
