# ============================================================
# Dockerfile — Clinical Differential Diagnosis Server
# CUDA 12.1 + PyTorch + FastAPI + Gradio
# ============================================================

# ── Stage 1: Builder ─────────────────────────────────────────
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3-pip \
    git \
    curl \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

WORKDIR /build

COPY requirements.txt .

RUN pip install --no-cache-dir --timeout=300 --upgrade pip && \
    pip install --no-cache-dir --timeout=300 \
        torch==2.3.0+cu121 \
        torchvision==0.18.0+cu121 \
        --index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir --timeout=300 -r requirements.txt

# ── Stage 2: Runtime ─────────────────────────────────────────
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3-pip \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser

COPY --from=builder /usr/local/lib/python3.11/dist-packages /usr/local/lib/python3.11/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app

COPY --chown=appuser:appuser . .

RUN mkdir -p /app/logs /app/results /app/data/knowledge_base/faiss_index && \
    chown -R appuser:appuser /app/logs /app/results /app/data

USER appuser

ENV PYTHONPATH=/app
ENV API_HOST=0.0.0.0
ENV API_PORT=8000
ENV LOG_LEVEL=info
ENV REDIS_URL=redis://redis:6379

EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--log-level", "info"]
