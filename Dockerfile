# ─────────────────────────────────────────────────────────────────────────────
# JalDrishti — Multi-Stage Production Dockerfile
# ─────────────────────────────────────────────────────────────────────────────
# Works out-of-the-box on:
#   • Render (render.yaml Blueprint, injects $PORT automatically)
#   • Railway / Fly.io / Google Cloud Run (injects $PORT automatically)
#   • Local Docker / Docker Compose (PORT=5500)
#   • Hugging Face Spaces (Docker SDK, PORT=7860)
#
# Build:  docker build -t jaldrishti .
# Run:    docker run -p 5500:5500 -e PORT=5500 jaldrishti
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Python virtualenv builder (CPU-only PyTorch wheels) ─────────────
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv ${VIRTUAL_ENV}
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

WORKDIR /build
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch torchvision && \
    pip install --no-cache-dir -r requirements.txt

# ── Stage 2: Lean runtime image ──────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    TORCH_HOME=/app/.cache/torch \
    YOLO_CONFIG_DIR=/app/.cache/ultralytics \
    HF_HOME=/app/.cache/huggingface \
    HOST=0.0.0.0 \
    PORT=7860 \
    JALDRISHTI_PROFILE=cloud \
    LAZY_LOAD_MODELS=true

# Minimal runtime shared libraries + ffmpeg for H.264 video streaming + curl for healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libgomp1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy prebuilt virtualenv from builder
COPY --from=builder /opt/venv /opt/venv

# Optional build-time MiDaS cache (false by default to keep cloud images lean)
ARG PRELOAD_MIDAS=false
RUN if [ "$PRELOAD_MIDAS" = "true" ]; then \
      python -c "import torch, torch.hub; \
      torch.jit.script = getattr(torch.jit, 'script', lambda fn, *a, **kw: fn); \
      torch.hub._check_repo_is_trusted = lambda *a, **kw: True; \
      torch.hub.load('intel-isl/MiDaS', 'MiDaS_small', pretrained=True, trust_repo=True); \
      torch.hub.load('intel-isl/MiDaS', 'transforms', trust_repo=True); \
      print('MiDaS cached')"; \
    fi

# Copy application source (heavy weights excluded via .dockerignore; fetched via MODEL_URL / HF cache)
COPY . .

# Ensure writable runtime directories (supports non-root container UIDs)
RUN mkdir -p outputs/gallery outputs/checkpoints outputs/results outputs/logs outputs/videos \
        /app/.cache/torch /app/.cache/ultralytics /app/.cache/huggingface && \
    chmod -R 777 outputs /app/.cache

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/health || exit 1

# Production WSGI server: 1 worker + 4 threads avoids duplicating model RAM; 300s timeout supports video SSE
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 300 --graceful-timeout 30 --keep-alive 75 --access-logfile - wsgi:app"]
