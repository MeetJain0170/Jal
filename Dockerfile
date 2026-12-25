# ─────────────────────────────────────────────────────────────────────────────
# JalDrishti — Production Dockerfile
# ─────────────────────────────────────────────────────────────────────────────
# Works out-of-the-box on:
#   • Local Docker / Docker Compose (PORT=5500)
#   • Hugging Face Spaces (Docker SDK, PORT=7860 — free 16GB RAM!)
#   • Render / Railway / Fly.io / Google Cloud Run (injects $PORT automatically)
#
# Build:  docker build -t jaldrishti .
# Run:    docker run -p 5500:5500 jaldrishti
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

WORKDIR /app

# ─── Environment ─────────────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/app/.cache/torch \
    YOLO_CONFIG_DIR=/app/.cache/ultralytics \
    HF_HOME=/app/.cache/huggingface \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    JALDRISHTI_PROFILE=lite

# ─── System dependencies ──────────────────────────────────────────────────────
# libgl1 (replaces deprecated libgl1-mesa-glx on Debian Bookworm+)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libgomp1 \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ─── Python dependencies (CPU PyTorch wheels keep image lean & fast) ──────────
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch torchvision && \
    pip install --no-cache-dir -r requirements.txt

# ─── Optional: pre-cache MiDaS + EfficientNet-Lite3 weights at build time ───
ARG PRELOAD_MIDAS=true
RUN if [ "$PRELOAD_MIDAS" = "true" ]; then \
      python -c "import torch, torch.hub; \
      torch.jit.script = getattr(torch.jit, 'script', lambda fn, *a, **kw: fn); \
      torch.hub._check_repo_is_trusted = lambda *a, **kw: True; \
      torch.hub.load('intel-isl/MiDaS', 'MiDaS_small', pretrained=True, trust_repo=True); \
      torch.hub.load('intel-isl/MiDaS', 'transforms', trust_repo=True); \
      print('MiDaS cached')"; \
    fi

# ─── Application code ─────────────────────────────────────────────────────────
COPY . .

# Ensure writable runtime directories (supports non-root HF Spaces user 1000)
RUN mkdir -p outputs/gallery outputs/checkpoints outputs/results outputs/logs outputs/videos /app/.cache/torch /app/.cache/ultralytics /app/.cache/huggingface && \
    chmod -R 777 outputs /app/.cache

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/health || exit 1

# Production WSGI server (single worker + threads avoids duplicating model RAM)
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 180 --access-logfile - wsgi:app"]
