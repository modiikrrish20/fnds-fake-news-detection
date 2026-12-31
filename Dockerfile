# FNDS — Hybrid Fake News Detection System (Hardened Production Container)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    HOME=/app/data \
    FNDS_DEVICE=cpu \
    FNDS_DB_PATH=/app/data/fnds.db \
    HF_HOME=/app/data/hf_cache \
    XDG_CACHE_HOME=/app/data/.cache \
    XDG_CONFIG_HOME=/app/data/.config \
    AUTO_RETRAIN_ENABLED=false \
    ENABLE_API_DOCS=false \
    MAX_WS_PAYLOAD_BYTES=65536 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# System libraries required by Pillow, lxml/trafilatura, and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libxml2 \
    libxslt1.1 \
    libjpeg62-turbo \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheel first, then runtime Python dependencies from PyPI + Playwright Chromium
COPY --chown=root:root requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r /app/requirements.txt && \
    playwright install --with-deps chromium && \
    chmod -R a+rX /ms-playwright && \
    rm -rf /var/lib/apt/lists/*

# Copy application code owned by root:root (read-only to non-root runtime user)
COPY --chown=root:root . /app

# Create non-root runtime user with write access ONLY to dedicated runtime data directories
RUN useradd --no-create-home --shell /usr/sbin/nologin fnds && \
    mkdir -p /app/uploads /app/models /app/data/hf_cache /app/data/.cache /app/data/.config && \
    chown -R fnds:fnds /app/uploads /app/models /app/data

USER fnds

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD sh -c 'curl -fsS "http://127.0.0.1:${PORT:-8000}/healthz" || exit 1'

CMD ["sh", "-c", "exec uvicorn main:app --host \"${HOST:-0.0.0.0}\" --port \"${PORT:-8000}\" --proxy-headers --ws-max-size \"${MAX_WS_PAYLOAD_BYTES:-65536}\""]
