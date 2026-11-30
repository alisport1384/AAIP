# AAIP v1.0.0 — Hugging Face Spaces (Docker SDK) & Production Cloud Dockerfile
# Follows 2026 HF Spaces UID 1000 non-root + port 7860 + proxy-headers + Python-native HEALTHCHECK.

FROM python:3.11-slim

# Create UID 1000 non-root user matching Hugging Face Spaces runtime
RUN useradd -m -u 1000 user

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PYTHONPATH=/home/user/app/src \
    HOST=0.0.0.0 \
    PORT=7860 \
    AAIP_DATA_DIR=/home/user/aaip_data \
    AAIP_PRELOAD_DOCS=/home/user/app/docs \
    AAIP_BACKEND=auto \
    AAIP_DISCOVERY_DRY_RUN=true

WORKDIR /home/user/app

# Install lightweight online web-app dependencies first for optimal Docker layer caching
COPY --chown=user requirements-app.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-app.txt

# Copy AAIP source, Persian docs, frozen Phase 0 contracts & Golden-250 benchmark
COPY --chown=user src ./src
COPY --chown=user docs ./docs
COPY --chown=user configs ./configs
COPY --chown=user eval ./eval
COPY --chown=user pyproject.toml ./

RUN mkdir -p /home/user/aaip_data && chown -R user:user /home/user/aaip_data

USER user

EXPOSE 7860

# Python-native healthcheck (zero curl dependency in slim image)
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; p = os.getenv('PORT', '7860'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=4)"]

CMD ["sh", "-c", "uvicorn aaip.app.server:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*'"]
