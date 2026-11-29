# AAIP Phase 6 — Hugging Face Spaces (Docker SDK) & 100%-Online Cloud Dockerfile
# Follows HF Spaces UID 1000 non-root + port 7860 + proxy-headers best practices.

FROM python:3.11-slim

# Create UID 1000 non-root user matching Hugging Face Spaces runtime
RUN useradd -m -u 1000 user

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PYTHONPATH=/home/user/app/src \
    HOST=0.0.0.0 \
    PORT=7860 \
    AAIP_DATA_DIR=/home/user/aaip_data \
    AAIP_PRELOAD_DOCS=/home/user/app/docs \
    AAIP_BACKEND=auto

WORKDIR /home/user/app

# Install lightweight online web-app dependencies first for layer caching
COPY --chown=user requirements-app.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-app.txt

# Copy AAIP source & Persian docs
COPY --chown=user src ./src
COPY --chown=user docs ./docs
COPY --chown=user pyproject.toml ./

RUN mkdir -p /home/user/aaip_data && chown -R user:user /home/user/aaip_data

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn aaip.app.server:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*'"]
