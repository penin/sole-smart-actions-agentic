# Sole Smart Actions API (demo + /api/v1) as an independent Python microservice. CPU image.
#
#   docker build -t sole-smart-actions:local .
#   docker run --rm -p 127.0.0.1:8000:8000 --env-file .env sole-smart-actions:local
#
# Not included: the private FAQ knowledge base (only knowledge_base/demo), .env / secrets, the browser frontend, and the
# speech-recognition model. Whisper runs as a SEPARATE service (asr_service/, own requirements); point ASR_SERVICE_URL
# at it or set ASR_ENABLED=false. Memory: about 1.5-2.5 GB once the Goldfish iTaukei classifier is loaded (CPU).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KERAS_BACKEND=torch \
    SMART_ACTIONS_HOST=0.0.0.0 \
    SMART_ACTIONS_PORT=8000 \
    SUPPORT_RETRIEVAL_MODE=tfidf \
    HF_HUB_OFFLINE=1

WORKDIR /app

# Exact pins; the CPU PyTorch wheel index keeps the image free of CUDA libraries.
COPY requirements.lock ./
RUN python -m pip install --no-cache-dir -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir -e . --no-deps

COPY config ./config
COPY artifacts ./artifacts
COPY data/raw ./data/raw
COPY knowledge_base ./knowledge_base
COPY demo/backend ./demo/backend

RUN useradd --create-home --uid 10001 smartactions && chown -R smartactions:smartactions /app
USER smartactions

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)" || exit 1

# uvicorn stops gracefully on SIGTERM (in-flight requests finish, then the shutdown hooks run).
CMD ["python", "demo/backend/main.py"]
