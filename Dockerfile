# Multi-stage: build the React app, then serve it from FastAPI. One container, one port.
#   docker build -t triagekit .
#   docker run -p 8000:8000 --env-file .env triagekit
# Free hosts set $PORT (HF Spaces Docker: 7860, Render: injected); default 8000.

# --- 1. frontend ---
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --include=dev --no-fund --no-audit
COPY frontend/ ./
RUN npm run build

# --- 2. app ---
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    PORT=8000
WORKDIR /app

# Dependencies first (cached unless pyproject.toml changes): stub packages let the editable
# install resolve; the real source is copied over them below.
COPY pyproject.toml README.md ./
RUN mkdir -p app eval scripts && touch app/__init__.py eval/__init__.py scripts/__init__.py \
    && pip install -e .

# Bake the embedding model into the image: no download on cold start.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY app/ app/
COPY eval/ eval/
COPY scripts/ scripts/
COPY workspaces/ workspaces/

# Build the KB index and the seeded demo tickets into the image (data/triagekit.sqlite + the
# embedding cache), so a free host with 0.1 CPU and an ephemeral disk never embeds at startup
# (seeding there took ~110 s). Remote help centers are crawled here (robots.txt honoured); the
# snapshot stays out of git (copyright) but lives in the image. A failed crawl fails the
# build, and Render keeps the previous deploy live. Skip with --build-arg CRAWL_WORKSPACES=""
ARG CRAWL_WORKSPACES="vendor_zendesk"
ARG INDEX_WORKSPACES="demo_generic"
RUN for ws in $CRAWL_WORKSPACES; do python -m scripts.crawl_kb --workspace "$ws" || exit 1; done \
    && for ws in $INDEX_WORKSPACES; do python -m scripts.ingest_kb --workspace "$ws" || exit 1; done \
    && python -m scripts.seed_demo load

COPY --from=frontend /frontend/dist frontend/dist

RUN useradd --create-home --uid 1000 triagekit \
    && mkdir -p data .cache \
    && chown -R triagekit:triagekit /app/data /app/.cache
USER triagekit

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health', timeout=4)"

# The image already holds the seeded DB; `load` re-seeds only an empty data volume, then serve.
CMD ["sh", "-c", "python -m scripts.seed_demo load && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
