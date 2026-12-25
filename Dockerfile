# DatasetDNA: the API and the web UI in one image (Phase 11, D-077).
# No data is baked in: the crawl index, model bundle and feedback live in the
# /app/data/cache volume. With an empty volume the UI shows its empty state.

# ---- 1. build the UI
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ---- 2. the Python app
FROM python:3.12-slim
RUN pip install --no-cache-dir uv==0.11.32
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN useradd --create-home --uid 10001 app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY datasetdna/ datasetdna/
COPY benchmark/ benchmark/
COPY eval/ eval/
COPY configs/ configs/
RUN uv sync --locked --no-dev
COPY --from=web /web/dist web/dist
RUN mkdir -p data/cache && chown -R app:app data
USER app
VOLUME ["/app/data/cache"]
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"]
# 0.0.0.0 inside the container only; compose publishes the port on 127.0.0.1 (D-077).
CMD ["datasetdna", "serve", "--production", "--host", "0.0.0.0", "--port", "8000"]
