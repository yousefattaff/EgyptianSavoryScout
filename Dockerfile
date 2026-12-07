FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
# Lightweight ranker + FastAPI runtime by default.
# For GPU/local-weights hosts, append `--extra local-llm` to uv sync.
RUN uv sync --frozen --no-dev

COPY config.py api.py ./
COPY src ./src
COPY etl ./etl
COPY data/restaurants/restaurants.json.gz ./data/restaurants/restaurants.json.gz

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uv", "run", "--no-sync", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
