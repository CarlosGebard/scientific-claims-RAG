FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev --no-install-project

COPY config ./config
COPY src ./src

EXPOSE 8080

CMD ["uv", "run", "--no-sync", "python", "-c", "from src.cli import main; raise SystemExit(main())", "--config", "config/docker.yaml", "serve", "evidence", "--host", "0.0.0.0", "--port", "8080"]
