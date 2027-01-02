# The screens are built with Node, then served by Python. No Node runs in the final image.
FROM node:24-slim AS screens
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

FROM python:3.12-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/models/hf ADRIAN_MODELS_DIR=/models/trained ADRIAN_DATA_DIR=/data \
    ADRIAN_HOST=0.0.0.0
# postgresql-client: backups. Its version, 17, must match the database in compose.yaml.
# libgomp: XGBoost and scikit-learn. libgl and glib: OpenCV as RapidOCR installs it.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    postgresql-client-17 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --no-install-project
COPY src/ src/
COPY config/ config/
COPY data/demo/ data/demo/
COPY data/synthetic/ data/synthetic/
COPY models/ models/
COPY --from=screens /web/out web/out
RUN uv sync --locked --no-default-groups \
    && useradd --create-home adrian && mkdir -p /models /data && chown adrian /models /data
USER adrian
EXPOSE 8000
CMD ["python", "-m", "adrian", "web"]
