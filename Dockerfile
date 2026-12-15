# syntax=docker/dockerfile:1.4

########################
# Builder Stage
########################
FROM python:3.12-slim AS builder

ENV LC_ALL=C.UTF-8 LANG=C.UTF-8
WORKDIR /app

ENV PIP_NO_CACHE_DIR=1
ENV PIP_DEFAULT_TIMEOUT=120

COPY requirements.lock /app/requirements.lock

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r /app/requirements.lock

########################
# Frontend Builder Stage
########################
FROM node:22-slim AS frontend-builder

WORKDIR /app/frontend-levasion

COPY frontend-levasion/package.json frontend-levasion/package-lock.json ./
RUN npm ci --include=dev --no-audit --no-fund

COPY frontend-levasion/ ./
RUN npm run build

########################
# Runtime Stage
########################
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV LC_ALL=C.UTF-8 LANG=C.UTF-8

WORKDIR /app

# Runtime deps only
RUN apt-get -o Acquire::ForceIPv4=true update && \
    apt-get -o Acquire::ForceIPv4=true install -y --no-install-recommends \
    curl ca-certificates \
    && apt-get -o Acquire::ForceIPv4=true upgrade -y \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r app && useradd -r -g app app \
 && mkdir -p /app && chown app:app /app

# Copy installed python packages
COPY --from=builder /usr/local /usr/local

# The base image can leave an older setuptools metadata copy behind the builder layer.
RUN find /usr/local/lib/python3.12/site-packages -maxdepth 1 -name 'setuptools-*.dist-info' -exec rm -rf {} + \
    && python -m pip install --no-cache-dir --upgrade --force-reinstall "setuptools>=78.1.1" \
    && rm -rf /usr/local/lib/python3.12/site-packages/pip \
              /usr/local/lib/python3.12/site-packages/pip-*.dist-info \
              /usr/local/bin/pip \
              /usr/local/bin/pip3 \
              /usr/local/bin/pip3.12

# Copy application
COPY --chown=app:app . /app

# Copy the production UI artifact built from the same npm lock
COPY --from=frontend-builder --chown=app:app /app/frontend-levasion/dist /app/frontend-levasion/dist

USER app

EXPOSE 8000

ENV PORT=8000
ENV LOG_LEVEL=info

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health/live" || exit 1

CMD exec uvicorn api.app:app \
  --host 0.0.0.0 \
  --port ${PORT} \
  --workers 1 \
  --log-level ${LOG_LEVEL}
