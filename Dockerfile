# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# Paper-faithful VAE — production container
#
# Two stages:
#   1. `builder` — installs Python deps into a virtualenv (cacheable layer)
#   2. `runtime` — slim image that copies the venv + source
#
# CPU base by default. For training on GPU, build with:
#   docker build --build-arg BASE_IMAGE=nvidia/cuda:12.1.1-runtime-ubuntu22.04 -t vae-paper:gpu .
# ---------------------------------------------------------------------------
ARG BASE_IMAGE=python:3.11-slim

# ============================== builder ====================================
FROM python:3.11-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# System deps needed only at build time (compilers for any wheels w/o pure-py)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements.txt

# ============================== runtime ====================================
FROM ${BASE_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# CUDA base images (Ubuntu) ship without Python. Install python3.11 and create
# *all three* symlinks so the venv resolves AND the ENTRYPOINT (which uses
# `python`, not `python3.11`) works.
#
# Why three symlinks?
#   /usr/local/bin/python3.11  <- the venv's `bin/python` chain points here
#   /usr/local/bin/python3     <- common alias scripts use
#   /usr/local/bin/python      <- what the Dockerfile ENTRYPOINT calls
#
# The conditional only handles the apt install (no-op on python:3.11-slim).
# The symlinks always run because they are idempotent and harmless.
RUN if ! command -v python3 >/dev/null 2>&1; then \
      apt-get update \
      && apt-get install -y --no-install-recommends python3.11 python3.11-venv \
      && rm -rf /var/lib/apt/lists/*; \
    fi \
    && PYBIN="$(command -v python3.11 || command -v python3 || command -v python)" \
    && ln -sf "$PYBIN" /usr/local/bin/python3.11 \
    && ln -sf "$PYBIN" /usr/local/bin/python3      \
    && ln -sf "$PYBIN" /usr/local/bin/python

# Non-root user — never run as root in production
RUN groupadd --gid 1000 vae \
    && useradd  --uid 1000 --gid vae --shell /bin/bash --create-home vae

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=vae:vae . /app

USER vae

# Default to running the training script; override with `docker run ... <cmd>`
ENTRYPOINT ["python", "-m"]
CMD ["scripts.train", "--config", "configs/mnist.yaml"]
