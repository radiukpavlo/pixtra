# syntax=docker/dockerfile:1
# CXR-TRANS-AUDIT execution image (docs/EXECUTION_ENVIRONMENT_SPEC.md 3.0.0; Decision D18; ADR-0003).
# Before M0, pin both defaults as name:tag@sha256:<digest> using:
#   docker buildx imagetools inspect ubuntu:24.04
#   docker buildx imagetools inspect ghcr.io/astral-sh/uv:0.12.18
ARG UBUNTU_IMAGE=ubuntu:24.04@sha256:008173c23f95b170204355c12626cb5a965d779a7e1283b09e9cffbb1bf33ca3
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc

FROM ${UV_IMAGE} AS uv

FROM ${UBUNTU_IMAGE} AS base
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    TZ=Etc/UTC \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/cache/uv \
    TORCH_HOME=/cache/torch \
    PYTHONPATH=/workspace/src
ENV PATH=/opt/venv/bin:$PATH
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl wget aria2 git git-lfs p7zip-full unzip pigz pv jq rsync time poppler-utils \
 && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
RUN uv python install 3.12 \
 && git config --system --add safe.directory /workspace \
 && git config --system core.autocrlf false
WORKDIR /workspace

FROM base AS env
COPY pyproject.toml uv.lock .python-version /opt/project/
RUN --mount=type=cache,target=/cache/uv \
    cd /opt/project && uv sync --locked --no-install-project
