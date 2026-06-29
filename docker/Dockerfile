FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates git git-lfs \
    build-essential libgl1 libglib2.0-0 && \
    git lfs install && \
    rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /workspace/flashdrive

# Install dependencies first (cache-friendly)
COPY pyproject.toml uv.lock ./
RUN uv venv --python 3.12 && uv sync --frozen --no-install-project

# Copy source and install project. paroquant (the rotation CUDA kernel, JIT-built on
# first use) is a locked dep installed by uv sync; only flash-attn stays out-of-band
# (it needs --no-build-isolation).
COPY . .
RUN uv sync --frozen && \
    uv pip install flash-attn --no-build-isolation

ENV PATH="/workspace/flashdrive/.venv/bin:$PATH"
ENV VIRTUAL_ENV="/workspace/flashdrive/.venv"

ENTRYPOINT ["python"]
CMD ["scripts/infer.py", "--version", "v1p5"]
