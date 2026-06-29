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

# Copy source and install project. flash-attn and paroquant (the rotation CUDA
# kernel, JIT-built on first use) are installed out-of-band, alongside the other
# build-heavy GPU deps that aren't carried in the lock.
COPY . .
RUN uv sync --frozen && \
    uv pip install flash-attn --no-build-isolation && \
    uv pip install paroquant==0.1.15

ENV PATH="/workspace/flashdrive/.venv/bin:$PATH"
ENV VIRTUAL_ENV="/workspace/flashdrive/.venv"

ENTRYPOINT ["python"]
CMD ["scripts/flashdrive_inference_v1p5.py"]
