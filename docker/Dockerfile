# GPU Stylograph inference image (CUDA 12.1 wheels).

FROM python:3.11-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu121
ARG TORCH_VERSION=2.2.2
ARG TORCHVISION_VERSION=0.17.2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "numpy>=1.26,<2"

RUN pip install --no-cache-dir \
        torch==${TORCH_VERSION} \
        torchvision==${TORCHVISION_VERSION} \
        --index-url ${TORCH_INDEX}

RUN python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

COPY docker/requirements-docker.txt /tmp/requirements-docker.txt
RUN pip install --no-cache-dir -r /tmp/requirements-docker.txt

ENTRYPOINT ["bash", "docker/entrypoint.sh"]
