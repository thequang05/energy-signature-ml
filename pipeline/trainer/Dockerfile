# Pinned: the tag moves, which would silently rebuild the image on a new Python.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS base
ENV PIP_DEFAULT_TIMEOUT=240 PIP_RETRIES=8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN --mount=type=cache,target=/root/.cache/pip pip install --upgrade 'pip>=25.2'

FROM base AS torch_wheels
RUN --mount=type=cache,target=/root/.cache/pip pip download --resume-retries 8 --dest /wheels --index-url https://download.pytorch.org/whl/cpu torch==2.8.0

FROM base AS ml_wheels
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip download --resume-retries 8 --dest /wheels -r requirements.txt

FROM base
COPY requirements.txt .
RUN --mount=from=torch_wheels,source=/wheels,target=/torch_wheels \
    --mount=from=ml_wheels,source=/wheels,target=/ml_wheels \
    pip install --no-index --find-links /torch_wheels --find-links /ml_wheels torch==2.8.0 -r requirements.txt
CMD ["python", "service.py"]
