# Pinned: the tag moves, which would silently rebuild the image on a new Python.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
ENV PIP_DEFAULT_TIMEOUT=240 PIP_RETRIES=8 PYTHONUNBUFFERED=1
RUN --mount=type=cache,target=/root/.cache/pip pip install mlflow==3.19.0 'psycopg2-binary>=2.9,<3'
RUN useradd --uid 50000 --gid 0 --create-home mlflow && install -d -o 50000 -g 0 /mlartifacts
USER 50000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--workers", "1", \
     "--artifacts-destination", "/mlartifacts", \
     "--allowed-hosts", "mlflow:5000,localhost:*,127.0.0.1:*"]
