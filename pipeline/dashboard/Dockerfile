# Pinned: the tag moves, which would silently rebuild the image on a new Python.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
ENV PIP_DEFAULT_TIMEOUT=240 PIP_RETRIES=8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN --mount=type=cache,target=/root/.cache/pip pip install fastapi==0.169.1 uvicorn==0.58.0 'psycopg2-binary>=2.9,<3' 'httpx<1'
WORKDIR /app
USER 50000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
