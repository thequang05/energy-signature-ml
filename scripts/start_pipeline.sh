#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python3 scripts/prepare_replay.py
mkdir -p output/gloelecload/biweekly
umask 077
touch .env
for key in POSTGRES_PASSWORD LOAD_DB_PASSWORD AIRFLOW_DB_PASSWORD AIRFLOW_JWT_SECRET AIRFLOW_API_SECRET MLFLOW_DB_PASSWORD
do
    if ! grep -q "^${key}=" .env; then
        printf '\n%s=%s\n' "$key" "$(openssl rand -hex 32)" >> .env
    fi
done
docker compose up --build -d --wait --wait-timeout 300
docker compose exec -T scheduler python -m replay_load
docker compose exec -T scheduler python -m run_training
