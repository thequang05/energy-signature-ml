#!/bin/sh
# Run every test in the same images as the pipeline, against a temporary database.
set -eu
cd "$(dirname "$0")/.."
test_compose() { docker compose -f compose.test.yaml "$@"; }
logs=$(mktemp -d)
trap 'test_compose down --volumes --remove-orphans >/dev/null 2>&1; rm -rf "$logs"' EXIT
sh -n scripts/start_pipeline.sh
sh -n scripts/deploy.sh
# Placeholder secrets are enough to validate the main file.
POSTGRES_PASSWORD=x LOAD_DB_PASSWORD=x AIRFLOW_DB_PASSWORD=x AIRFLOW_JWT_SECRET=x AIRFLOW_API_SECRET=x \
    MLFLOW_DB_PASSWORD=x docker compose -f compose.yaml config --quiet
test_compose build --quiet
test_compose up -d --wait db
for suite in pipeline trainer dashboard; do
    ( test_compose run --rm --no-deps -T "$suite" >"$logs/$suite" 2>&1 && touch "$logs/$suite.ok" || true ) &
done
wait
failed=0
for suite in pipeline trainer dashboard; do
    if [ -f "$logs/$suite.ok" ]; then
        echo "PASS $suite: $(grep -E '^Ran ' "$logs/$suite") $(grep -oE 'skipped=[0-9]+' "$logs/$suite" || true)"
    else
        echo "FAIL $suite"
        tail -n 80 "$logs/$suite"
        failed=1
    fi
done
exit $failed
