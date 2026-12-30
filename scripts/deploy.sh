#!/bin/sh
# Apply the current code only if every test passes. Services keep Python code in memory, so restart them.
set -eu
cd "$(dirname "$0")/.."
./scripts/run_tests.sh
if [ "$(docker compose ps -q trainer)" ] &&
   docker compose exec -T trainer python -c "import json,sys; from urllib.request import urlopen; sys.exit(not json.load(urlopen('http://127.0.0.1:8092/health', timeout=5))['busy'])"; then
    echo "Training is running. Deploy again when it has finished."
    exit 1
fi
docker compose restart trainer dashboard replay-api 2>/dev/null || true
./scripts/start_pipeline.sh
docker compose exec -T scheduler python -c "from monitor import check; print('Health:', check())"
