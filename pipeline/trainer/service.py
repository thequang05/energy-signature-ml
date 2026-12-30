"""Internal Compose endpoint called by Airflow after the daily database sync."""
import json
import os
import shutil
import threading
import traceback
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import psycopg2

from biweekly import INITIAL, read_history, run
from models import FILES, HYBRID
from shadow import run_shadow
from store import store

LOCK = threading.Lock()
OUT = Path("/results")


def process():
    split = json.loads(Path("/data/split.json").read_text())
    first = pd.Timestamp(split["replay_start"])
    end = pd.Timestamp(split["replay_end_exclusive"])
    history = read_history(Path("/data/history.csv"), first)
    with closing(psycopg2.connect(os.environ["LOAD_DATABASE_URL"])) as db:
        db.set_session(readonly=True)
        with db.cursor() as cur:
            cur.execute("""
                SELECT timestamp_utc AT TIME ZONE 'Europe/Berlin', load_mw, valid_quarters
                FROM gloelecload.hourly_load ORDER BY timestamp_utc
            """)
            rows = cur.fetchall()
    if any(q != 4 or mw is None for _, mw, q in rows):
        raise ValueError("Incomplete hourly observations")
    replay = pd.Series([float(row[1]) for row in rows],
                       index=pd.DatetimeIndex([row[0] for row in rows]), dtype=float)
    # Pin the first models even if notebook 08 is re-run during the replay.
    initial = OUT / "notebook_08" / "models"
    initial.mkdir(parents=True, exist_ok=True)
    for model in [initial / file for name in (INITIAL["name"], HYBRID) for file in FILES[name]]:
        if not model.exists():
            tmp = model.with_suffix(".tmp")
            shutil.copyfile(Path("/initial") / model.name, tmp)
            tmp.replace(model)
    result = run(history, replay, first, end, initial, OUT)
    result["shadow"] = shadow(history, replay, first, end)
    with closing(psycopg2.connect(os.environ["LOAD_DATABASE_URL"])) as db, db, db.cursor() as cur:
        cur.execute("SET LOCAL search_path TO gloelecload")
        result["stored_hours"] = store(cur, OUT)
    return dict(result, mlflow=track())


def shadow(*args):
    """The official forecast is already saved. A shadow problem must not fail the daily run."""
    try:
        return run_shadow(*args, OUT)
    except Exception:
        traceback.print_exc()
        return "failed, will retry on the next run"


def track():
    """Tracking is optional. Forecasts are already saved, and missed cycles are logged next time."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return "disabled"
    try:
        from tracking import sync
        return {"logged": sync(OUT)}
    except Exception:
        traceback.print_exc()
        return "failed, will retry on the next run"


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/health":
            return self.send_error(404)
        self.reply(200, {"busy": LOCK.locked()})

    def do_POST(self):
        if self.path != "/run":
            return self.send_error(404)
        try:
            with LOCK:
                result = process()
        except Exception:
            traceback.print_exc()
            return self.reply(500, {"error": "See trainer logs"})
        self.reply(200, result)


if __name__ == "__main__":
    with ThreadingHTTPServer(("0.0.0.0", 8092), Handler) as server:
        server.serve_forever()
