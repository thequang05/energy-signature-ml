"""Consume only the local feed. Store replay rows separately from live sources."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import os

import psycopg2
import requests

from load_ingest import BERLIN, QUARTER, SQL_DIR, merge, read_api, validate

API = "http://replay-api:8091"


def sync():
    response = requests.get(API + "/health", timeout=10)
    response.raise_for_status()
    status = response.json()
    if status["source"] != "GloElecLoad":
        raise ValueError("Unexpected feed")
    if not status["released_days"]:
        return "Waiting for day one"
    first = datetime.fromisoformat(status["first"]).replace(tzinfo=BERLIN)
    until = first + timedelta(days=status["released_days"])
    start, end = first.astimezone(timezone.utc), until.astimezone(timezone.utc)
    with closing(psycopg2.connect(os.environ["LOAD_DATABASE_URL"])) as db, db, db.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(410, 31)")
        cur.execute("CREATE SCHEMA IF NOT EXISTS gloelecload")
        cur.execute("SET LOCAL search_path TO gloelecload")
        cur.execute((SQL_DIR / "schema.sql").read_text())
        # A single transaction commits all newly released days, including after downtime.
        cur.execute("SELECT max(timestamp_utc), count(*) FROM raw_load")
        last, count = cur.fetchone()
        if last:
            if last >= end or count != (last + QUARTER - start) // QUARTER:
                raise ValueError("Unexpected replay history. Check the clock and stored dates.")
            start = last + QUARTER
        if start == end:
            return f"Already current through {status['latest']}"
        points = validate(read_api(start, end, base=API + "/app/chart_data/410/DE"))
        if len(points) != (end-start)//QUARTER or points[0][0] != start or points[-1][0] != end-QUARTER:
            raise ValueError("Incomplete local API window")
        cur.execute("""
            INSERT INTO pipeline_runs (source, status, window_start, window_end)
            VALUES ('api', 'running', %s, %s) RETURNING id
        """, (start, end))
        run = cur.fetchone()[0]
        changed = merge(cur, points, run, "api")
        cur.execute("SELECT count(*) FROM hourly_load WHERE valid_quarters=4")
        hours = cur.fetchone()[0]
        if hours * 4 != count + len(points):
            raise ValueError("Incomplete hourly aggregation")
        cur.execute("""
            UPDATE pipeline_runs SET status='success', quality_status='ok',
              rows_received=%s, rows_changed=%s, missing_quarters=0, finished_at=clock_timestamp()
            WHERE id=%s
        """, (len(points), changed, run))
        return f"GloElecLoad · {status['latest']} · {changed} new quarters · {hours} total hours"


if __name__ == "__main__":
    print(sync())
