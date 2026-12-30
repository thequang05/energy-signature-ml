"""Shared ingestion steps. Read a weekly 15-minute feed, validate it and merge it into PostgreSQL."""
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from psycopg2.extras import execute_values
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

UTC = timezone.utc
BERLIN = ZoneInfo("Europe/Berlin")
QUARTER = timedelta(minutes=15)
SQL_DIR = Path(__file__).parent


def read_api(start, end, base):
    def fetch(filename):
        response = session.get(f"{base}/{filename}", timeout=(5, 25))
        response.raise_for_status()
        return response.json(parse_float=Decimal)

    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        session.mount("https://", HTTPAdapter(max_retries=retry))
        weeks = sorted(set(fetch("index_quarterhour.json")["timestamps"]))
        first = bisect_right(weeks, int(start.timestamp()) * 1000) - 1
        if first < 0:
            raise ValueError(f"The feed has no index covering {start}")
        for week in weeks[first:]:
            if week >= end.timestamp() * 1000:
                break
            series = fetch(f"410_DE_quarterhour_{week}.json")["series"]
            if not series or series[0][0] != week:
                raise ValueError(f"Invalid week {week}")
            for epoch_ms, mwh in series:
                moment = datetime.fromtimestamp(epoch_ms / 1000, UTC)
                if start <= moment < end and mwh is not None:
                    yield moment, Decimal(mwh) * 4


def validate(rows):
    points = {}
    for moment, mw in rows:
        if moment.minute % 15 or moment.second or moment.microsecond:
            raise ValueError(f"Off-grid observation at {moment}")
        if not mw.is_finite() or mw <= 0:
            raise ValueError(f"Invalid load at {moment}: {mw}")
        if moment in points and points[moment] != mw:
            raise ValueError(f"Conflicting values at {moment}")
        points[moment] = mw
    if not points:
        raise ValueError("No observations found in the requested interval")
    return sorted(points.items())


def merge(cursor, rows, run_id, source):
    cursor.execute("""
        CREATE TEMP TABLE staging (
            timestamp_utc timestamptz PRIMARY KEY, load_mw numeric(12,4) NOT NULL
        ) ON COMMIT DROP
    """)
    execute_values(cursor, "INSERT INTO staging VALUES %s", rows, page_size=3000)
    cursor.execute((SQL_DIR / "merge.sql").read_text(), {
        "run_id": run_id, "received_at": datetime.now(UTC), "allow_revision": source == "api"
    })
    changed = cursor.rowcount
    cursor.execute((SQL_DIR / "aggregate.sql").read_text(), {
        "first": rows[0][0], "last": rows[-1][0]
    })
    return changed
