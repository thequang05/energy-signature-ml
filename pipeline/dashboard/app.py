"""Read-only API over stored forecasts, plus the dashboard page. It never calls a model."""
import json
import os
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import psycopg2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from psycopg2.extras import RealDictCursor

from checks import PERIOD, evaluate

HERE = Path(__file__).parent
app = FastAPI(title="Dự báo phụ tải điện Đức", version="1.0")


def connect():
    return psycopg2.connect(os.environ["LOAD_DATABASE_URL"], cursor_factory=RealDictCursor, connect_timeout=5,
                            options="-c default_transaction_read_only=on -c search_path=gloelecload")


def query(sql, params=()):
    try:
        with closing(connect()) as db, db.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()
    except psycopg2.OperationalError:
        raise HTTPException(503, "Database unavailable")
    except psycopg2.errors.UndefinedTable:
        raise HTTPException(503, "No forecasts stored yet")


def replay():
    """Replay dates, and the real date on which each replay day is released."""
    split = json.loads(Path(os.environ.get("SPLIT_FILE", "/data/split.json")).read_text())
    launch = date.fromisoformat(Path(os.environ.get("REPLAY_START_FILE", "/replay_start")).read_text().strip())
    first, end = (date.fromisoformat(split[key]) for key in ("replay_start", "replay_end_exclusive"))
    return first, (end - first).days, launch


@app.get("/health")
def health():
    query("SELECT 1")
    return {"status": "ok"}


@app.get("/v1/summary")
def summary():
    """Current models, average errors on the same hours, and the next retraining date."""
    first, total, launch = replay()
    models = query("""SELECT DISTINCT ON (role) role, model, version, target_date
                      FROM forecasts ORDER BY role, target_time_utc DESC""")
    errors = query("""
        SELECT count(*) AS hours, count(DISTINCT target_date) AS days,
               avg(abs(average_mw - actual_mw)) AS average_mae_mw
        FROM forecast_comparison WHERE actual_mw IS NOT NULL AND shadow_mw IS NOT NULL""")[0]
    # By model, not role. Roles can swap after a retraining.
    by_model = query("""
        SELECT model, avg(abs(forecast_mw - actual_mw)) AS mae_mw, count(DISTINCT f.target_date) AS days
        FROM forecasts f JOIN forecast_comparison c USING (target_time_utc)
        WHERE actual_mw IS NOT NULL AND shadow_mw IS NOT NULL GROUP BY model""")
    errors["models"] = {row.pop("model"): row for row in by_model}
    dates = query("SELECT DISTINCT target_date FROM forecasts ORDER BY 1")
    scored = query("SELECT count(*) AS days FROM daily_scores WHERE role = 'official'")[0]["days"]
    training = (scored // PERIOD + 1) * PERIOD
    return {"scored_days": scored, "total_days": total, "first_date": first,
            "models": {row.pop("role"): row for row in models}, "errors": errors,
            "dates": [row["target_date"] for row in dates],
            "next_training": {"day": training, "date": launch + timedelta(days=training - 1)}
            if training <= total else None}


@app.get("/v1/forecasts")
def forecasts(target_date: date):
    """Both forecasts and the actual load, if released, for one German calendar day."""
    hours = query("""
        SELECT target_time_utc, to_char(target_time_utc AT TIME ZONE 'Europe/Berlin', 'YYYY-MM-DD"T"HH24:MI')
               AS target_time_local, actual_mw, official_mw, shadow_mw, average_mw
        FROM forecast_comparison WHERE target_date = %s ORDER BY 1""", (target_date,))
    if not hours:
        raise HTTPException(404, "No forecast for this date")
    issued = query("""SELECT role, model, version, bool_or(backfilled) AS backfilled, max(issued_at) AS issued_at
                      FROM forecasts WHERE target_date = %s GROUP BY 1, 2, 3""", (target_date,))
    return {"target_date": target_date, "timezone": "Europe/Berlin", "unit": "MW",
            "issued": {row.pop("role"): row for row in issued}, "hours": hours}


@app.get("/v1/scores")
def scores():
    return query("SELECT * FROM daily_scores ORDER BY target_date, role")


@app.get("/v1/decisions")
def decisions():
    return query("""SELECT cycle, test_start, test_end, champion, challenger, champion_mae_mw,
                    challenger_mae_mw, promoted FROM retraining_decisions ORDER BY test_end""")


@app.get("/v1/checks")
def checks(after_run: bool = False):
    """Health of the pipeline. The DAG passes after_run, which removes the overnight grace period."""
    _, total, launch = replay()
    scores = query("SELECT target_date, mae_mw FROM daily_scores WHERE role = 'official' ORDER BY 1")
    hours = query("""SELECT count(*) AS n FROM hourly_load WHERE valid_quarters = 4 AND
        (timestamp_utc AT TIME ZONE 'Europe/Berlin')::date IN
        (SELECT target_date FROM daily_scores WHERE role = 'official')""")[0]["n"]
    days = query("""SELECT role, count(*) AS n FROM (SELECT role, target_date FROM forecasts
        GROUP BY 1, 2 HAVING count(*) = 24) d GROUP BY role""")
    cycles = query("SELECT cycle FROM retraining_decisions")
    return evaluate({"launch": launch, "total_days": total, "scored_days": len(scores), "complete_hours": hours,
                     "forecast_days": {row["role"]: row["n"] for row in days},
                     "official_mae": [row["mae_mw"] for row in scores],
                     "cycles": [row["cycle"] for row in cycles]}, datetime.now(timezone.utc), after_run)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})
