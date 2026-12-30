"""Copy forecasts, scores and retraining decisions from files to PostgreSQL. Safe to repeat."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from psycopg2.extras import Json, execute_values

FOLDERS = {"official": ("daily", "daily_scores.csv"), "shadow": ("shadow", "shadow_scores.csv")}
SCHEMA = Path(__file__).with_name("forecast_schema.sql")


def forecast_rows(folder, role):
    for file in sorted(folder.glob("*.csv")):
        frame = pd.read_csv(file, parse_dates=["timestamp"], float_precision="round_trip")
        issued = datetime.fromtimestamp(file.stat().st_mtime, timezone.utc)
        for row in frame.itertuples():
            instant = row.timestamp.tz_localize("Europe/Berlin").tz_convert("UTC").to_pydatetime()
            yield (instant, role, row.timestamp.date(), row.version, row.name, float(row.forecast_mw),
                   bool(row.backfilled), issued)


def store(cur, out):
    """The caller sets search_path and commits."""
    cur.execute(SCHEMA.read_text())
    added = 0
    for role, (folder, scores) in FOLDERS.items():
        rows = list(forecast_rows(out / folder, role))
        if rows:
            cur.execute("SELECT target_time_utc, version, model, forecast_mw FROM forecasts WHERE role = %s", (role,))
            stored = {row[0]: row[1:] for row in cur.fetchall()}
            # An issued forecast must never change, in either place.
            for row in rows:
                if row[0] in stored and stored[row[0]] != (row[3], row[4], row[5]):
                    raise ValueError(f"Stored {role} forecast for {row[0]} differs from its file")
            new = [row for row in rows if row[0] not in stored]
            if new:
                execute_values(cur, """INSERT INTO forecasts (target_time_utc, role, target_date, version, model,
                    forecast_mw, backfilled, issued_at) VALUES %s""", new)
            added += len(new)
        if (out / scores).is_file():
            frame = pd.read_csv(out / scores, float_precision="round_trip")
            execute_values(cur, """INSERT INTO daily_scores VALUES %s ON CONFLICT (target_date, role) DO UPDATE
                SET version = EXCLUDED.version, model = EXCLUDED.model, backfilled = EXCLUDED.backfilled,
                    mae_mw = EXCLUDED.mae_mw, rmse_mw = EXCLUDED.rmse_mw, mape_pct = EXCLUDED.mape_pct""",
                [(r.date, role, r.version, r.name, bool(r.backfilled), r.mae_mw, r.rmse_mw, r.mape_pct)
                 for r in frame.itertuples(index=False)])
    for file in sorted(out.glob("day_*/decision.json")):
        d = json.loads(file.read_text())
        label = lambda m: f"{m['version']} / {m['name']}"
        cur.execute("""INSERT INTO retraining_decisions VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (cycle) DO NOTHING""", (d["challenger"]["version"], d["test_start"], d["test_end"],
            label(d["champion"]), label(d["challenger"]), d["champion_scores"]["mae_mw"],
            d["challenger_scores"]["mae_mw"], d["promote"], Json(d)))
    return added
