"""Uses a private schema in one transaction, rolled back at the end."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import psycopg2
from fastapi.testclient import TestClient
from psycopg2.extras import RealDictCursor

import app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.db = psycopg2.connect(os.environ["LOAD_DATABASE_URL"], cursor_factory=RealDictCursor)
        self.addCleanup(self.db.close)
        cur = self.cur = self.db.cursor()
        cur.execute("CREATE SCHEMA dashboard_test")
        cur.execute("SET LOCAL search_path TO dashboard_test")
        cur.execute("CREATE TABLE hourly_load (timestamp_utc timestamptz PRIMARY KEY, load_mw numeric, valid_quarters int)")
        cur.execute(Path(os.environ["FORECAST_SCHEMA"]).read_text())
        # Two forecast days. Only the first has actual load.
        cur.execute("""INSERT INTO hourly_load SELECT t, 50000, 4 FROM generate_series(
            '2025-05-08T22:00Z'::timestamptz, '2025-05-09T21:00Z', '1 hour') t""")
        for role, model, mw in (("official", "XGB-14", 50100), ("shadow", "LSTM–FCNN", 49800)):
            cur.execute("""INSERT INTO forecasts SELECT t, %s, (t AT TIME ZONE 'Europe/Berlin')::date, 'notebook_08',
                %s, %s, false, now() FROM generate_series('2025-05-08T22:00Z'::timestamptz,
                '2025-05-10T21:00Z', '1 hour') t""", (role, model, mw))
            cur.execute("INSERT INTO daily_scores VALUES ('2025-05-09', %s, 'notebook_08', %s, false, 1, 1, 1)",
                        (role, model))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        split, start = Path(folder.name) / "split.json", Path(folder.name) / "start"
        split.write_text(json.dumps({"replay_start": "2025-05-09", "replay_end_exclusive": "2025-06-09"}))
        start.write_text("2026-12-23\n")
        for patcher in (patch.dict(os.environ, SPLIT_FILE=str(split), REPLAY_START_FILE=str(start)),
                        patch("app.connect", return_value=self.db), patch("app.closing", _Keep)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(app.app)

    def test_summary(self):
        body = self.client.get("/v1/summary").json()
        self.assertEqual((body["scored_days"], body["total_days"]), (1, 31))
        self.assertEqual(body["models"]["official"]["model"], "XGB-14")
        self.assertEqual(body["errors"], {"hours": 24, "days": 1, "average_mae_mw": 50.0, "models": {
            "XGB-14": {"mae_mw": 100.0, "days": 1}, "LSTM–FCNN": {"mae_mw": 200.0, "days": 1}}})
        self.assertEqual(body["next_training"], {"day": 14, "date": "2027-01-05"})

    def test_errors_follow_the_model_after_roles_swap(self):
        self.cur.execute("""INSERT INTO hourly_load SELECT t, 50000 FROM generate_series(
            '2025-05-09T22:00Z'::timestamptz, '2025-05-10T21:00Z', '1 hour') t""")
        self.cur.execute("""UPDATE forecasts SET model = CASE role WHEN 'official' THEN 'LSTM–FCNN' ELSE 'XGB-14' END,
            forecast_mw = CASE role WHEN 'official' THEN 50200 ELSE 50300 END WHERE target_date = '2025-05-10'""")
        errors = self.client.get("/v1/summary").json()["errors"]
        self.assertEqual(errors["models"], {"XGB-14": {"mae_mw": 200.0, "days": 2},
                                            "LSTM–FCNN": {"mae_mw": 200.0, "days": 2}})

    def test_forecast_day_with_and_without_actuals(self):
        body = self.client.get("/v1/forecasts?target_date=2025-05-09").json()
        self.assertEqual(len(body["hours"]), 24)
        self.assertEqual(body["hours"][0]["target_time_local"], "2025-05-09T00:00")
        self.assertEqual(body["hours"][0]["actual_mw"], 50000)
        future = self.client.get("/v1/forecasts?target_date=2025-05-10").json()
        self.assertTrue(all(h["actual_mw"] is None and h["official_mw"] == 50100 for h in future["hours"]))

    def test_checks_read_stored_results(self):
        with patch("app.evaluate") as evaluate:
            evaluate.return_value = {}
            self.assertEqual(self.client.get("/v1/checks?after_run=true").status_code, 200)
        state, _, after_run = evaluate.call_args.args
        self.assertTrue(after_run)
        self.assertEqual((state["scored_days"], state["complete_hours"], state["total_days"]), (1, 24, 31))
        self.assertEqual(state["forecast_days"], {"official": 2, "shadow": 2})

    def test_errors(self):
        self.assertEqual(self.client.get("/v1/forecasts?target_date=2020-01-01").status_code, 404)
        self.assertEqual(self.client.get("/v1/forecasts?target_date=x").status_code, 422)
        self.assertEqual(self.client.get("/v1/decisions").json(), [])
        self.assertEqual(len(self.client.get("/v1/scores").json()), 2)
        with patch("app.connect", side_effect=psycopg2.OperationalError):
            self.assertEqual(self.client.get("/health").status_code, 503)


class _Keep:
    """Keep the shared test connection open between requests."""
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, *_):
        return False


class ReadOnlyTests(unittest.TestCase):
    def test_writes_are_refused(self):
        db = app.connect()
        self.addCleanup(db.close)
        with self.assertRaises(psycopg2.errors.ReadOnlySqlTransaction):
            db.cursor().execute("CREATE TABLE should_not_exist (x int)")


if __name__ == "__main__":
    unittest.main()
