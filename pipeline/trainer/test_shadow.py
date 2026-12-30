import json
import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import psycopg2

import service
import shadow
from biweekly import DAY, run
from models import HYBRID
from store import store


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.first = pd.Timestamp("2025-05-09")
        self.end = self.first + 31*DAY
        clock = pd.date_range(self.first - 50*DAY, self.end, inclusive="left", freq="h")
        self.series = pd.Series(50000., index=clock)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        # Official: XGB-14 is off by 100 MW. LSTM–FCNN is off by 10, so it wins the first cycle.
        self.levels = {"XGB-14": 50100., HYBRID: 50010.}
        load = lambda directory, name: lambda past: np.full(24, self.levels[name])
        for target in ("biweekly.Predictor", "shadow.Predictor"):
            patcher = patch(target, side_effect=load)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch("biweekly.train", side_effect=lambda *a: {HYBRID: {"mae_mw": 1}, "XGB-14": {"mae_mw": 2}})
        patcher.start()
        self.addCleanup(patcher.stop)

    def update(self, days):
        history, replay = self.series.iloc[:50*24], self.series.iloc[50*24:(50+days)*24]
        state = run(history, replay, self.first, self.end, None, self.out)
        return state, shadow.run_shadow(history, replay, self.first, self.end, self.out)

    def test_roles_swap_when_shadow_model_is_promoted(self):
        state, second = self.update(13)
        self.assertEqual(second, {"version": "notebook_08", "name": HYBRID})
        state, second = self.update(14)
        self.assertEqual(state["active"], {"version": "day_14", "name": HYBRID})
        self.assertEqual(second, {"version": "day_14", "name": "XGB-14"})
        self.update(31)
        official = pd.read_csv(self.out / "daily_scores.csv")
        other = pd.read_csv(self.out / "shadow_scores.csv")
        self.assertEqual(official.date.tolist(), other.date.tolist())
        self.assertTrue((official.name != other.name).all())
        self.assertEqual(len(other), 31)

    def test_shadow_does_not_change_official_files_and_is_not_rewritten(self):
        self.update(2)
        snapshot = {f: f.read_bytes() for f in self.out.rglob("*.csv") if f.parent.name in ("daily", "shadow")}
        self.levels[HYBRID] = 60000.
        self.update(3)
        for file, content in snapshot.items():
            self.assertEqual(file.read_bytes(), content)
        flags = [pd.read_csv(self.out / f"shadow/2025-05-{d}.csv").backfilled.any() for d in ("10", "11", "12")]
        self.assertEqual(flags, [True, False, False])

    @patch("traceback.print_exc")
    @patch("service.run_shadow", side_effect=RuntimeError("broken"))
    def test_failure_does_not_fail_the_daily_run(self, *_):
        self.assertIn("retry", service.shadow(None, None, None, None))

    @unittest.skipUnless(os.getenv("LOAD_DATABASE_URL"), "requires PostgreSQL")
    def test_store_is_repeatable_and_rejects_changed_forecasts(self):
        self.update(14)
        with closing(psycopg2.connect(os.environ["LOAD_DATABASE_URL"])) as db, db.cursor() as cur:
            # Private schema in a transaction that is rolled back on close.
            cur.execute("CREATE SCHEMA store_test")
            cur.execute("SET LOCAL search_path TO store_test")
            cur.execute("CREATE TABLE hourly_load (timestamp_utc timestamptz PRIMARY KEY, load_mw numeric)")
            cur.execute("INSERT INTO hourly_load VALUES ('2025-05-08T22:00Z', 50000)")
            self.assertEqual(store(cur, self.out), 2 * 15 * 24)
            self.assertEqual(store(cur, self.out), 0)
            cur.execute("SELECT * FROM forecast_comparison ORDER BY 1 LIMIT 1")
            row = cur.fetchone()
            self.assertEqual(row[2:], (50000., "XGB-14", 50100., HYBRID, 50010., 50055.))
            cur.execute("SELECT count(*) FROM daily_scores")
            self.assertEqual(cur.fetchone()[0], 28)
            cur.execute("SELECT cycle, promoted, report->>'test_hours' FROM retraining_decisions")
            self.assertEqual(cur.fetchall(), [("day_14", True, "336")])
            file = self.out / "daily/2025-05-09.csv"
            file.write_text(file.read_text().replace("50100", "50101"))
            with self.assertRaises(ValueError):
                store(cur, self.out)


if __name__ == "__main__":
    unittest.main()
