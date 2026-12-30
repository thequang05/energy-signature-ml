"""Regression checks for source conversion, DST and PostgreSQL merges."""
import os
import unittest
from contextlib import closing
from datetime import datetime
from decimal import Decimal
from unittest.mock import patch

import psycopg2

from load_ingest import QUARTER, SQL_DIR, UTC, merge, read_api, validate


def utc_time(value):
    return datetime.fromisoformat(value).astimezone(UTC)


class SourceTests(unittest.TestCase):
    @patch("load_ingest.requests.Session.get")
    def test_quarter_hour_energy_and_exclusive_end(self, get):
        start = utc_time("2026-12-20T23:00:00Z")
        week = int(start.timestamp()) * 1000
        get.return_value.json.side_effect = [
            {"timestamps": [week]},
            {"series": [[week, Decimal("11025.15")], [week + 900000, None],
                        [week + 1800000, 11000]]},
        ]
        self.assertEqual(list(read_api(start, start + 2 * QUARTER, base="http://feed")),
                         [(start, Decimal("44100.60"))])

    def test_conflicting_observations_are_rejected(self):
        instant = utc_time("2026-01-01T00:00Z")
        with self.assertRaises(ValueError):
            validate([(instant, Decimal(50000)), (instant, Decimal(50100))])

    def test_repeated_local_hour_has_two_utc_keys(self):
        first = utc_time("2026-10-25T02:00:00+02:00")
        second = utc_time("2026-10-25T02:00:00+01:00")
        self.assertEqual(second - first, 4 * QUARTER)


@unittest.skipUnless(os.getenv("LOAD_DATABASE_URL"), "requires PostgreSQL")
class MergeTests(unittest.TestCase):
    def test_retry_partial_hour_and_revision(self):
        with closing(psycopg2.connect(os.environ["LOAD_DATABASE_URL"])) as db, db.cursor() as cur:
            # Use a private schema in a transaction that is rolled back on close.
            cur.execute("CREATE SCHEMA ingest_test")
            cur.execute("SET LOCAL search_path TO ingest_test")
            cur.execute((SQL_DIR / "schema.sql").read_text())
            start = utc_time("2026-10-25T00:00Z")
            rows = [(start + i * QUARTER, Decimal(40000 + i)) for i in range(4)]

            def load(points, source="api"):
                cur.execute("""
                    INSERT INTO pipeline_runs (source, status) VALUES (%s, 'running') RETURNING id
                """, (source,))
                changed = merge(cur, points, cur.fetchone()[0], source)
                cur.execute("DROP TABLE staging")
                return changed

            self.assertEqual(load(rows[:3]), 3)
            cur.execute("SELECT valid_quarters, load_mw FROM hourly_load")
            self.assertEqual(cur.fetchone(), (3, None))
            self.assertEqual(load(rows), 1)
            self.assertEqual(load(rows), 0)
            self.assertEqual(load([(start, Decimal(40004))]), 1)
            self.assertEqual(load(rows, "snapshot"), 0)
            cur.execute("SELECT valid_quarters, load_mw FROM hourly_load")
            self.assertEqual(cur.fetchall(), [(4, Decimal("40002.5"))])
            cur.execute("SELECT count(*) FROM load_versions")
            self.assertEqual(cur.fetchone()[0], 5)


if __name__ == "__main__":
    unittest.main()
