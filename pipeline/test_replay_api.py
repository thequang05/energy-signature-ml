"""Run from project root with python3 -m unittest discover -s pipeline -p test_replay_api.py."""
import csv
import json
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
import unittest

from replay_api import Feed, PREFIX, QUARTER_MS

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = date(2026, 12, 23)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT / "data/curated/gloelecload_de"
        source = ROOT / "data/raw/gloelecload-v1/Germany/Germany_ENTSO-E_2025.csv"
        if source.is_file():
            with source.open() as f:
                cls.expected = [float(r["Germany"]) for r in csv.DictReader(f)
                                if "2025-05-09" <= r["Timestamp"] < "2025-06-09"]
        else:
            cls.synthetic()
        cls.feed = Feed(cls.folder, LAUNCH)

    @classmethod
    def synthetic(cls):
        """The dataset is not in Git, so CI checks the same rules on made-up values."""
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.expected = [40000. + i % 96 * 50 + i for i in range(31 * 96)]
        (cls.folder / "split.json").write_text(json.dumps(dict(
            replay_start="2025-05-09", replay_end_exclusive="2025-06-09", observations=31 * 96)))
        with (cls.folder / "replay_15min.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Germany"])
            writer.writerows(((datetime(2025, 5, 9) + timedelta(minutes=15*i)).isoformat(), v)
                             for i, v in enumerate(cls.expected))

    def get(self, path, offset):
        return self.feed.response(path, LAUNCH + timedelta(days=offset))

    def test_all_days_and_end(self):
        combined = []
        for offset in range(31):
            code, payload = self.get("/today", offset)
            self.assertEqual(code, 200)
            self.assertEqual(payload["date"], (date(2025, 5, 9) + timedelta(days=offset)).isoformat())
            self.assertEqual(len(payload["series"]), 96)
            combined.extend(payload["series"])
        self.assertEqual([v for _, v in combined], self.expected)
        self.assertEqual(len(set(t for t, _ in combined)), 2976)
        for offset in [-1, 31, 40]:
            self.assertEqual(self.get("/today", offset)[1]["series"], [])

    def test_no_future_access_and_mwh_roundtrip(self):
        for offset in (-1, 0, 1, 2, 3, 17, 30, 31):
            released = min(31, offset + 1)
            index = self.get(PREFIX + "index_quarterhour.json", offset)[1]["timestamps"]
            points = []
            for week in self.feed.weeks:
                code, body = self.get(PREFIX + f"410_DE_quarterhour_{week}.json", offset)
                if week not in index:
                    self.assertEqual(code, 404)
                    continue
                self.assertEqual(body["series"][0][0], week)
                points.extend((t, v*4) for t, v in body["series"] if v is not None)
            expected = [(self.feed.start + i*QUARTER_MS, v)
                        for i, v in enumerate(self.expected[:released*96])]
            self.assertEqual(points, expected)

    def test_restart_and_repeat(self):
        restarted = Feed(self.folder, LAUNCH)
        self.assertEqual(self.get("/today", 4), restarted.response("/today", LAUNCH + timedelta(days=4)))
        self.assertEqual(self.get("/today", 4), self.get("/today", 4))
        self.assertEqual(self.get("/days/2025-06-08", 0)[0], 404)
