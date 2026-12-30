"""Local read-only replay of GloElecLoad as a weekly 15-minute feed."""
import csv
import json
import re
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

BERLIN = ZoneInfo("Europe/Berlin")
VIETNAM = ZoneInfo("Asia/Ho_Chi_Minh")
PREFIX = "/app/chart_data/410/DE/"
QUARTER_MS = 900_000


class Feed:
    def __init__(self, folder, launch):
        config = json.loads((folder / "split.json").read_text())
        self.launch = launch
        self.first = datetime.fromisoformat(config["replay_start"]).replace(tzinfo=BERLIN)
        end = datetime.fromisoformat(config["replay_end_exclusive"]).replace(tzinfo=BERLIN)
        self.days = (end - self.first).days
        self.start = int(self.first.timestamp()) * 1000
        self.values = []
        with (folder / "replay_15min.csv").open(newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                stamp = datetime.fromisoformat(row["Timestamp"]).replace(tzinfo=BERLIN)
                mw = float(row["Germany"])
                if int(stamp.timestamp()) * 1000 != self.start + i * QUARTER_MS or not 0 < mw < float("inf"):
                    raise ValueError(f"Invalid data at {stamp}")
                self.values.append(mw)
        if len(self.values) != self.days * 96 or len(self.values) != config["observations"]:
            raise ValueError("Incomplete replay data")
        monday = self.first - timedelta(days=self.first.weekday())
        self.weeks = []
        while monday < end:
            self.weeks.append(int(monday.timestamp()) * 1000)
            monday += timedelta(days=7)

    def response(self, path, today):
        elapsed = (today - self.launch).days
        released = max(0, min(self.days, elapsed + 1))
        cutoff = self.start + released * 96 * QUARTER_MS
        latest = self.first.date() + timedelta(days=released - 1) if released else None
        status = dict(source="GloElecLoad", launch=self.launch.isoformat(), days=self.days,
                      released_days=released, first=self.first.date().isoformat(),
                      latest=latest.isoformat() if latest else None, finished=released == self.days)
        if path in ("/", "/health"):
            return 200, dict(status, today="/today", index=PREFIX + "index_quarterhour.json")
        if path == "/today" and 0 <= elapsed < self.days:
            start = cutoff - 96 * QUARTER_MS
            return 200, dict(date=latest.isoformat(), unit="MW", timezone="Europe/Berlin",
                             series=[[start + i * QUARTER_MS, mw] for i, mw in
                                     enumerate(self.values[elapsed * 96:released * 96])])
        if path == "/today":
            return 200, dict(status, series=[])
        weeks = [w for w in self.weeks if released and w < cutoff]
        if path == PREFIX + "index_quarterhour.json":
            return 200, {"timestamps": weeks}
        match = re.fullmatch(PREFIX + r"410_DE_quarterhour_([0-9]{13})\.json", path)
        if match and int(match[1]) in weeks:
            week = int(match[1])
            # Preserve the Monday index. No invented values before the first Friday.
            end = min(cutoff, week + 7 * 96 * QUARTER_MS)
            series = [[t, None if t < self.start else self.values[(t-self.start)//QUARTER_MS] / 4]
                      for t in range(week, end, QUARTER_MS)]
            return 200, {"series": series}
        return 404, {"error": "Unavailable resource"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        code, body = self.server.feed.response(urlsplit(self.path).path, datetime.now(VIETNAM).date())
        payload = json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    launch = date.fromisoformat(Path("/replay_start").read_text().strip())
    with ThreadingHTTPServer(("0.0.0.0", 8091), Handler) as server:
        server.feed = Feed(Path("/data"), launch)
        server.serve_forever()
