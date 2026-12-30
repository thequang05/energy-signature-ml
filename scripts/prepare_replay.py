"""Reserve the last 31 complete test days, keeping GloElecLoad CSVs intact."""
import csv
import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/curated/gloelecload_de"
SOURCE = ROOT / "data/raw/gloelecload-v1/Germany/Germany_ENTSO-E_2025.csv"
END = datetime(2025, 6, 9)  # Exclusive. The final day in the raw CSV is partial.
START = END - timedelta(days=31)


def prepare():
    with SOURCE.open(newline="", encoding="utf-8-sig") as file:
        rows = [(datetime.fromisoformat(r["Timestamp"]), r["Germany"])
                for r in csv.DictReader(file) if START.isoformat() <= r["Timestamp"] < END.isoformat()]
    if len(rows) != 31 * 96:
        raise ValueError("Expected 31 complete days")
    for i, (stamp, value) in enumerate(rows):
        if stamp != START + timedelta(minutes=15*i) or not Decimal(value).is_finite() or Decimal(value) <= 0:
            raise ValueError(f"Invalid observation at {stamp}")
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "replay_15min.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Timestamp", "Germany"])
        writer.writerows((stamp.isoformat(), value) for stamp, value in rows)
    manifest = dict(source="GloElecLoad v1", timezone="Europe/Berlin", unit="MW",
                    test_start="2024-12-30", replay_start=START.date().isoformat(),
                    replay_end_exclusive=END.date().isoformat(), observations=len(rows))
    (DATA / "split.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # The training container only sees history preceding the first API label.
    history = DATA / "history_15min.csv"
    with history.with_suffix(".part").open("w", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["Timestamp", "Germany"])
        for year in range(2021, START.year + 1):
            with (SOURCE.parent / f"Germany_ENTSO-E_{year}.csv").open(newline="", encoding="utf-8-sig") as src:
                for row in csv.DictReader(src):
                    if row["Timestamp"] < START.isoformat():
                        writer.writerow([row["Timestamp"], row["Germany"]])
    history.with_suffix(".part").replace(history)
    # The playback clock is local state. Running setup again must not reset the feed.
    clock = ROOT / ".runtime/replay_start"
    clock.parent.mkdir(exist_ok=True)
    if not clock.exists():
        clock.write_text(datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).date().isoformat() + "\n")
    print(f"Reserved {len(rows)} observations. Day 1 in Vietnam: {date.fromisoformat(clock.read_text().strip())}")


if __name__ == "__main__":
    prepare()
