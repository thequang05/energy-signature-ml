"""Work from complete local days, not a calendar cron or the system date."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models import Predictor, score, train

DAY = pd.Timedelta(days=1)
PERIOD = 14
VALIDATION = 14
INITIAL = {"version": "notebook_08", "name": "XGB-14"}


def read_history(path, first):
    raw = pd.read_csv(path, parse_dates=["Timestamp"])
    if raw.Timestamp.max() >= first:
        raise ValueError("Historical CSV overlaps replay")
    series = raw.set_index("Timestamp").Germany.resample("h").mean()
    # Notebook 08 uses a 24-point local grid. Only interpolate missing DST hours.
    missing = series.index[series.isna()]
    if len(missing) and not missing.tz_localize("Europe/Berlin", nonexistent="NaT",
                                                ambiguous=False).isna().all():
        raise ValueError("Missing non-DST observations in history")
    if series.index[0] != pd.Timestamp("2021-01-01") or series.index[-1] != first - pd.Timedelta(hours=1):
        raise ValueError("Unexpected history bounds")
    return series.interpolate(method="time")


def check_replay(replay, first, end):
    expected = pd.date_range(first, periods=len(replay), freq="h")
    if (not replay.index.equals(expected) or len(replay) % 24 or
            len(replay) > (end-first).days*24 or not np.isfinite(replay).all() or
            not replay.gt(0).all()):
        raise ValueError("Expected contiguous, complete replay days from the first date")
    return len(replay) // 24


def window(series, day):
    # The forecast for D may use actuals on D-1, including during retrospective scoring.
    past = series.loc[(series.index >= day-14*DAY) & (series.index < day)]
    if not past.index.equals(pd.date_range(day-14*DAY, periods=336, freq="h")):
        raise ValueError(f"Incomplete history before {day}")
    return past


def forecast(model, series, day):
    pred = np.asarray(model(window(series, day)), dtype=np.float64)
    if pred.shape != (24,) or not np.isfinite(pred).all():
        raise ValueError("Expected 24 finite hourly predictions")
    return pred


def write_json(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def paired_scores(actual, champion, challenger):
    if len(actual) != PERIOD * 24:
        raise ValueError("Need exactly 336 test hours")
    old = score(actual, champion)
    new = score(actual, challenger)
    gain = old["mae_mw"] - new["mae_mw"]
    return dict(champion_scores=old, challenger_scores=new, mae_gain_mw=gain,
                gain_pct=100 * gain / old["mae_mw"] if old["mae_mw"] else None,
                promote=gain > 0)


def read_daily(file, day, current):
    frame = pd.read_csv(file, parse_dates=["timestamp"], float_precision="round_trip")
    if (not pd.DatetimeIndex(frame.timestamp).equals(pd.date_range(day, periods=24, freq="h"))
            or not frame.version.eq(current["version"]).all()
            or not frame.name.eq(current["name"]).all()):
        raise ValueError(f"Unexpected forecast version or hours in {file}")
    return frame


def run(history, replay, first, end, initial_dir, out):
    released = check_replay(replay, first, end)
    if history.index[-1] != first - pd.Timedelta(hours=1) or not history.gt(0).all():
        raise ValueError("History must end just before replay")
    data = pd.concat([history, replay], verify_integrity=True)
    out.mkdir(parents=True, exist_ok=True)
    daily = out / "daily"
    daily.mkdir(exist_ok=True)
    current = INITIAL
    incumbent = None
    processed = []
    pending, metrics = [], []
    if (out / "status.json").is_file():
        previous = json.loads((out / "status.json").read_text())
        if released < previous["released_days"]:
            raise ValueError("Replay history went backwards. Check the data source.")
    for i in range(min(released + 1, (end - first).days)):
        day = first + i*DAY
        file = daily / f"{day.date()}.csv"
        if not file.exists():
            if incumbent is None:
                directory = initial_dir if current == INITIAL else out / current["version"] / "models"
                incumbent = Predictor(directory, current["name"])
            frame = pd.DataFrame({"timestamp": pd.date_range(day, periods=24, freq="h"),
                                  **current, "forecast_mw": forecast(incumbent, data, day),
                                  "backfilled": i < released})
            frame.to_csv(file.with_suffix(".tmp"), index=False)
            file.with_suffix(".tmp").replace(file)
        if i >= released:
            break
        frame = read_daily(file, day, current)
        pending.append(frame)
        actual = data.loc[frame.timestamp].to_numpy()
        metrics.append({"date": str(day.date()), **current, "backfilled": frame.backfilled.iloc[0],
                        **score(actual, frame.forecast_mw.to_numpy())})
        if (i+1) % PERIOD:
            continue

        version = f"day_{i+1:02d}"
        cycle = out / version
        if not cycle.exists():
            stop = day + DAY
            start = stop - PERIOD*DAY
            days = pd.date_range(start, periods=PERIOD)
            old = pd.concat(pending, ignore_index=True)
            truth = data.loc[(data.index >= start) & (data.index < stop)]
            if not pd.DatetimeIndex(old.timestamp).equals(truth.index):
                raise ValueError("Champion forecasts must cover the exact same days and version")
            # Publish a completed cycle atomically. An interrupted run cannot switch versions.
            with tempfile.TemporaryDirectory(dir=out) as temporary:
                temp = Path(temporary)
                validation = train(data.loc[data.index < start].copy(), temp / "models", VALIDATION)
                name = min(validation, key=lambda k: validation[k]["mae_mw"])
                candidate = Predictor(temp / "models", name)
                new = np.concatenate([forecast(candidate, data, d) for d in days])
                paired = paired_scores(truth.to_numpy(), old.forecast_mw.to_numpy(), new)
                challenger = {"version": version, "name": name}
                result = dict(test_start=str(start.date()), test_end=str(day.date()),
                              train_end=str((start-(VALIDATION+1)*DAY).date()),
                              validation_start=str((start-VALIDATION*DAY).date()),
                              validation_end=str((start-DAY).date()), test_hours=len(old),
                              validation=validation, champion=current, challenger=challenger,
                              **paired, active=challenger if paired["promote"] else current)
                old.rename(columns={"forecast_mw": "champion_mw"}).assign(
                    challenger_mw=new, actual_mw=truth.to_numpy()
                ).to_csv(temp / "paired_forecasts.csv", index=False)
                write_json(temp / "decision.json", result)
                temp.rename(cycle)
            processed.append(version)
        report = json.loads((cycle / "decision.json").read_text())
        if report["champion"] != current or report["test_end"] != str(day.date()):
            raise ValueError("Stored decision does not match this replay")
        current = report["active"]
        incumbent = None
        pending = []

    if metrics:
        pd.DataFrame(metrics).to_csv(out / "daily_scores.tmp", index=False)
        (out / "daily_scores.tmp").replace(out / "daily_scores.csv")
    next_count = (released // PERIOD + 1) * PERIOD
    state = {"released_days": released, "active": current,
             "next_training_day": next_count if next_count <= (end-first).days else None}
    write_json(out / "status.json", state)
    return dict(state, trained=processed)
