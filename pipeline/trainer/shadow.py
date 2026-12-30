"""Second model forecasting the same days. It never affects the official forecast or promotion.

Official and shadow are always different models. LSTM–FCNN shadows, unless it is official, then XGB-14 does.
Each retraining moves the shadow to that cycle's freshly trained version.
"""
import json

import pandas as pd

from biweekly import DAY, INITIAL, PERIOD, forecast, read_daily
from models import HYBRID, Predictor, score


def spec(out, i):
    """Version and model shadowing replay day i (0-based), from the last completed cycle."""
    done = i // PERIOD * PERIOD
    if done:
        version = f"day_{done:02d}"
        official = json.loads((out / version / "decision.json").read_text())["active"]["name"]
    else:
        version, official = INITIAL["version"], INITIAL["name"]
    return {"version": version, "name": "XGB-14" if official == HYBRID else HYBRID}


def run_shadow(history, replay, first, end, out):
    """Call after biweekly.run, with the same data. Stored forecasts are never overwritten."""
    released = len(replay) // 24
    data = pd.concat([history, replay], verify_integrity=True)
    folder = out / "shadow"
    folder.mkdir(exist_ok=True)
    loaded, metrics = {}, []
    for i in range(min(released + 1, (end - first).days)):
        day = first + i*DAY
        model = spec(out, i)
        file = folder / f"{day.date()}.csv"
        if not file.exists():
            key = tuple(model.values())
            if key not in loaded:
                loaded = {key: Predictor(out / model["version"] / "models", model["name"])}
            frame = pd.DataFrame({"timestamp": pd.date_range(day, periods=24, freq="h"), **model,
                                  "forecast_mw": forecast(loaded[key], data, day), "backfilled": i < released})
            frame.to_csv(file.with_suffix(".tmp"), index=False)
            file.with_suffix(".tmp").replace(file)
        if i < released:
            frame = read_daily(file, day, model)
            metrics.append({"date": str(day.date()), **model, "backfilled": frame.backfilled.iloc[0],
                            **score(data.loc[frame.timestamp].to_numpy(), frame.forecast_mw.to_numpy())})
    if metrics:
        pd.DataFrame(metrics).to_csv(out / "shadow_scores.tmp", index=False)
        (out / "shadow_scores.tmp").replace(out / "shadow_scores.csv")
    return model
