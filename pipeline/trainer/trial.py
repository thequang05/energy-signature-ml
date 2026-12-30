"""Rehearse one full 14-day cycle on data before the replay. Never touches /results or the registry."""
import argparse
import json
import resource
import time
from pathlib import Path

import pandas as pd

from biweekly import DAY, PERIOD, read_history, run
from tracking import sync

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--experiment", default="gloelecload-trial")
    args = parser.parse_args()
    split = json.loads(Path("/data/split.json").read_text())
    end = pd.Timestamp(split["replay_start"])
    first = end - PERIOD*DAY
    series = read_history(Path("/data/history.csv"), end)
    began = time.monotonic()
    result = run(series[series.index < first], series[series.index >= first], first, end,
                 Path("/initial"), args.out)
    minutes = (time.monotonic() - began) / 60
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(dict(result, minutes=round(minutes, 1), peak_mib=round(peak))), flush=True)
    print("MLflow", sync(args.out, args.experiment, publish=False), flush=True)
