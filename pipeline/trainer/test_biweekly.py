import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from biweekly import DAY, INITIAL, check_replay, paired_scores, run, window
from models import xgb_features


class ReplayScheduleTests(unittest.TestCase):
    def setUp(self):
        self.first = pd.Timestamp("2025-05-09")
        self.end = self.first + 31*DAY
        clock = pd.date_range(self.first - 50*DAY, self.end, inclusive="left", freq="h")
        self.series = pd.Series(50000., index=clock)
        self.history = self.series.iloc[:50*24]
        self.replay = self.series.iloc[50*24:]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def update(self, days):
        return run(self.history, self.replay.iloc[:days*24], self.first, self.end, None, self.out)

    def test_boundaries_and_no_lookahead(self):
        day = self.first + 13*DAY
        lag = window(self.series, day)
        self.assertEqual(lag.index.max(), day-pd.Timedelta(hours=1))
        self.series.loc[day:] = 1e9
        pd.testing.assert_series_equal(lag, window(self.series, day))
        features = xgb_features(lag, np.array([336]))
        self.assertEqual(features.loc[0, "dow"], day.dayofweek)
        self.assertEqual(features.loc[0, "lag_1"], 50000)
        self.assertEqual(features.loc[0, "lag_336"], 50000)

    @patch("biweekly.Predictor")
    def test_prediction_is_stored_before_label_and_not_overwritten(self, predictor):
        predictor.return_value = lambda past: np.full(24, past.iloc[-1])
        self.update(1)
        file = self.out / "daily/2025-05-10.csv"
        before = file.read_bytes()
        self.assertFalse(pd.read_csv(file).backfilled.any())
        self.replay = self.replay.copy()
        self.replay.iloc[24:48] = 80000
        self.update(2)
        self.assertEqual(file.read_bytes(), before)
        scores = pd.read_csv(self.out / "daily_scores.csv")
        self.assertEqual(scores.mae_mw.tolist(), [0, 30000])
        next_forecast = pd.read_csv(self.out / "daily/2025-05-11.csv")
        self.assertTrue(next_forecast.forecast_mw.eq(80000).all())

    @patch("biweekly.Predictor")
    @patch("biweekly.train")
    def test_corrupt_forecast_not_compared(self, train, predictor):
        predictor.return_value = lambda past: np.full(24, 50000.)
        self.update(13)
        file = self.out / "daily/2025-05-22.csv"
        df = pd.read_csv(file)
        df.iloc[::-1].to_csv(file, index=False)
        with self.assertRaises(ValueError):
            self.update(14)
        train.assert_not_called()

    def test_partial_or_missing_stops(self):
        for replay in (self.replay.iloc[:-1], self.replay.iloc[24:], self.replay.drop(self.replay.index[5])):
            with self.assertRaises(ValueError):
                check_replay(replay, self.first, self.end)

    def test_tie_or_loss_keeps_incumbent(self):
        truth = np.ones(336)
        for pred in [truth, truth+1]:
            self.assertFalse(paired_scores(truth, truth, pred)["promote"])
        with self.assertRaises(ValueError):
            paired_scores(truth, truth, truth[1:])

    @patch("biweekly.Predictor")
    @patch("biweekly.train")
    def test_missed_days_and_atomic_switch(self, train, predictor):
        predictor.side_effect = lambda directory, name: lambda past: np.full(24, {
            "XGB-14": 50100., "new-A": 50010., "new-B": 50150.}[name])
        train.side_effect = [{"new-A": {"mae_mw": 10}, "unused": {"mae_mw": 50}},
                             {"new-B": {"mae_mw": 1}}]
        for i in (0, 1, 13):
            self.assertEqual(self.update(i)["trained"], [])
        self.assertEqual(self.update(14)["trained"], ["day_14"])
        self.assertEqual(self.update(14)["trained"], [])
        self.assertEqual(self.update(27)["trained"], [])
        result = self.update(31)
        self.assertEqual(result["trained"], ["day_28"])
        self.assertIsNone(result["next_training_day"])
        self.assertEqual(self.update(31)["trained"], [])
        self.assertEqual(len(list((self.out / "daily").glob("*.csv"))), 31)
        self.assertEqual(train.call_count, 2)
        for j, call in enumerate(train.call_args_list):
            self.assertEqual(call.args[0].index.max(), self.first + 14*j*DAY - pd.Timedelta(hours=1))
            report = json.loads((self.out / f"day_{14*(j+1)}" / "decision.json").read_text())
            self.assertEqual(report["test_hours"], 336)
            self.assertEqual(report["promote"], j==0)
            self.assertEqual(report["champion"]["name"], "XGB-14" if j==0 else "new-A")
        self.assertEqual(result["active"]["name"], "new-A")
        self.assertEqual(len(pd.read_csv(self.out / "daily_scores.csv")), 31)

    @patch("biweekly.Predictor")
    @patch("biweekly.train")
    def test_failed_training_can_retry(self, train, predictor):
        predictor.return_value = lambda past: np.full(24, 50000.)
        train.side_effect = [RuntimeError("interrupted"), {"XGB-14": {"mae_mw": 1}},
                             {"XGB-14": {"mae_mw": 2}}]
        with self.assertRaises(RuntimeError):
            self.update(14)
        self.assertFalse((self.out / "day_14").exists())
        result = self.update(28)
        self.assertEqual(result["trained"], ["day_14", "day_28"])
        self.assertEqual(result["active"], INITIAL)


if __name__ == "__main__":
    unittest.main()
