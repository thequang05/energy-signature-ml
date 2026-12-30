import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import mlflow
from mlflow import MlflowClient

import service
import tracking
from models import FILES, RECIPES

SCORES = {"mae_mw": 1.0, "rmse_mw": 2.0, "mape_pct": 3.0}


class TrackingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        mlflow.set_tracking_uri((root / "mlruns").as_uri())
        mlflow.set_registry_uri((root / "mlruns").as_uri())
        self.out = root / "results"
        self.fill(self.out / "notebook_08" / "models", ["XGB-14"])
        self.active("notebook_08")
        # Real forecast model packaging is checked end to end by trial.py.
        fake = patch("tracking.log_model", side_effect=self.log_model)
        self.log = fake.start()
        self.addCleanup(fake.stop)

    def log_model(self, name, directory):
        for file in FILES[name]:
            self.assertTrue((directory / file).is_file())
        return mlflow.pyfunc.log_model(name="model", python_model=lambda model_input: model_input,
                                       pip_requirements=[]).model_uri

    def fill(self, directory, names):
        directory.mkdir(parents=True)
        for file in {file for name in names for file in FILES[name]}:
            (directory / file).write_bytes(b"model")

    def active(self, version):
        (self.out / "status.json").write_text(json.dumps({"active": {"version": version}}))

    def cycle(self, version, winner, promote):
        self.fill(self.out / version / "models", RECIPES)
        report = dict(train_end="a", validation_start="b", validation_end="c", test_start="d",
                      test_end="e", test_hours=336, champion=tracking.INITIAL,
                      challenger={"version": version, "name": winner}, promote=promote, mae_gain_mw=1.0,
                      champion_scores=SCORES, challenger_scores=SCORES,
                      validation={name: dict(SCORES, epoch=5) for name in RECIPES})
        (self.out / version / "decision.json").write_text(json.dumps(report))
        (self.out / version / "paired_forecasts.csv").write_text("x\n")

    def champion(self):
        return MlflowClient().get_model_version_by_alias(tracking.REGISTERED, "champion").tags["cycle"]

    def test_cycles_logged_once_and_champion_follows_status(self):
        self.assertEqual(tracking.sync(self.out), ["notebook_08"])
        self.assertEqual(self.champion(), "notebook_08")
        self.assertEqual(tracking.sync(self.out), [])
        self.cycle("day_14", "LSTM–FCNN", True)
        self.active("day_14")
        self.assertEqual(tracking.sync(self.out), ["day_14"])
        self.assertEqual(self.champion(), "day_14")
        self.cycle("day_28", "XGB-11", False)
        self.assertEqual(tracking.sync(self.out), ["day_28"])
        self.assertEqual(self.champion(), "day_14")
        self.assertEqual(tracking.sync(self.out), [])
        experiment = mlflow.get_experiment_by_name(tracking.EXPERIMENT).experiment_id
        runs = MlflowClient().search_runs([experiment], "tags.kind = 'model' AND tags.cycle = 'day_14'")
        self.assertEqual({r.data.params["model"] for r in runs}, set(RECIPES))
        self.assertEqual(len(MlflowClient().search_model_versions(f"name = '{tracking.REGISTERED}'")), 3)

    def test_interrupted_cycle_is_logged_again(self):
        self.cycle("day_14", "XGB-14", True)
        self.active("day_14")
        def fail_on_second(name, directory):
            if self.log.call_count == 2:
                raise RuntimeError("interrupted")
            return self.log_model(name, directory)
        self.log.side_effect = fail_on_second
        with self.assertRaises(RuntimeError):
            tracking.sync(self.out)
        self.log.side_effect = self.log_model
        self.assertEqual(tracking.sync(self.out), ["day_14"])
        self.assertEqual(self.champion(), "day_14")

    def test_trial_does_not_publish(self):
        self.cycle("day_14", "XGB-14", True)
        tracking.sync(self.out, "trial", publish=False)
        self.assertEqual(list(MlflowClient().search_registered_models()), [])

    @patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "http://mlflow:5000"})
    @patch("traceback.print_exc")
    @patch("tracking.sync", side_effect=ConnectionError("down"))
    def test_outage_does_not_fail_the_daily_run(self, sync, _):
        self.assertIn("retry", service.track())


if __name__ == "__main__":
    unittest.main()
