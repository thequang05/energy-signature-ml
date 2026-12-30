"""Copy finished cycles to MLflow. decision.json stays the source of truth.

Safe to call after every daily run: finished cycles are skipped and cycles missed
while MLflow was down are logged on the next call.
"""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from biweekly import INITIAL
from models import FILES, RECIPES

EXPERIMENT = "gloelecload-biweekly"
REGISTERED = "gloelecload-load-forecast"
HERE = Path(__file__).parent


def numbers(prefix, values):
    return {f"{prefix}_{key}": value for key, value in values.items() if key != "epoch"}


def log_model(name, directory):
    """Store only the files this model needs, with the code that reads them."""
    requirements = [line for line in (HERE / "requirements.txt").read_text().splitlines()
                    if line and not line.startswith("psycopg2")]
    with tempfile.TemporaryDirectory() as temporary:
        bundle = Path(temporary) / "models"
        bundle.mkdir()
        for file in FILES[name]:
            shutil.copyfile(directory / file, bundle / file)
        mlflow.log_param("sha256", hashlib.sha256((bundle / FILES[name][0]).read_bytes()).hexdigest())
        return mlflow.pyfunc.log_model(
            name="model", python_model=str(HERE / "mlflow_model.py"), artifacts={"models": str(bundle)},
            model_config={"name": name}, pip_requirements=requirements,
            code_paths=[str(HERE / "models.py"), str(HERE / "torch_models.py")]).model_uri


def finished(client, experiment, cycle):
    runs = client.search_runs([experiment], f"tags.cycle = '{cycle}' AND tags.kind = 'cycle' "
                              "AND attributes.status = 'FINISHED'", max_results=1)
    return bool(runs)


def registered(client, cycle):
    versions = client.search_model_versions(f"name = '{REGISTERED}'")
    return next((v for v in versions if v.tags.get("cycle") == cycle), None)


def register(client, uri, cycle, name):
    if not registered(client, cycle):
        mlflow.register_model(uri, REGISTERED, tags={"cycle": cycle, "model": name})


def log_initial(client, out, publish):
    cycle, name = INITIAL["version"], INITIAL["name"]
    with mlflow.start_run(run_name=cycle, tags={"cycle": cycle, "kind": "cycle"}):
        mlflow.log_params({"model": name, **RECIPES[name]})
        uri = log_model(name, out / cycle / "models")
        if publish:
            register(client, uri, cycle, name)


def log_cycle(client, folder, publish):
    report = json.loads((folder / "decision.json").read_text())
    cycle, winner = report["challenger"]["version"], report["challenger"]["name"]
    with mlflow.start_run(run_name=cycle, tags={"cycle": cycle, "kind": "cycle"}):
        mlflow.log_params({key: report[key] for key in (
            "train_end", "validation_start", "validation_end", "test_start", "test_end", "test_hours")})
        mlflow.log_params({"champion": f"{report['champion']['version']} / {report['champion']['name']}",
                           "challenger": f"{cycle} / {winner}", "promote": report["promote"]})
        mlflow.log_metrics({**numbers("champion_test", report["champion_scores"]),
                            **numbers("challenger_test", report["challenger_scores"]),
                            "mae_gain_mw": report["mae_gain_mw"]})
        for name, scores in report["validation"].items():
            with mlflow.start_run(run_name=f"{cycle} · {name}", nested=True,
                                  tags={"cycle": cycle, "kind": "model"}):
                mlflow.log_params({"model": name, **RECIPES[name]})
                if "epoch" in scores:
                    mlflow.log_param("best_epoch", scores["epoch"])
                mlflow.log_metrics(numbers("val", scores))
                uri = log_model(name, folder / "models")
                if name == winner:
                    mlflow.log_metrics(numbers("test", report["challenger_scores"]))
                    chosen = uri
        mlflow.log_artifact(folder / "decision.json")
        mlflow.log_artifact(folder / "paired_forecasts.csv")
        # Last step, so a retried cycle does not register twice.
        if publish:
            register(client, chosen, cycle, winner)


def sync(out, experiment=EXPERIMENT, publish=True):
    """Return the cycles logged by this call. Trials use publish=False."""
    client = MlflowClient()
    experiment_id = mlflow.set_experiment(experiment).experiment_id
    added = []
    if (out / INITIAL["version"] / "models").is_dir() and not finished(client, experiment_id, INITIAL["version"]):
        log_initial(client, out, publish)
        added.append(INITIAL["version"])
    for folder in sorted(out.glob("day_*")):
        if (folder / "decision.json").is_file() and not finished(client, experiment_id, folder.name):
            log_cycle(client, folder, publish)
            added.append(folder.name)
    if publish:
        active = json.loads((out / "status.json").read_text())["active"]["version"]
        version = registered(client, active)
        if version is None:
            raise RuntimeError(f"Active model {active} is not registered")
        client.set_registered_model_alias(REGISTERED, "champion", version.version)
    return added
