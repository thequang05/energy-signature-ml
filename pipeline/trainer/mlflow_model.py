"""MLflow wrapper. Input: 336 hourly rows (timestamp, load_mw). Output: next 24 hours in MW."""
from pathlib import Path

import mlflow
import pandas as pd

from models import Predictor


class LoadForecast(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.predictor = Predictor(Path(context.artifacts["models"]), context.model_config["name"])

    def predict(self, context, model_input, params=None):
        past = pd.Series(model_input["load_mw"].to_numpy(dtype=float),
                         index=pd.DatetimeIndex(model_input["timestamp"]))
        return self.predictor(past)


mlflow.models.set_model(LoadForecast())
