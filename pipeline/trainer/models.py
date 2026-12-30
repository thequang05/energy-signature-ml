"""Fixed notebook 08 recipes. A model receives only history through yesterday."""
from functools import lru_cache

import holidays
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

SEED = 42
LSTM = "LSTM GloElecLoad"
HYBRID = "LSTM–FCNN"
PLAIN = "LSTM bỏ FCNN"
XGB_PARAMS = dict(learning_rate=0.03, n_estimators=400, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, objective="reg:squarederror", tree_method="hist",
                  random_state=SEED)
KERAS_PARAMS = dict(units_1=32, units_2=16, dropout=0.2, learning_rate=0.003, batch_size=256,
                    max_epochs=200, patience=10)
TORCH_PARAMS = dict(learning_rate=0.005, batch_size=56, max_epochs=150, patience=7)
# Exactly what train() uses, also logged to MLflow.
RECIPES = {
    "XGB-11": dict(XGB_PARAMS, features=11), "XGB-14": dict(XGB_PARAMS, features=14),
    LSTM: dict(KERAS_PARAMS, seed=SEED),
    HYBRID: dict(TORCH_PARAMS, hidden=64, seed=SEED), PLAIN: dict(TORCH_PARAMS, hidden=128, seed=SEED),
}
FILES = {
    "XGB-11": ["XGB-11.joblib"], "XGB-14": ["XGB-14.joblib"],
    LSTM: ["lstm_gloelecload.keras", "scaler.joblib", "kmeans.joblib"],
    HYBRID: ["LSTMFCNN.pt", "scaler.joblib", "kmeans.joblib"],
    PLAIN: ["LSTMWithoutFCNN.pt", "scaler.joblib", "kmeans.joblib"],
}
COLUMNS = ["hour", "dow", "month", "weekofyear", "lag_1", "lag_24", "lag_48",
           "lag_168", "lag_336", "roll_24_mean", "roll_168_mean", "F_max", "F_min", "is_holiday"]


@lru_cache
def calendar(year):
    return holidays.Germany(years=[year], language="en_US")


def is_holiday(day):
    return int(day.date() in calendar(day.year))


def xgb_features(series, origins):
    """One shared feature row at local midnight per 24 hourly regressors."""
    values = series.to_numpy()
    past = values[origins[:, None] + np.arange(-168, 0)]
    days = series.index[0] + pd.to_timedelta(origins, unit="h")
    return pd.DataFrame({
        "hour": days.hour, "dow": days.dayofweek, "month": days.month,
        "weekofyear": days.isocalendar().week.to_numpy(dtype=int),
        **{f"lag_{lag}": values[origins-lag] for lag in (1, 24, 48, 168, 336)},
        "roll_24_mean": past[:, -24:].mean(axis=1), "roll_168_mean": past.mean(axis=1),
        "F_max": past.max(axis=1), "F_min": past.min(axis=1),
        "is_holiday": [is_holiday(day) for day in days],
    }, columns=COLUMNS)


def neural_features(series, origins, scaler, kmeans, train_days=None):
    x = scaler.transform(series.to_numpy()[:, None]).astype(np.float32).ravel()
    clock = series.index
    one_hot = lambda size, indices: np.eye(size, dtype=np.float32)[indices]
    flags = one_hot(2, [is_holiday(t) for t in clock])
    steps = np.column_stack([x, one_hot(7, clock.dayofweek), one_hot(24, clock.hour), flags])
    seq = steps[origins[:, None] + np.arange(-168, 0)]
    w = seq[..., 0]
    days = clock[0] + pd.to_timedelta(origins, unit="h")
    with threadpool_limits(limits=1):
        if train_days is not None:
            kmeans.fit(w[:train_days])
        centers = kmeans.cluster_centers_
        norms = np.linalg.norm(w, axis=1)[:, None] * np.linalg.norm(centers, axis=1)
        similarity = np.divide(w @ centers.T, norms, out=np.zeros_like(norms), where=norms > 0)
        q = np.column_stack([
            w.max(axis=1), w.min(axis=1), w.mean(axis=1),
            one_hot(7, days.dayofweek), one_hot(2, [is_holiday(d) for d in days]), similarity,
        ]).astype(np.float32)
    return seq, q


def inverse(scaler, y):
    return scaler.inverse_transform(y.reshape(-1, 1)).reshape(y.shape)


def fit_keras(x, y, n):
    import tensorflow as tf
    p = KERAS_PARAMS
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    model = tf.keras.Sequential([
        tf.keras.Input((168, 1)), tf.keras.layers.LSTM(p["units_1"], return_sequences=True),
        tf.keras.layers.Dropout(p["dropout"]), tf.keras.layers.LSTM(p["units_2"]), tf.keras.layers.Dense(24),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(p["learning_rate"]), loss="mse", metrics=["mae"])
    history = model.fit(
        x[:n], y[:n], validation_data=(x[n:], y[n:]), batch_size=p["batch_size"],
        epochs=p["max_epochs"], shuffle=False, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_mae", patience=p["patience"],
                                                     restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.5,
                                                        patience=5, min_lr=1e-5)],
    )
    return model, int(np.argmin(history.history["val_mae"])) + 1


def score(actual, predictions):
    if actual.shape != predictions.shape or not actual.size:
        raise ValueError("Misaligned hourly forecasts")
    if not np.isfinite(actual).all() or not np.isfinite(predictions).all() or actual.min() <= 0:
        raise ValueError("Invalid observations or predictions")
    err = predictions - actual
    return {"mae_mw": float(np.abs(err).mean()), "rmse_mw": float(np.sqrt((err**2).mean())),
            "mape_pct": float(100 * np.abs(err / actual).mean())}


def train(history, directory, validation_days=14):
    """Test labels are never passed here. Select exactly one challenger on validation."""
    import xgboost as xgb
    from torch_models import train_torch
    directory.mkdir()
    origins = np.arange(336, len(history), 24)
    n = len(origins) - validation_days
    if n < 20 or len(history) % 24:
        raise ValueError("Need complete days and adequate history")
    y = history.to_numpy()[origins[:, None] + np.arange(24)]
    validation = {}
    features = xgb_features(history, origins)
    for size in (11, 14):
        name = f"XGB-{size}"
        model = MultiOutputRegressor(xgb.XGBRegressor(
            **XGB_PARAMS, n_jobs=2), n_jobs=1)
        model.fit(features.iloc[:n, :size], y[:n])
        validation[name] = score(y[n:], model.predict(features.iloc[n:, :size]))
        joblib.dump(model, directory / f"{name}.joblib", compress=3)

    scaler = MinMaxScaler().fit(history.to_numpy()[:origins[n], None])
    kmeans = KMeans(n_clusters=20, init="random", n_init=10, random_state=SEED)
    seq, q = neural_features(history, origins, scaler, kmeans, n)
    joblib.dump(scaler, directory / "scaler.joblib")
    joblib.dump(kmeans, directory / "kmeans.joblib")
    targets = scaler.transform(y.reshape(-1, 1)).reshape(y.shape).astype(np.float32)
    model, epoch = fit_keras(seq[..., :1], targets, n)
    val_pred = inverse(scaler, model(seq[n:, :, :1], training=False).numpy())
    validation[LSTM] = dict(score(y[n:], val_pred), epoch=epoch)
    model.save(directory / "lstm_gloelecload.keras")
    print("Validation before PyTorch", validation, flush=True)
    for name in (HYBRID, PLAIN):
        pred, epoch = train_torch(seq, q, targets, n, directory, hybrid=name == HYBRID)
        validation[name] = dict(score(y[n:], inverse(scaler, pred)), epoch=epoch)
        print(name, validation[name], flush=True)
    return validation


class Predictor:
    """Load the selected version once, including its own training-time transforms."""
    def __init__(self, directory, name):
        self.name = name
        if name.startswith("XGB-"):
            self.model = joblib.load(directory / f"{name}.joblib")
            return
        self.scaler = joblib.load(directory / "scaler.joblib")
        self.kmeans = joblib.load(directory / "kmeans.joblib")
        if name == LSTM:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(directory / "lstm_gloelecload.keras", compile=False)
        else:
            from torch_models import load_torch
            self.model = load_torch(directory, name == HYBRID)

    def __call__(self, past):
        if len(past) != 336 or past.index[-1].hour != 23:
            raise ValueError("Expected 336 hours ending at 23:00")
        origins = np.array([336])
        if self.name.startswith("XGB-"):
            x = xgb_features(past, origins).iloc[:, :int(self.name.split("-")[1])]
            return self.model.predict(x).ravel()
        seq, q = neural_features(past, origins, self.scaler, self.kmeans)
        if self.name == LSTM:
            y = self.model(seq[..., :1], training=False).numpy()
        else:
            import torch
            inputs = [torch.from_numpy(seq)]
            if self.name == HYBRID:
                inputs.append(torch.from_numpy(q))
            with torch.no_grad():
                y = self.model(*inputs).numpy()
        return inverse(self.scaler, y).ravel()
