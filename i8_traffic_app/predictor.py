"""Feature preparation matching the Random Forest training script."""
import numpy as np
import pandas as pd

FEATURES = [
    "hour", "day_of_week", "month", "is_weekend",
    "flow_lag_1", "flow_lag_12", "flow_lag_288", "rolling_mean_12",
]


def prepare_history(source):
    data = pd.read_csv(source)
    if not {"timestamp", "flow"}.issubset(data.columns):
        raise ValueError("CSV must contain timestamp and flow columns.")
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    if data["timestamp"].isna().any():
        raise ValueError("Some timestamps are invalid. Use YYYY-MM-DD HH:MM:SS.")
    if data["timestamp"].dt.tz is not None:
        raise ValueError("Use local timestamps without a timezone, as in the training CSV.")
    if (data["timestamp"].dt.minute.mod(5).ne(0)
            | data["timestamp"].dt.second.ne(0)
            | data["timestamp"].dt.microsecond.ne(0)).any():
        raise ValueError("Timestamps must fall on five-minute boundaries, such as 08:00 or 08:05.")
    data = data.set_index("timestamp").sort_index()
    data = data[~data.index.duplicated(keep="first")]
    if data.empty:
        raise ValueError("The CSV has no measurements.")
    if data.index.max() - data.index.min() > pd.Timedelta(days=366):
        raise ValueError("Upload at most one year of measurements at a time.")
    data = data[["flow"]].asfreq("5min")
    data["flow"] = pd.to_numeric(data["flow"], errors="coerce")
    data["flow"] = data["flow"].replace([np.inf, -np.inf], np.nan)
    data.loc[data["flow"] < 0, "flow"] = np.nan
    data["hour"] = data.index.hour
    data["day_of_week"] = data.index.dayofweek
    data["month"] = data.index.month
    data["is_weekend"] = (data.index.dayofweek >= 5).astype(int)
    data["flow_lag_1"] = data["flow"].shift(1)
    data["flow_lag_12"] = data["flow"].shift(12)
    data["flow_lag_288"] = data["flow"].shift(288)
    data["rolling_mean_12"] = data["flow"].shift(1).rolling(12).mean()
    return data.dropna(subset=FEATURES + ["flow"])


def validate_bundle(bundle):
    if not isinstance(bundle, dict) or not {"model", "features"}.issubset(bundle):
        raise ValueError("Expected the model bundle saved by random_forest.py: model and features.")
    if list(bundle["features"]) != FEATURES:
        raise ValueError("This app expects the eight features in the Random Forest training script. Retrain with that script or update the app to match your model.")
    if not callable(getattr(bundle["model"], "predict", None)):
        raise ValueError("The bundle does not contain a prediction model.")
    return bundle["model"]
