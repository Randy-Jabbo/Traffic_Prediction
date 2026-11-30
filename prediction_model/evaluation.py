from pathlib import Path
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .preprocess import FEATURE_COLUMNS, chronological_split, prepare_data
except ImportError:
    from preprocess import FEATURE_COLUMNS, chronological_split, prepare_data

project_folder = Path(__file__).resolve().parent.parent


def evaluate_regression(model, X_test, y_test):
    predictions = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "r2": r2_score(y_test, predictions),
    }

    print("metrics:", metrics)
    return metrics, predictions


if __name__ == "__main__":
    saved_data = joblib.load(
        project_folder
        / "i8_traffic_app"
        / "random_forest_model_compressed.joblib"
    )

    if isinstance(saved_data, dict):
        if "model" not in saved_data:
            raise ValueError(
                f"Expected a 'model' key. Available keys: {list(saved_data.keys())}"
            )
        model = saved_data["model"]
    else:
        model = saved_data

    data = prepare_data(project_folder / "data" / "i8_west_2021.csv")
    train_df, test_df = chronological_split(data)

    features = list(model.feature_names_in_)

    metrics, predictions = evaluate_regression(
        model,
        test_df[features],
        test_df["flow"],
    )