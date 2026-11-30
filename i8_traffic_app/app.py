from datetime import date, datetime, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from i8_traffic_app.predictor import FEATURES, prepare_history, validate_bundle

st.set_page_config(page_title="I-8 West | Traffic Predictor", page_icon="🚘", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1160px; padding-top: 2.5rem;}
[data-testid="stMetric"] {background: var(--secondary-background-color); border: 1px solid var(--text-color);
border-radius: 14px; padding: 18px;}
h1 {letter-spacing: -0.04em;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path, modified):
    return validate_bundle(joblib.load(path))


st.caption("COMPE 510  /  MACHINE LEARNING APPLICATION")
st.title("I-8 West Traffic Predictor")
st.write("Estimate vehicles per five-minute interval using recent traffic history.")

with st.sidebar:
    st.header("Project model")
    st.write("Random Forest Regression")
    st.caption("Intended location: I-8 west near SDSU, station 1108333. Use the model trained for this station.")
    st.info("Predicts vehicle flow, not speed, travel time, or a congestion rating.")
    st.caption("The model uses earlier traffic measurements to predict flow at a selected timestamp. This is a five-minute-ahead forecast from its latest input, not a 15-minute-ahead model.")

model_path = Path(__file__).parent / "random_forest_model.joblib"
if not model_path.exists():
    st.warning("Add random_forest_model.joblib to the same folder as app.py, then refresh.")
    st.code('joblib.dump({"model": model, "features": features}, "random_forest_model.joblib")', language="python")
    st.write("Run this save command after training your Random Forest model. The app does not train a new model.")
    st.stop()

try:
    model = load_model(str(model_path), model_path.stat().st_mtime_ns)
except Exception as error:
    st.error(f"Could not load the saved model: {error}")
    st.caption("Use the same scikit-learn version that you used for training, and only load your own trusted model file.")
    st.stop()

st.success("Saved model loaded. Ready to predict.")
manual, batch, about = st.tabs(["Single prediction", "Upload & compare", "How it works"])

with manual:
    st.subheader("Choose the interval to predict")
    st.caption("Use the same local clock as your training dataset. Counts below are vehicles per five-minute interval.")
    with st.form("prediction"):
        left, right = st.columns(2)
        target_date = left.date_input("Prediction date", value=date(2021, 10, 1))
        target_time = right.time_input("Interval start time", value=time(8, 0), step=300)
        target = pd.Timestamp(datetime.combine(target_date, target_time))
        st.write("Historical measurements relative to the selected interval:")
        a, b = st.columns(2)
        lag1 = a.number_input("5 minutes earlier", min_value=0.0, value=250.0, step=1.0)
        lag12 = b.number_input("1 hour earlier", min_value=0.0, value=220.0, step=1.0)
        lag288 = a.number_input("24 hours earlier", min_value=0.0, value=245.0, step=1.0)
        rolling = b.number_input("Average of the previous 12 intervals", min_value=0.0, value=235.0, step=1.0)
        submitted = st.form_submit_button("Predict traffic flow", type="primary")
    st.caption("Initial field values are examples, not live measurements. The rolling average covers the 12 intervals immediately before the target timestamp.")
    if submitted:
        if target.minute % 5 or target.second:
            st.error("Choose a time on a five-minute boundary.")
        else:
            row = pd.DataFrame([{
                "hour": target.hour, "day_of_week": target.dayofweek,
                "month": target.month, "is_weekend": int(target.dayofweek >= 5),
                "flow_lag_1": lag1, "flow_lag_12": lag12,
                "flow_lag_288": lag288, "rolling_mean_12": rolling,
            }])[FEATURES]
            prediction = float(model.predict(row)[0])
            first, second = st.columns(2)
            first.metric("Predicted vehicles / 5 min", f"{prediction:,.1f}")
            second.metric("Change from previous interval", f"{prediction - lag1:+,.1f} vehicles")
            st.write(f"Prediction for the interval beginning **{target:%A, %B %d, %Y at %H:%M}**.")
            st.bar_chart(pd.DataFrame({"Vehicles / 5 min": [lag1, prediction]}, index=["Previous interval", "Prediction"]))
            output = row.copy()
            output.insert(0, "timestamp", target)
            output["predicted_flow"] = prediction
            st.download_button("Download this prediction", output.to_csv(index=False), "traffic_prediction.csv", "text/csv")

with batch:
    st.subheader("Replay historical traffic")
    st.write("Upload i8_west_2021.csv with timestamp and flow columns. Include at least 25 hours so the app can calculate the previous-day feature.")
    uploaded = st.file_uploader("Traffic measurements", type=["csv"])
    scope = st.radio("Records to evaluate", ["Last 20% of usable records", "All usable records"], horizontal=True)
    st.caption("The last 20% matches the training script's test split only when you upload the identical full CSV and use the same saved model. Each prediction uses actual earlier measurements, not recursive forecasts.")
    if uploaded is not None:
        try:
            prepared = prepare_history(uploaded)
            if prepared.empty:
                st.warning("No complete examples remain. Supply more than a day of valid history, including the previous hour and previous day for each prediction.")
            else:
                evaluated = prepared.iloc[int(len(prepared) * 0.8):] if scope.startswith("Last") else prepared
                result = evaluated[["flow"]].rename(columns={"flow": "actual_flow"}).copy()
                result["predicted_flow"] = model.predict(evaluated[FEATURES])
                result["absolute_error"] = abs(result["actual_flow"] - result["predicted_flow"])
                a, b, c, d = st.columns(4)
                a.metric("Evaluated intervals", f"{len(result):,}")
                b.metric("MAE · vehicles / 5 min", f"{mean_absolute_error(result.actual_flow, result.predicted_flow):.2f}")
                c.metric("RMSE · vehicles / 5 min", f"{np.sqrt(mean_squared_error(result.actual_flow, result.predicted_flow)):.2f}")
                score = r2_score(result.actual_flow, result.predicted_flow) if len(result) > 1 else np.nan
                d.metric("R²", f"{score:.4f}" if np.isfinite(score) else "N/A")
                st.caption("These are computed on your uploaded records; they are not automatically an independent test of the model.")
                st.write("Actual vs. predicted flow — latest 288 evaluated intervals (up to one day, if continuous)")
                st.line_chart(result[["actual_flow", "predicted_flow"]].tail(288))
                st.dataframe(result.tail(50), use_container_width=True)
                st.download_button("Download all predictions", result.to_csv(), "traffic_batch_predictions.csv", "text/csv")
        except Exception as error:
            st.error(f"Could not process this CSV: {error}")

with about:
    st.subheader("From traffic history to a prediction")
    st.write("The model combines time of day, weekday, month, a weekend indicator, three earlier flow measurements, and a rolling average. It averages predictions from its decision trees to estimate traffic flow.")
    st.write("For an 08:00 target, inputs include 07:55, 07:00, the previous day's 08:00, and the average of 07:00 through 07:55. No 08:00 actual flow is used as an input.")
    st.write("CSV processing sorts timestamps, retains the first duplicate, restores missing five-minute intervals, and removes examples with missing or invalid measurements. Zero counts are kept. No missing values are replaced with fabricated traffic counts.")
    if hasattr(model, "feature_importances_"):
        st.subheader("What this saved model uses most")
        importance = pd.Series(model.feature_importances_, index=FEATURES, name="Relative importance")
        st.bar_chart(importance.sort_values(ascending=False))
        st.caption("Feature importance describes this model's use of each input. It does not indicate causation or prediction confidence.")
    st.caption("A 2021 model is a historical class demonstration. It is not a live freeway service. Document AI assistance and review all code with your team before submission.")
