I-8 WEST TRAFFIC PREDICTOR

1. Unzip this folder and put your existing random_forest_model.joblib next
   to app.py. The bundle must contain {"model": model, "features": features}
   as saved in the Random Forest training script from this conversation.
   Only use a trusted joblib file you created yourself.
2. Open Terminal in this folder. Use the SAME Python environment and
   scikit-learn version that trained your model. Then run:

   python3 -m pip install -r requirements.txt
   python3 -m streamlit run app.py

   If your existing environment already has pandas, numpy, joblib, and
   scikit-learn, you can install just Streamlit instead:
   python3 -m pip install streamlit

3. In Single prediction, select the TARGET interval and enter historical
   counts. The default values are examples. Click Predict traffic flow.
4. In Upload & compare, upload the original i8_west_2021.csv containing
   timestamp,flow. Use the identical full-year CSV and Last 20% to reproduce
   the original Random Forest evaluation. Uploading a shortened CSV changes
   the test split. Scores from training records are not independent test scores.

This app does not include or retrain your saved model and contains no real
traffic data. Input feature order, rolling mean, missing-data handling, and
chronological split match the supplied Random Forest training program.

Forecast timing: features are historical relative to a target timestamp.
The newest input is target minus five minutes. The model predicts the flow
at the target interval, NOT 15 minutes ahead and NOT speed or congestion.
Each flow value is vehicles per five-minute interval. Predicting requires
recent measurements; a date and time alone are not enough.

Raw CSVs must use naive local timestamps on five-minute boundaries. Invalid
timestamps and timezone-aware values are rejected. Duplicates keep their
first observation. Missing intervals stay missing. Negatives, nonnumeric
values, infinity, and missing counts are removed only after feature creation.
Zero flow values are kept. At most one year's span can be uploaded at once.

Manual predictions can target other dates, but a model trained on 2021 is
not validated for present-day traffic. No confidence interval is claimed.

For your report: document how AI helped create this application, explain
the features, and demonstrate your understanding as required by the course.
