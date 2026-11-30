import joblib

model = joblib.load("i8_traffic_app/random_forest_model.joblib")

print(type(model))

joblib.dump(
    model,
    "i8_traffic_app/random_forest_model_compressed.joblib",
    compress=("xz", 3)
)