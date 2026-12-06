from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

results_dir = PROJECT_ROOT / "results" / "knn"
output_dir = results_dir
output_dir.mkdir(parents=True, exist_ok=True)

predictions = pd.read_csv(results_dir / "predictions.csv", parse_dates=["timestamp"])

# Select one 24-hour section of the testing set to plot
section_length = 288
plot_data = predictions.iloc[:section_length].copy()

# Actual versus predicted traffic flow
plt.figure(figsize=(12, 5))
plt.plot(plot_data["timestamp"], plot_data["actual_flow"], label="Actual flow")
plt.plot(plot_data["timestamp"], plot_data["predicted_flow"], label="Predicted flow")
plt.xlabel("Time")
plt.ylabel("Vehicles per five-minute interval")
plt.title("KNN: Actual versus Predicted Traffic Flow")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "knn_actual_vs_predicted.png", dpi=300)
plt.close()

