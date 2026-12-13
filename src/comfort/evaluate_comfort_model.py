
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/comfort_random_forest.pkl"
TEST_PATH = ROOT / "dataset/processed/ml/test.csv"

OUTPUT_DIR = ROOT / "reports/model_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

saved = joblib.load(MODEL_PATH)

model = saved["model"]
features = saved["features"]

df = pd.read_csv(TEST_PATH)

X = df[features]
y_actual = df["comfort_score"]

y_pred = model.predict(X)

results = pd.DataFrame({
    "actual": y_actual,
    "predicted": y_pred
})

results["error"] = results["actual"] - results["predicted"]
results["absolute_error"] = results["error"].abs()

print("\nPREDICTION ANALYSIS")
print("-" * 40)

print("Average absolute error:", results["absolute_error"].mean())
print("Maximum absolute error:", results["absolute_error"].max())

print("\nERROR DISTRIBUTION")
print(results["error"].describe())

# Actual vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(results["actual"], results["predicted"], alpha=0.3)
plt.plot([0, 100], [0, 100], linestyle="--")
plt.xlabel("Actual Comfort Score")
plt.ylabel("Predicted Comfort Score")
plt.title("Actual vs Predicted Comfort Scores")
plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png")
plt.close()

# Prediction error distribution
plt.figure(figsize=(8, 6))
plt.hist(results["error"], bins=40)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Prediction Error Distribution")
plt.savefig(OUTPUT_DIR / "error_distribution.png")
plt.close()

results.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

# Identify the 20 largest prediction errors

results["profile_id"] = df["profile_id"].values
results["apparent_temperature"] = df["apparent_temperature"].values
results["precipitation"] = df["precipitation"].values
results["wind_gusts_10m"] = df["wind_gusts_10m"].values
results["preferred_temperature"] = df["preferred_temperature"].values
results["heat_sensitivity"] = df["heat_sensitivity"].values

worst_predictions = results.reindex(
    results["absolute_error"].sort_values(
        ascending=False
    ).index
).head(20)

print("\nTOP 20 WORST PREDICTIONS")
print("-" * 60)

print(worst_predictions.to_string(index=False))

worst_predictions.to_csv(
    OUTPUT_DIR / "worst_predictions.csv",
    index=False
)

# Error by actual comfort-score range
results["score_range"] = pd.cut(
    results["actual"],
    bins=[0, 40, 60, 80, 100],
    labels=["0-40", "40-60", "60-80", "80-100"],
    include_lowest=True
)

print("\nERROR BY COMFORT RANGE")

print(
    results.groupby("score_range", observed=False)
    ["absolute_error"]
    .agg(["mean", "max", "count"])
)

print("\nSaved evaluation plots and predictions to:")
print(OUTPUT_DIR)
