
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset/processed/ml"
MODEL_PATH = ROOT / "models/comfort_xgboost.pkl"

OUTPUT_DIR = ROOT / "reports/xgboost_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

saved = joblib.load(MODEL_PATH)

model = saved["model"]
features = saved["features"]

df = pd.read_csv(DATA_DIR / "test.csv")

X = df[features]
y = df["comfort_score"]

predictions = model.predict(X)

results = pd.DataFrame({
    "actual": y,
    "predicted": predictions,
    "profile_id": df["profile_id"],
    "apparent_temperature": df["apparent_temperature"],
    "precipitation": df["precipitation"],
    "preferred_temperature": df["preferred_temperature"],
    "heat_sensitivity": df["heat_sensitivity"],
    "cold_sensitivity": df["cold_sensitivity"]
})

results["error"] = results["actual"] - results["predicted"]
results["absolute_error"] = results["error"].abs()

print("\nXGBOOST ERROR ANALYSIS")
print("-" * 40)

print("MAE:", mean_absolute_error(y, predictions))
print("Maximum error:", results["absolute_error"].max())

print("\nTOP 20 WORST PREDICTIONS")

worst = results.nlargest(20, "absolute_error")

print(worst.to_string(index=False))

worst.to_csv(
    OUTPUT_DIR / "worst_predictions.csv",
    index=False
)

# Error by heat sensitivity
results["heat_group"] = pd.cut(
    results["heat_sensitivity"],
    bins=[0, 0.4, 0.7, 1.0],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

print("\nERROR BY HEAT SENSITIVITY")

print(
    results.groupby("heat_group", observed=False)
    ["absolute_error"]
    .agg(["mean", "max", "count"])
)

print("\nSaved to:", OUTPUT_DIR)
