
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset/processed/ml"
MODEL_PATH = ROOT / "models/comfort_xgboost_v2.pkl"

OUTPUT_DIR = ROOT / "reports/xgboost_v2_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

saved = joblib.load(MODEL_PATH)

model = saved["model"]
features = saved["features"]

df = pd.read_csv(DATA_DIR / "test.csv")

predictions = model.predict(df[features])

results = pd.DataFrame({
    "actual": df["comfort_score"],
    "predicted": predictions,
    "profile_id": df["profile_id"],
    "apparent_temperature": df["apparent_temperature"],
    "preferred_temperature": df["preferred_temperature"],
    "heat_sensitivity": df["heat_sensitivity"],
    "cold_sensitivity": df["cold_sensitivity"]
})

results["error"] = results["actual"] - results["predicted"]
results["absolute_error"] = results["error"].abs()

print("\nXGBOOST V2 ERROR ANALYSIS")
print("-" * 40)

print("MAE:", mean_absolute_error(
    results["actual"],
    results["predicted"]
))

print("Maximum error:", results["absolute_error"].max())

print("\nERROR BY HEAT SENSITIVITY")

results["heat_group"] = pd.cut(
    results["heat_sensitivity"],
    bins=[0, 0.4, 0.7, 1.0],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

print(
    results.groupby("heat_group", observed=False)
    ["absolute_error"]
    .agg(["mean", "max", "count"])
)

print("\nP077 ERROR ANALYSIS")

p077 = results[results["profile_id"] == "P077"]

if not p077.empty:
    print(p077["absolute_error"].describe())
else:
    print("P077 not present in test data.")

print("\nTOP 10 WORST PREDICTIONS")

print(
    results.nlargest(10, "absolute_error")
    .to_string(index=False)
)

results.to_csv(
    OUTPUT_DIR / "all_predictions.csv",
    index=False
)

print("\nSaved to:", OUTPUT_DIR)
