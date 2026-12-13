
from pathlib import Path

import joblib
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset/processed/ml"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

FEATURES = [
    "apparent_temperature",
    "precipitation",
    "wind_gusts_10m",
    "preferred_temperature",
    "cold_sensitivity",
    "heat_sensitivity",
    "rain_sensitivity",
    "wind_gust_sensitivity",
    "temperature_difference",
    "cold_effect",
    "heat_effect"
]

TARGET = "comfort_score"

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

model = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

print("Training XGBoost...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\nXGBOOST EVALUATION")
print("-" * 40)

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

joblib.dump(
    {"model": model, "features": FEATURES},
    MODEL_DIR / "comfort_xgboost_v2.pkl"
)

print("\nXGBoost V2 model saved!")
