
from pathlib import Path
from datetime import datetime

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

report = r"""
# ClimaRoute AI — Model Evaluation Report

## 1. Project Overview

ClimaRoute AI is a personalized weather-aware route recommendation
system designed to identify routes with more comfortable weather
conditions.

The current experiments evaluate:
- Apparent temperature forecasting
- Wind speed forecasting
- Wind gust forecasting
- Rainfall event classification
- Rainfall amount prediction
- Personalized weather comfort scoring

Historical weather data was collected from Open-Meteo for 289
Indian grid locations during 2024.

The forecasting experiments use chronological train, validation,
and test splits. The test period is November–December 2024.

---

## 2. Apparent Temperature Forecasting

**Model:** Single-output LSTM

**Input:** Previous 24 hours of weather observations.

**Target:** Next-hour apparent temperature.

| Metric | LSTM | Persistence |
|---|---:|---:|
| MAE (°C) | 0.5681 | 0.9923 |
| RMSE (°C) | 0.7873 | 1.3588 |
| R² | 0.9961 | 0.9884 |

MAE improvement over persistence: 42.75%.

The LSTM provides a substantial improvement over the persistence
baseline for next-hour apparent temperature prediction.

---

## 3. Multi-output Weather Forecasting

**Model:** Multi-output LSTM

**Input:** Previous 24 hours of weather observations.

**Targets:** Apparent temperature, wind speed, wind gusts,
precipitation, and relative humidity.

### Test results

| Target | LSTM MAE | Persistence MAE |
|---|---:|---:|
| Apparent temperature (°C) | 0.6064 | 0.9923 |
| Wind speed (km/h) | 1.1536 | 1.2083 |
| Wind gusts (km/h) | 1.4169 | 2.0239 |
| Precipitation (mm) | 0.0546 | 0.0373 |
| Relative humidity (%) | 4.5606 | 3.9150 |

### Interpretation

- Apparent temperature: LSTM outperforms persistence.
- Wind speed: modest improvement.
- Wind gusts: meaningful improvement.
- Precipitation: LSTM has higher MAE than persistence.
- Relative humidity: LSTM has higher MAE than persistence.

The multi-output model should not be assumed to perform equally
well across all weather variables.

---

## 4. Rainfall Prediction

### Architecture

Two-stage XGBoost pipeline:

1. XGBoost classifier predicts whether rainfall will occur.
2. XGBoost regressor estimates rainfall amount.

Rain event definition: next-hour precipitation >= 0.1 mm.

Selected pipeline threshold: 0.95.

### Test classification metrics

| Metric | Result |
|---|---:|
| PR-AUC | 0.7412 |
| Precision | 0.8943 |
| Recall | 0.3697 |
| F1-score | 0.5232 |

### Complete pipeline test results

| Metric | XGBoost pipeline | Persistence |
|---|---:|---:|
| MAE (mm) | 0.03233 | 0.03763 |
| RMSE (mm) | 0.32688 | 0.35542 |
| R² | 0.30535 | 0.17874 |

MAE improvement over persistence: 14.09%.

### Interpretation

The complete rainfall pipeline outperforms persistence in
rainfall amount MAE and RMSE.

However, the classifier has relatively low recall. It misses
many actual rainfall events.

The threshold of 0.95 prioritizes rainfall amount MAE rather
than rainfall event detection.

---

## 5. Personalized Comfort Prediction

**Model:** XGBoost

The comfort model estimates a personalized weather comfort
score from weather conditions and user preferences.

Synthetic training labels were generated using a heuristic
comfort-scoring function.

### Profile-level evaluation

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 3.4660 | 5.4609 | 0.9373 |
| XGBoost V1 | 2.7142 | 3.8328 | 0.9691 |
| XGBoost V2 | 0.3885 | 0.5781 | 0.9993 |

### Additional XGBoost V2 evaluation

| Split | MAE | RMSE | R² |
|---|---:|---:|---:|
| Weather split | 0.1992 | 0.2976 | 0.9998 |
| Combined split | 0.3855 | 0.5843 | 0.9993 |

### Important limitation

The comfort labels are synthetic and originate from the
heuristic scoring function.

High evaluation metrics demonstrate the model's ability to
reproduce those labels. They do not establish real-world
human comfort prediction accuracy.

Real user feedback is required for meaningful validation.

---

## 6. Current Model Selection

| Component | Current candidate | Assessment |
|---|---|---|
| Apparent temperature | Single-output LSTM | Strong candidate |
| Wind speed | Multi-output LSTM | Modest improvement |
| Wind gusts | Multi-output LSTM | Strong candidate |
| Rainfall event | XGBoost classifier | High precision, low recall |
| Rainfall amount | XGBoost regressor | Useful conditional estimator |
| Comfort score | XGBoost V2 | Synthetic-label validation only |

---

## 7. Limitations

1. Historical dataset covers 2024 only.
2. Evaluation uses known grid locations.
3. Weather forecasting is currently evaluated at a one-hour horizon.
4. Seasonal distribution shift affects rainfall prediction.
5. Rainfall classification has low recall at the selected threshold.
6. Comfort model uses synthetic rather than human-labelled data.
7. No independent real-world comfort validation has been completed.
8. Operational forecast integration has not yet been evaluated.

---

## 8. Next Development Steps

1. Integrate weather predictions with the personalized comfort model.
2. Validate predictions against independent future observations.
3. Integrate weather conditions with candidate route segments.
4. Develop a route comfort aggregation and optimization strategy.
5. Evaluate route recommendations against distance-only baselines.
6. Collect real user comfort feedback.

---

## 9. Conclusion

The experiments show promising results for next-hour apparent
temperature and wind gust forecasting.

The rainfall pipeline improves overall rainfall amount
prediction over persistence, although event recall remains
a limitation.

The personalized comfort model successfully reproduces its
synthetic heuristic labels, but requires real-world validation.

These models provide an experimental foundation for the
weather-aware route recommendation system.
"""

output_file = REPORT_DIR / "model_evaluation_report.md"

with open(output_file, "w", encoding="utf-8") as file:
    file.write(report.strip() + "\n")

print("Evaluation report generated successfully.")
print(f"Location: {output_file.resolve()}")
print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
