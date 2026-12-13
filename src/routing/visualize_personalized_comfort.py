
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.comfort.predict_comfort import predict_comfort

WEATHER_PATH = PROJECT_ROOT / "dataset/live/warangal_weather_predictions.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports/comfort_maps"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROFILES = {
    "cold_sensitive": {
        "preferred_temperature": 27,
        "cold_sensitivity": 0.95,
        "heat_sensitivity": 0.2,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5,
    },
    "heat_sensitive": {
        "preferred_temperature": 21,
        "cold_sensitivity": 0.2,
        "heat_sensitivity": 0.95,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5,
    },
    "wind_sensitive": {
        "preferred_temperature": 25,
        "cold_sensitivity": 0.5,
        "heat_sensitivity": 0.5,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.95,
    },
}


def get_score(result):
    if isinstance(result, pd.DataFrame):
        return float(result.iloc[0]["comfort_score"])
    if isinstance(result, pd.Series):
        return float(result["comfort_score"])
    if isinstance(result, dict):
        return float(result["comfort_score"])
    return float(result)


weather = pd.read_csv(WEATHER_PATH)

for profile_name, preferences in PROFILES.items():

    scores = []

    for _, row in weather.iterrows():

        weather_data = {
            "apparent_temperature": row["apparent_temperature"],
            "precipitation": row["precipitation"],
            "wind_gusts_10m": row["wind_gusts_10m"],
        }

        scores.append(
            get_score(predict_comfort(weather_data, preferences))
        )

    weather["comfort_score"] = scores

    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(
        weather["longitude"],
        weather["latitude"],
        c=weather["comfort_score"],
        cmap="RdYlGn",
        s=110,
        edgecolors="black",
        linewidths=0.4,
    )

    plt.colorbar(
        scatter,
        ax=ax,
        label="Personalized Comfort Score"
    )

    ax.set_title(
        f"Warangal - {profile_name.replace('_', ' ').title()}"
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.25)

    output_path = OUTPUT_DIR / f"{profile_name}.png"

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved: {output_path}")

print("\nAll comfort maps generated.")
