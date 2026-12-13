
import sys
from pathlib import Path

import osmnx as ox
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = PROJECT_ROOT / "dataset/processed/warangal_road_network.graphml"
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

sys.path.insert(0, str(PROJECT_ROOT))
from src.comfort.predict_comfort import predict_comfort


def get_score(result):
    if isinstance(result, pd.DataFrame):
        return float(result.iloc[0]["comfort_score"])
    if isinstance(result, pd.Series):
        return float(result["comfort_score"])
    if isinstance(result, dict):
        return float(result["comfort_score"])
    return float(result)


G = ox.load_graphml(GRAPH_PATH)
edges = ox.graph_to_gdfs(G, nodes=False)

weather = pd.read_csv(WEATHER_PATH)

for name, preferences in PROFILES.items():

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

    fig, ax = plt.subplots(figsize=(12, 10))

    # Draw actual road network
    edges.plot(
        ax=ax,
        color="lightgray",
        linewidth=0.35,
        alpha=0.65,
    )

    # Draw personalized weather cells
    scatter = ax.scatter(
        weather["longitude"],
        weather["latitude"],
        c=weather["comfort_score"],
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        s=130,
        edgecolors="black",
        linewidths=0.5,
        zorder=3,
    )

    plt.colorbar(
        scatter,
        ax=ax,
        label="Personalized Comfort Score"
    )

    ax.set_title(f"Warangal Road Network - {name.replace('_', ' ').title()}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    output = OUTPUT_DIR / f"{name}_roads.png"

    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()

    print(f"Saved: {output}")

print("\nAll road-overlay maps generated.")
