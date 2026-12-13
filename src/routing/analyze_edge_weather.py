
import osmnx as ox
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT / "dataset/processed/"
    "warangal_weather_road_network.graphml"
)

G = ox.load_graphml(GRAPH_FILE)

edges = ox.graph_to_gdfs(G, nodes=False)

columns = [
    "comfort_score",
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "rain_probability"
]

print("\n========== EDGE WEATHER ANALYSIS ==========")

for column in columns:

    values = pd.to_numeric(
        edges[column],
        errors="coerce"
    )

    print(f"\n{column}")
    print(values.describe())

print("\nUnique comfort scores:",
      edges["comfort_score"].nunique())

print("\nUnique apparent temperatures:",
      edges["apparent_temperature"].nunique())

print("\nUnique wind gust values:",
      edges["wind_gusts_10m"].nunique())

print("\n========== ANALYSIS COMPLETED ==========")
