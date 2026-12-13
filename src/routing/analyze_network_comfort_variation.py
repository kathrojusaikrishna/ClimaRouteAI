
import networkx as nx
import osmnx as ox
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "dataset/processed/warangal_weather_road_network.graphml"

G = ox.load_graphml(GRAPH_FILE)

records = []

for u, v, key, data in G.edges(keys=True, data=True):

    records.append({
        "comfort": float(data["comfort_score"]),
        "apparent_temperature": float(data["apparent_temperature"]),
        "wind_speed": float(data["wind_speed_10m"]),
        "wind_gusts": float(data["wind_gusts_10m"]),
        "precipitation": float(data["precipitation"])
    })

df = pd.DataFrame(records)

print("\n========== NETWORK COMFORT DISTRIBUTION ==========")

print(df["comfort"].describe().round(4))

print("\n========== COMFORT FREQUENCY ==========")

print(
    df["comfort"]
    .round(2)
    .value_counts()
    .head(15)
    .to_string()
)

print("\n========== WEATHER VARIATION ==========")

print(
    df[
        [
            "apparent_temperature",
            "wind_speed",
            "wind_gusts",
            "precipitation"
        ]
    ].describe().round(3).to_string()
)

print("\n========== UNIQUE VALUES ==========")

for column in df.columns:
    print(column, ":", df[column].nunique())

print("\n========== COMPLETED ==========")
