
import osmnx as ox
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_road_network.graphml"
)

WEATHER_FILE = (
    PROJECT_ROOT
    / "dataset/live/warangal_weather_predictions.csv"
)

print("\n========== WEATHER COVERAGE CHECK ==========")

G = ox.load_graphml(GRAPH_FILE)
weather = pd.read_csv(WEATHER_FILE)

# Graph coordinates
nodes = pd.DataFrame.from_dict(
    dict(G.nodes(data=True)),
    orient="index"
)

nodes["y"] = pd.to_numeric(nodes["y"])
nodes["x"] = pd.to_numeric(nodes["x"])

# Weather coordinates
lat_col = "latitude"
lon_col = "longitude"

weather[lat_col] = pd.to_numeric(weather[lat_col])
weather[lon_col] = pd.to_numeric(weather[lon_col])

weather_cells = weather[
    [lat_col, lon_col]
].drop_duplicates()

print("\nROAD GRAPH")
print("Nodes:", len(nodes))
print("Latitude:", nodes["y"].min(), "to", nodes["y"].max())
print("Longitude:", nodes["x"].min(), "to", nodes["x"].max())

print("\nWEATHER DATA")
print("Prediction rows:", len(weather))
print("Unique weather cells:", len(weather_cells))
print("Latitude:", weather_cells[lat_col].min(), "to", weather_cells[lat_col].max())
print("Longitude:", weather_cells[lon_col].min(), "to", weather_cells[lon_col].max())

# Bounding rectangle check
inside = (
    nodes["y"].between(
        weather_cells[lat_col].min(),
        weather_cells[lat_col].max()
    )
    &
    nodes["x"].between(
        weather_cells[lon_col].min(),
        weather_cells[lon_col].max()
    )
)

print("\nBOUNDING BOX COVERAGE")
print("Nodes inside:", int(inside.sum()))
print("Nodes outside:", int((~inside).sum()))
print("Coverage percentage:", round(inside.mean() * 100, 2), "%")

print("\n========== CHECK COMPLETED ==========")
