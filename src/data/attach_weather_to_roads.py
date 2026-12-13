
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_FILE = PROJECT_ROOT / "dataset/processed/warangal_node_weather_mapping.csv"
PREDICTIONS_FILE = PROJECT_ROOT / "dataset/live/warangal_weather_predictions.csv"
CELLS_FILE = PROJECT_ROOT / "dataset/live/warangal_unique_weather_cells.csv"
OUTPUT_FILE = PROJECT_ROOT / "dataset/processed/warangal_nodes_with_weather.csv"

print("Loading node mapping...")
mapping = pd.read_csv(MAPPING_FILE)

print("Loading weather predictions...")
predictions = pd.read_csv(PREDICTIONS_FILE)

print("Loading weather cells...")
cells = pd.read_csv(CELLS_FILE)

# Match prediction coordinates to the unique weather-cell coordinates.
prediction_coords = predictions[["latitude", "longitude"]].to_numpy()
cell_coords = cells[["returned_latitude", "returned_longitude"]].to_numpy()

tree = cKDTree(cell_coords)
distances, indices = tree.query(prediction_coords, k=1)

# Coordinates should match closely; reject unexpected mismatches.
if np.any(distances > 0.0001):
    raise ValueError(
        f"Some prediction coordinates do not match weather cells. "
        f"Maximum coordinate difference: {distances.max()}"
    )

predictions["weather_cell_id"] = (
    cells.iloc[indices]["weather_cell_id"].to_numpy()
)

if predictions["weather_cell_id"].duplicated().any():
    raise ValueError("Duplicate weather-cell predictions found.")

# Attach weather predictions to every road node.
nodes = mapping.merge(
    predictions.drop(columns=["latitude", "longitude"]),
    on="weather_cell_id",
    how="left",
    validate="many_to_one"
)

if nodes["comfort_score"].isna().any():
    missing = nodes["comfort_score"].isna().sum()
    raise ValueError(f"{missing} road nodes have missing weather predictions.")

nodes.to_csv(OUTPUT_FILE, index=False)

print("\n========== NODE WEATHER SUMMARY ==========")
print("Road nodes:", len(nodes))
print("Weather cells matched:", predictions["weather_cell_id"].nunique())
print("Nodes with weather:", nodes["comfort_score"].notna().sum())

print("\nComfort score statistics:")
print(nodes["comfort_score"].describe())

print("\nSaved:", OUTPUT_FILE)
