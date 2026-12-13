
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.spatial.distance import pdist

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRID_FILE = (
    PROJECT_ROOT
    / "dataset/live/warangal_live_weather.csv"
)

CELLS_FILE = (
    PROJECT_ROOT
    / "dataset/live/warangal_unique_weather_cells.csv"
)

print("Loading weather grid...")
grid = pd.read_csv(GRID_FILE)

cells = pd.read_csv(CELLS_FILE)

print("\n========== GRID COVERAGE ==========")

print("Requested weather records:", len(grid))
print("Unique requested coordinates:",
      grid[["requested_latitude", "requested_longitude"]]
      .drop_duplicates().shape[0]
      if {"requested_latitude", "requested_longitude"}.issubset(grid.columns)
      else "Requested coordinate columns unavailable")

print("Unique returned weather cells:", len(cells))

# Calculate approximate distances between returned cells.
coords = cells[
    ["returned_latitude", "returned_longitude"]
].to_numpy()

lat_factor = 111.32
lon_factor = 111.32 * np.cos(np.radians(17.85))

metric_coords = np.column_stack([
    coords[:, 0] * lat_factor,
    coords[:, 1] * lon_factor
])

distances = pdist(metric_coords)

print("\n========== WEATHER CELL SPACING ==========")

print("Minimum spacing (km):", round(distances.min(), 3))
print("Mean pairwise spacing (km):", round(distances.mean(), 3))

# Nearest-neighbor distance for each weather cell.
from scipy.spatial import cKDTree

tree = cKDTree(metric_coords)

nearest_distances, _ = tree.query(metric_coords, k=2)

nearest = nearest_distances[:, 1]

print("\nNearest-neighbor statistics (km):")
print(pd.Series(nearest).describe())

print("\n========== COORDINATE BOUNDS ==========")

print("North:", cells["returned_latitude"].max())
print("South:", cells["returned_latitude"].min())
print("East:", cells["returned_longitude"].max())
print("West:", cells["returned_longitude"].min())

print("\nGrid analysis completed.")
