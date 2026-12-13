
import geopandas as gpd
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Load candidate grid
grid = pd.read_csv(
    ROOT / "dataset/raw/india_grid.csv"
)

# Convert coordinates into GeoDataFrame
points = gpd.GeoDataFrame(
    grid,
    geometry=gpd.points_from_xy(
        grid["longitude"],
        grid["latitude"]
    ),
    crs="EPSG:4326"
)

# Load India's boundary
india = gpd.read_file(
    ROOT / "dataset/raw/india_boundary.geojson"
)

# Ensure matching coordinate systems
india = india.to_crs("EPSG:4326")

# Combine all boundary geometries
boundary = india.geometry.union_all()

# Keep points inside India
filtered = points[
    points.geometry.within(boundary)
].copy()

# Remove geometry column
filtered = filtered.drop(columns="geometry")

# Save filtered coordinates
output = ROOT / "dataset/raw/india_filtered_grid.csv"

filtered.to_csv(output, index=False)

print("\nFiltering completed!")
print("Original points:", len(grid))
print("Filtered points:", len(filtered))
print("\nSample coordinates:")
print(filtered.head())

print("\nSaved at:", output)
