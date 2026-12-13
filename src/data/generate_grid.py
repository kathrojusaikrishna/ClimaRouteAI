
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

latitudes = np.arange(8, 38, 1)
longitudes = np.arange(68, 98, 1)

grid = [
    {
        "latitude": lat,
        "longitude": lon
    }
    for lat in latitudes
    for lon in longitudes
]

df = pd.DataFrame(grid)

output = ROOT / "dataset/raw/india_grid.csv"

df.to_csv(output, index=False)

print("Grid generated successfully!")
print("Total candidate points:", len(df))
print(df.head())
print("Saved at:", output)
