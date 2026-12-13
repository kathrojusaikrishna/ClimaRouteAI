from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

file = ROOT / "dataset/processed/weather_jan_jul_2024.csv"
df = pd.read_csv(file, parse_dates=["time"])

expected = pd.date_range(
    start="2024-01-01 00:00:00",
    end="2024-07-31 23:00:00",
    freq="h",
    tz="UTC"
)

print("Expected hours per point:", len(expected))

for point_id, group in df.groupby("point_id"):
    actual = pd.DatetimeIndex(group["time"])
    missing = expected.difference(actual)

    if len(missing) > 0:
        print(
            f"{point_id}: {len(missing)} missing hours"
        )
        print("Examples:", list(missing[:5]))