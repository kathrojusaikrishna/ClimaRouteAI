from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "dataset/raw/grid_weather/2024"
OUTPUT_DIR = ROOT / "dataset/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_data = []

for month in range(1, 13):
    folder = INPUT_DIR / f"{month:02d}"

    print(f"Loading month {month:02d}...")

    for file in sorted(folder.glob("point_*.csv")):
        df = pd.read_csv(file)

        # Extract point ID from filename
        df["point_id"] = file.stem

        all_data.append(df)

combined = pd.concat(all_data, ignore_index=True)

combined["time"] = pd.to_datetime(
    combined["time"], utc=True
)

combined = combined.sort_values(
    ["point_id", "time"]
).reset_index(drop=True)

OUTPUT_FILE = OUTPUT_DIR / "weather_2024.csv"

combined.to_csv(OUTPUT_FILE, index=False)

print("\nDataset successfully combined!")
print("Shape:", combined.shape)
print("Unique points:", combined["point_id"].nunique())
print("Date range:", combined["time"].min(), "to", combined["time"].max())
print("Missing values:", combined.isnull().sum().sum())
print("Duplicate records:", combined.duplicated(["point_id", "time"]).sum())
print("Saved to:", OUTPUT_FILE)