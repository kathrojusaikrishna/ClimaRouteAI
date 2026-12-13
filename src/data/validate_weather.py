from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = ROOT / "dataset/raw/grid_weather/2024"

for month in range(1, 13):
    folder = BASE_DIR / f"{month:02d}"
    expected_hours = (
        pd.Period(f"2024-{month:02d}").days_in_month * 24
    )

    files = list(folder.glob("point_*.csv"))
    incomplete = []
    invalid = []

    for file in files:
        try:
            df = pd.read_csv(file)
            df["time"] = pd.to_datetime(df["time"], utc=True)

            if len(df) != expected_hours:
                incomplete.append(file.name)
            elif df["time"].nunique() != expected_hours:
                invalid.append(file.name)
            elif df.isnull().any().any():
                invalid.append(file.name)

        except Exception as e:
            invalid.append(file.name)
            print(f"Error in {file.name}: {e}")

    print(f"\nMonth: {month:02d}")
    print(f"Files: {len(files)}")
    print(f"Expected hours per file: {expected_hours}")
    print(f"Incomplete files: {len(incomplete)}")
    print(f"Invalid files: {len(invalid)}")