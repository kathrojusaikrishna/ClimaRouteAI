
import pandas as pd

DATA_PATH = "dataset/processed/weather_2024.csv"

df = pd.read_csv(DATA_PATH)

# Convert timestamp to datetime
df["time"] = pd.to_datetime(df["time"], utc=True)

# Sort each location chronologically
df = df.sort_values(["point_id", "time"]).reset_index(drop=True)

# Define chronological periods
train = df[df["time"] < "2024-09-01"]

validation = df[
    (df["time"] >= "2024-09-01") &
    (df["time"] < "2024-11-01")
]

test = df[df["time"] >= "2024-11-01"]

print("Training shape:", train.shape)
print("Validation shape:", validation.shape)
print("Testing shape:", test.shape)

print("\nUnique locations:")
print("Train:", train["point_id"].nunique())
print("Validation:", validation["point_id"].nunique())
print("Test:", test["point_id"].nunique())

print("\nDate ranges:")
print("Train:", train["time"].min(), "to", train["time"].max())
print("Validation:", validation["time"].min(), "to", validation["time"].max())
print("Test:", test["time"].min(), "to", test["time"].max())

# Check hourly continuity within each location
for name, subset in [
    ("Train", train),
    ("Validation", validation),
    ("Test", test)
]:
    gaps = (
        subset.groupby("point_id")["time"]
        .diff()
        .dropna()
    )

    print(f"{name} non-hourly gaps:", (gaps != pd.Timedelta(hours=1)).sum())
