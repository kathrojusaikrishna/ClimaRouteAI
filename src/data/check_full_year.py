import pandas as pd

df = pd.read_csv(
    "dataset/processed/weather_2024.csv",
    parse_dates=["time"]
)

expected = pd.date_range(
    "2024-01-01 00:00:00",
    "2024-12-31 23:00:00",
    freq="h",
    tz="UTC"
)

print("Expected records:", len(expected) * 289)
print("Actual records:", len(df))

for point_id, group in df.groupby("point_id"):
    actual = pd.DatetimeIndex(group["time"])
    missing = expected.difference(actual)

    if len(missing):
        print(point_id, "Missing:", len(missing))
        print("Examples:", list(missing[:5]))