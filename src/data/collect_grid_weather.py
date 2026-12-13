
import calendar
import os
import random
import time
from pathlib import Path

import pandas as pd
import requests


# =====================================
# CONFIGURATION
# =====================================

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

YEARS = [2024]
START_MONTH = 8  # Resume from August

BATCH_SIZE = 10
MAX_RETRIES = 5
REQUEST_TIMEOUT = 120

BASE_RETRY_DELAY = 60
MAX_RETRY_DELAY = 600
BATCH_DELAY = 5

VARIABLES = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation"
]


# =====================================
# PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parents[2]

GRID_PATH = ROOT / "dataset/raw/india_filtered_grid.csv"
OUTPUT_ROOT = ROOT / "dataset/raw/grid_weather"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# =====================================
# LOAD GRID
# =====================================

grid = pd.read_csv(GRID_PATH)

print("Total geographical points:", len(grid))


# =====================================
# CUSTOM RATE LIMIT ERROR
# =====================================

class RateLimitError(Exception):
    pass


# =====================================
# CHECK WHETHER A FILE IS COMPLETE
# =====================================

def is_file_complete(file_path, start_date, end_date):

    if not file_path.exists():
        return False

    try:
        df = pd.read_csv(file_path)

        if "time" not in df.columns:
            return False

        actual = pd.DatetimeIndex(
            pd.to_datetime(
                df["time"],
                errors="coerce",
                utc=True
            )
        )

        if actual.isna().any():
            return False

        expected = pd.date_range(
            start=start_date,
            end=end_date,
            freq="h",
            tz="UTC"
        )

        return (
            len(actual) == len(expected)
            and actual.is_unique
            and actual.sort_values().equals(expected)
        )

    except Exception as error:
        print(f"Validation error for {file_path.name}: {error}")
        return False


# =====================================
# API REQUEST FUNCTION
# =====================================

def fetch_weather(batch, start_date, end_date):

    params = {
        "latitude": ",".join(
            str(point["lat"]) for point in batch
        ),
        "longitude": ",".join(
            str(point["lon"]) for point in batch
        ),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(VARIABLES),
        "timezone": "UTC",
        "wind_speed_unit": "kmh"
    }

    for attempt in range(MAX_RETRIES):

        try:
            response = requests.get(
                BASE_URL,
                params=params,
                timeout=REQUEST_TIMEOUT
            )

            # Handle rate limiting separately
            if response.status_code == 429:

                retry_after = response.headers.get("Retry-After")

                if retry_after:
                    try:
                        wait_time = float(retry_after)
                    except ValueError:
                        wait_time = min(
                            BASE_RETRY_DELAY * (2 ** attempt),
                            MAX_RETRY_DELAY
                        )
                else:
                    wait_time = min(
                        BASE_RETRY_DELAY * (2 ** attempt),
                        MAX_RETRY_DELAY
                    )

                wait_time += random.uniform(1, 5)

                print(
                    f"Rate limited (429). "
                    f"Attempt {attempt + 1}/{MAX_RETRIES}."
                )

                if attempt == MAX_RETRIES - 1:
                    raise RateLimitError(
                        "Rate limit persisted after all retries."
                    )

                print(f"Waiting {wait_time:.1f} seconds...")
                time.sleep(wait_time)
                continue

            response.raise_for_status()

            result = response.json()

            if isinstance(result, dict):
                result = [result]

            if len(result) != len(batch):
                raise ValueError(
                    "Unexpected number of locations returned."
                )

            return result

        except RateLimitError:
            raise

        except (requests.RequestException, ValueError) as error:

            print(
                f"Attempt {attempt + 1}/{MAX_RETRIES} failed: {error}"
            )

            if attempt < MAX_RETRIES - 1:

                wait_time = min(
                    10 * (2 ** attempt),
                    MAX_RETRY_DELAY
                )

                wait_time += random.uniform(1, 5)

                print(f"Retrying in {wait_time:.1f} seconds...")
                time.sleep(wait_time)

    return None


# =====================================
# COLLECT ONE MONTH
# =====================================

def collect_month(year, month):

    start_date = f"{year}-{month:02d}-01"

    last_day = calendar.monthrange(year, month)[1]

    end_date = f"{year}-{month:02d}-{last_day}"

    output_dir = (
        OUTPUT_ROOT /
        str(year) /
        f"{month:02d}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print(f"COLLECTING: {year}-{month:02d}")
    print(f"Date range: {start_date} to {end_date}")
    print(f"Output: {output_dir}")
    print("=" * 55)

    pending = []
    skipped = 0

    for original_index, point in grid.iterrows():

        file_path = (
            output_dir /
            f"point_{original_index:04d}.csv"
        )

        if is_file_complete(
            file_path,
            start_date,
            end_date
        ):
            skipped += 1
            continue

        pending.append({
            "id": original_index,
            "lat": point["latitude"],
            "lon": point["longitude"]
        })

    print("Already completed:", skipped)
    print("Pending locations:", len(pending))

    successful = 0
    failed = 0

    for start in range(0, len(pending), BATCH_SIZE):

        batch = pending[start:start + BATCH_SIZE]

        batch_number = start // BATCH_SIZE + 1

        total_batches = (
            len(pending) + BATCH_SIZE - 1
        ) // BATCH_SIZE

        print(
            f"\nProcessing batch {batch_number}/{total_batches}"
        )

        try:
            results = fetch_weather(
                batch,
                start_date,
                end_date
            )

        except RateLimitError as error:

            print("\nSTOPPING COLLECTION:", error)
            print("You can resume later; completed files are preserved.")

            return False

        if results is None:

            print("Batch failed. Locations will be retried later.")
            failed += len(batch)
            continue

        for point, result in zip(batch, results):

            try:
                if "hourly" not in result:
                    raise ValueError("Missing hourly data.")

                df = pd.DataFrame(result["hourly"])

                expected_hours = last_day * 24

                if len(df) != expected_hours:
                    raise ValueError(
                        f"Expected {expected_hours} rows, "
                        f"received {len(df)}"
                    )

                df["point_id"] = point["id"]

                df["requested_latitude"] = point["lat"]
                df["requested_longitude"] = point["lon"]

                df["returned_latitude"] = result["latitude"]
                df["returned_longitude"] = result["longitude"]

                df["elevation"] = result.get("elevation")

                output = (
                    output_dir /
                    f"point_{point['id']:04d}.csv"
                )

                temp_output = output.with_suffix(".csv.tmp")

                df.to_csv(temp_output, index=False)

                os.replace(temp_output, output)

                successful += 1

                print(
                    f"Saved point {point['id']}: "
                    f"{len(df)} records"
                )

            except Exception as error:

                print(
                    f"Failed to save point {point['id']}: {error}"
                )

                failed += 1

        time.sleep(BATCH_DELAY)

    print("\n---------- MONTH SUMMARY ----------")
    print("Month:", f"{year}-{month:02d}")
    print("Previously completed:", skipped)
    print("Downloaded successfully:", successful)
    print("Failed:", failed)
    print("Total expected points:", len(grid))

    return True


# =====================================
# MAIN COLLECTION PROCESS
# =====================================

if __name__ == "__main__":

    print("\nStarting ClimaRoute AI weather collection")
    print("Years:", YEARS)
    print("Starting month:", START_MONTH)
    print("Total grid points:", len(grid))

    stop_collection = False

    for year in YEARS:

        first_month = START_MONTH if year == YEARS[0] else 1

        for month in range(first_month, 13):

            completed = collect_month(year, month)

            if not completed:
                stop_collection = True
                break

        if stop_collection:
            break

    print("\n========== COLLECTION PROCESS FINISHED ==========")
    print("Storage:", OUTPUT_ROOT)

    if stop_collection:
        print("Collection stopped due to persistent API rate limiting.")
    else:
        print("All requested months processed.")
