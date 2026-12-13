
import time
import pandas as pd

from pathlib import Path
from fetch_live_weather import (
    fetch_batch,
    process_location,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FAILED_PATH = (
    PROJECT_ROOT / "dataset/live/failed_weather_points.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "dataset/live/india_live_weather.csv"
)

RETRY_BATCH_SIZE = 2
RETRY_DELAY = 5


def main():

    failed = pd.read_csv(FAILED_PATH)

    if failed.empty:
        print("No failed locations to retry.")
        return

    existing = pd.read_csv(OUTPUT_PATH)

    recovered = []
    still_failed = []

    print("Locations to retry:", len(failed))

    for start in range(0, len(failed), RETRY_BATCH_SIZE):

        batch = failed.iloc[
            start:start + RETRY_BATCH_SIZE
        ]

        print(
            f"\nRetrying locations "
            f"{start + 1} to {start + len(batch)}"
        )

        try:
            responses = fetch_batch(batch)

            for index, (_, location) in enumerate(
                batch.iterrows()
            ):

                try:
                    result = process_location(
                        responses[index],
                        location["point_id"],
                        float(location["latitude"]),
                        float(location["longitude"])
                    )

                    recovered.append(result)

                    print(
                        "Recovered:",
                        location["point_id"]
                    )

                except Exception as error:

                    print(
                        "Still failed:",
                        location["point_id"],
                        error
                    )

                    still_failed.append({
                        **location.to_dict(),
                        "error": str(error)
                    })

        except Exception as error:

            for _, location in batch.iterrows():

                still_failed.append({
                    **location.to_dict(),
                    "error": str(error)
                })

        time.sleep(RETRY_DELAY)

    if recovered:

        recovered_df = pd.concat(
            recovered,
            ignore_index=True
        )

        final_df = pd.concat(
            [existing, recovered_df],
            ignore_index=True
        )

        final_df = final_df.drop_duplicates(
            subset=["point_id", "time"],
            keep="last"
        )

        final_df.to_csv(
            OUTPUT_PATH,
            index=False
        )

    if still_failed:

        pd.DataFrame(still_failed).to_csv(
            FAILED_PATH,
            index=False
        )

    else:

        FAILED_PATH.unlink(missing_ok=True)

    final_df = pd.read_csv(OUTPUT_PATH)

    print("\n========== RETRY SUMMARY ==========")
    print("Total locations:", final_df["point_id"].nunique())
    print("Total records:", len(final_df))
    print("Still failed:", len(still_failed))


if __name__ == "__main__":
    main()
