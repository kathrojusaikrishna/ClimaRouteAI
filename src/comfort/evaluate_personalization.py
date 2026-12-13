
import sys
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.comfort.predict_comfort import predict_comfort


INPUT_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "live"
    / "warangal_weather_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "comfort"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# USER PROFILES
# --------------------------------------------------

PROFILES = {
    "cold_sensitive": {
        "preferred_temperature": 28,
        "cold_sensitivity": 0.9,
        "heat_sensitivity": 0.2,
        "rain_sensitivity": 0.5,
        "wind_gust_sensitivity": 0.5,
    },

    "heat_sensitive": {
        "preferred_temperature": 22,
        "cold_sensitivity": 0.2,
        "heat_sensitivity": 0.9,
        "rain_sensitivity": 0.5,
        "wind_gust_sensitivity": 0.5,
    },

    "balanced": {
        "preferred_temperature": 25,
        "cold_sensitivity": 0.5,
        "heat_sensitivity": 0.5,
        "rain_sensitivity": 0.5,
        "wind_gust_sensitivity": 0.5,
    },
}


# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------

def extract_score(result):
    """
    Extract comfort score from the model output.
    Supports DataFrame, dictionary and scalar outputs.
    """

    if isinstance(result, pd.DataFrame):
        if "comfort_score" in result.columns:
            return float(result.iloc[0]["comfort_score"])

        raise ValueError(
            f"comfort_score missing from output: {result.columns.tolist()}"
        )

    if isinstance(result, dict):
        if "comfort_score" in result:
            return float(result["comfort_score"])

        raise ValueError("comfort_score missing from model output.")

    return float(result)


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("\nLoading Warangal weather predictions...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Weather prediction file not found: {INPUT_FILE}"
        )

    weather_df = pd.read_csv(INPUT_FILE)

    print(f"Weather records: {len(weather_df)}")
    print("Available columns:", weather_df.columns.tolist())

    required_columns = [
        "apparent_temperature",
        "precipitation",
        "wind_gusts_10m",
    ]

    missing = [
        col for col in required_columns
        if col not in weather_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required weather columns: {missing}"
        )

    results = []

    print("\nEvaluating user profiles...")

    for index, row in weather_df.iterrows():

        weather = {
            "apparent_temperature": float(
                row["apparent_temperature"]
            ),
            "precipitation": float(
                row["precipitation"]
            ),
            "wind_gusts_10m": float(
                row["wind_gusts_10m"]
            ),
        }

        location_id = row.get(
            "weather_cell_id",
            row.get("point_id", index)
        )

        for profile_name, preferences in PROFILES.items():

            prediction = predict_comfort(
                weather,
                preferences
            )

            score = extract_score(prediction)

            results.append({
                "location_id": location_id,
                "profile": profile_name,
                "apparent_temperature": weather[
                    "apparent_temperature"
                ],
                "precipitation": weather["precipitation"],
                "wind_gusts_10m": weather["wind_gusts_10m"],
                "comfort_score": score,
            })

    results_df = pd.DataFrame(results)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n========== PERSONALIZATION RESULTS ==========")

    summary = (
        results_df
        .groupby("profile")["comfort_score"]
        .agg(["mean", "min", "max", "std"])
        .round(3)
    )

    print(summary)

    # --------------------------------------------------
    # PROFILE COMPARISON
    # --------------------------------------------------

    comparison = results_df.pivot(
        index="location_id",
        columns="profile",
        values="comfort_score"
    )

    comparison["max_profile_difference"] = (
        comparison.max(axis=1) - comparison.min(axis=1)
    )

    print("\n========== PROFILE SCORE DIFFERENCES ==========")

    print(
        comparison["max_profile_difference"]
        .describe()
        .round(3)
    )

    print(
        "\nAverage difference between highest and lowest "
        "profile score:",
        round(
            comparison["max_profile_difference"].mean(),
            3
        )
    )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    results_path = (
        OUTPUT_DIR / "personalization_results.csv"
    )

    summary_path = (
        OUTPUT_DIR / "personalization_summary.csv"
    )

    results_df.to_csv(results_path, index=False)
    summary.to_csv(summary_path)

    print("\nSaved detailed results:")
    print(results_path)

    print("\nSaved profile summary:")
    print(summary_path)


if __name__ == "__main__":
    main()
