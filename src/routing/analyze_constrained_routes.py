
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "reports/routing/waypoint_route_candidates.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports/routing/constrained_route_results.csv"
)

# Fastest direct-route times from the previous experiment.
BASELINE_TIMES = {
    "COLD SENSITIVE": 63.547,
    "HEAT SENSITIVE": 79.537,
    "WIND SENSITIVE": 63.547,
}

DETOUR_LIMITS = [5, 15, 25]

print("\n========== CONSTRAINED ROUTE ANALYSIS ==========")

df = pd.read_csv(INPUT_PATH)

required_columns = {
    "profile",
    "time_minutes",
    "distance_km",
    "average_comfort",
    "minimum_comfort",
    "weather_cells",
    "waypoint",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing columns in input CSV: {missing}")

all_results = []

for profile, baseline_time in BASELINE_TIMES.items():

    profile_df = df[df["profile"] == profile].copy()

    print(f"\n========== {profile} ==========")

    if profile_df.empty:
        print("No candidate routes found.")
        continue

    profile_df["detour_percent"] = (
        (profile_df["time_minutes"] / baseline_time) - 1
    ) * 100

    print(f"Fastest direct time: {baseline_time:.3f} min")

    for limit in DETOUR_LIMITS:

        eligible = profile_df[
            profile_df["detour_percent"] <= limit + 1e-9
        ].copy()

        print(f"\n--- MAXIMUM DETOUR: {limit}% ---")

        if eligible.empty:
            print("No waypoint route satisfies this limit.")
            continue

        # Highest comfort first; use lower time to break ties.
        best = eligible.sort_values(
            ["average_comfort", "time_minutes"],
            ascending=[False, True]
        ).iloc[0]

        extra_time = best["time_minutes"] - baseline_time

        print("Eligible routes:", len(eligible))
        print("Selected waypoint:", best["waypoint"])
        print(f"Travel time: {best['time_minutes']:.3f} min")
        print(f"Distance: {best['distance_km']:.3f} km")
        print(f"Comfort: {best['average_comfort']:.3f}")
        print(f"Minimum comfort: {best['minimum_comfort']:.3f}")
        print(f"Weather cells: {int(best['weather_cells'])}")
        print(f"Additional time: {extra_time:.3f} min")
        print(f"Actual detour: {best['detour_percent']:.2f}%")

        all_results.append({
            "profile": profile,
            "detour_limit_percent": limit,
            "baseline_time_minutes": baseline_time,
            "selected_waypoint": best["waypoint"],
            "route_time_minutes": best["time_minutes"],
            "distance_km": best["distance_km"],
            "average_comfort": best["average_comfort"],
            "minimum_comfort": best["minimum_comfort"],
            "weather_cells": best["weather_cells"],
            "additional_time_minutes": extra_time,
            "actual_detour_percent": best["detour_percent"],
        })

if all_results:

    results = pd.DataFrame(all_results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\n========== SUMMARY ==========")
    print(
        results[
            [
                "profile",
                "detour_limit_percent",
                "route_time_minutes",
                "average_comfort",
                "additional_time_minutes",
                "actual_detour_percent",
            ]
        ].round(3).to_string(index=False)
    )

    print("\nSaved:", OUTPUT_PATH)

print("\n========== COMPLETED ==========")
