
import random
import math
import pandas as pd
from pathlib import Path

from constrained_shortest_path import (
    load_graph,
    fastest_route,
    constrained_route,
    calculate_route_metrics
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports/routing/long_route_evaluation.csv"
)

DETOUR_LIMIT = 1.15
MIN_DISTANCE_KM = 15
MAX_DISTANCE_KM = 35


def haversine(lat1, lon1, lat2, lon2):

    radius = 6371

    lat1, lon1, lat2, lon2 = map(
        math.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return 2 * radius * math.asin(math.sqrt(a))


def main():

    G = load_graph()

    nodes = list(G.nodes())

    random.seed(42)

    # Find a pair sufficiently far apart.
    selected = None

    for _ in range(10000):

        origin, destination = random.sample(nodes, 2)

        a = G.nodes[origin]
        b = G.nodes[destination]

        distance = haversine(
            float(a["y"]),
            float(a["x"]),
            float(b["y"]),
            float(b["x"])
        )

        if MIN_DISTANCE_KM <= distance <= MAX_DISTANCE_KM:
            selected = (origin, destination, distance)
            break

    if selected is None:
        raise RuntimeError("Could not find a suitable long-distance pair.")

    origin, destination, straight_distance = selected

    print("\n========== SELECTED JOURNEY ==========")
    print("Origin:", origin)
    print("Destination:", destination)
    print("Straight-line distance:", round(straight_distance, 2), "km")

    # Fastest route.
    print("\nCalculating fastest route...")

    fast_path, _ = fastest_route(G, origin, destination)

    fast_metrics = calculate_route_metrics(G, fast_path)

    # Weather-aware route.
    print("\nCalculating weather-aware route...")

    result = constrained_route(
        G,
        origin,
        destination,
        DETOUR_LIMIT
    )

    weather_path = result["route"]

    weather_metrics = calculate_route_metrics(
        G,
        weather_path
    )

    detour = (
        weather_metrics["travel_time_minutes"]
        / fast_metrics["travel_time_minutes"] - 1
    ) * 100

    comfort_gain = (
        weather_metrics["average_comfort"]
        - fast_metrics["average_comfort"]
    )

    print("\n========== ROUTE COMPARISON ==========")

    print("\nFastest route:")
    print("Distance:", round(fast_metrics["distance_km"], 2), "km")
    print("Time:", round(fast_metrics["travel_time_minutes"], 2), "min")
    print("Comfort:", round(fast_metrics["average_comfort"], 3))

    print("\nWeather-aware route:")
    print("Distance:", round(weather_metrics["distance_km"], 2), "km")
    print("Time:", round(weather_metrics["travel_time_minutes"], 2), "min")
    print("Comfort:", round(weather_metrics["average_comfort"], 3))

    print("\n========== IMPROVEMENT ==========")
    print("Comfort improvement:", round(comfort_gain, 4))
    print("Additional time:", round(
        weather_metrics["travel_time_minutes"]
        - fast_metrics["travel_time_minutes"], 2
    ), "minutes")
    print("Detour:", round(detour, 2), "%")
    print("Different routes:", fast_path != weather_path)

    result_df = pd.DataFrame([{
        "origin": origin,
        "destination": destination,
        "straight_distance_km": straight_distance,
        "fastest_distance_km": fast_metrics["distance_km"],
        "weather_distance_km": weather_metrics["distance_km"],
        "fastest_time": fast_metrics["travel_time_minutes"],
        "weather_time": weather_metrics["travel_time_minutes"],
        "fastest_comfort": fast_metrics["average_comfort"],
        "weather_comfort": weather_metrics["average_comfort"],
        "comfort_improvement": comfort_gain,
        "detour_percentage": detour,
        "routes_identical": fast_path == weather_path
    }])

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
