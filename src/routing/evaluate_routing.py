
import osmnx as ox
import networkx as nx
import pandas as pd
import random

from pathlib import Path

from constrained_shortest_path import (
    fastest_route,
    constrained_route,
    calculate_route_metrics
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_driving_weather_graph.graphml"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports/routing/multiple_route_evaluation.csv"
)

DETOUR_LIMIT = 1.15
NUMBER_OF_TESTS = 5


def main():

    print("Loading graph...")

    G = ox.load_graphml(GRAPH_FILE)

    largest_scc = max(
        nx.strongly_connected_components(G),
        key=len
    )

    G = G.subgraph(largest_scc).copy()

    numeric_attributes = [
        "travel_time_minutes",
        "weather_cost",
        "comfort_score",
        "length",
        "rain_probability",
        "apparent_temperature",
        "wind_speed_10m",
        "wind_gusts_10m",
        "relative_humidity_2m",
        "precipitation",
        "estimated_speed_kmh"
    ]

    for _, _, _, data in G.edges(keys=True, data=True):
        for attr in numeric_attributes:
            data[attr] = float(data[attr])

    nodes = list(G.nodes())

    random.seed(42)

    results = []

    print("\nStarting multi-route evaluation...")

    for test_id in range(1, NUMBER_OF_TESTS + 1):

        origin, destination = random.sample(nodes, 2)

        print(f"\nTest {test_id}: {origin} -> {destination}")

        try:

            # Fastest route.
            fast_path, fast_time = fastest_route(
                G, origin, destination
            )

            fast_metrics = calculate_route_metrics(
                G, fast_path
            )

            # Weather-aware route.
            weather_result = constrained_route(
                G,
                origin,
                destination,
                DETOUR_LIMIT
            )

            weather_path = weather_result["route"]

            weather_metrics = calculate_route_metrics(
                G, weather_path
            )

            detour = (
                weather_metrics["travel_time_minutes"]
                / fast_metrics["travel_time_minutes"] - 1
            ) * 100

            comfort_gain = (
                weather_metrics["average_comfort"]
                - fast_metrics["average_comfort"]
            )

            results.append({
                "test_id": test_id,
                "origin": origin,
                "destination": destination,
                "fastest_time": fast_metrics["travel_time_minutes"],
                "weather_time": weather_metrics["travel_time_minutes"],
                "fastest_distance_km": fast_metrics["distance_km"],
                "weather_distance_km": weather_metrics["distance_km"],
                "fastest_comfort": fast_metrics["average_comfort"],
                "weather_comfort": weather_metrics["average_comfort"],
                "comfort_improvement": comfort_gain,
                "detour_percentage": detour,
                "routes_identical": fast_path == weather_path,
                "weather_cost": weather_result["weather_cost"]
            })

            print("Fastest comfort:", round(
                fast_metrics["average_comfort"], 3
            ))

            print("Weather comfort:", round(
                weather_metrics["average_comfort"], 3
            ))

            print("Comfort improvement:", round(
                comfort_gain, 3
            ))

            print("Detour:", round(detour, 2), "%")

        except nx.NetworkXNoPath:
            print("No feasible route found.")
            continue

    if not results:
        raise RuntimeError("No successful route tests.")

    df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== EVALUATION SUMMARY ==========")

    print("Successful tests:", len(df))

    print(
        "Average comfort improvement:",
        round(df["comfort_improvement"].mean(), 4)
    )

    print(
        "Average detour:",
        round(df["detour_percentage"].mean(), 2),
        "%"
    )

    print(
        "Routes with comfort improvement:",
        (df["comfort_improvement"] > 0).sum()
    )

    print(
        "Routes with no comfort improvement:",
        (df["comfort_improvement"] <= 0).sum()
    )

    print(
        "Different routes:",
        (~df["routes_identical"]).sum()
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
