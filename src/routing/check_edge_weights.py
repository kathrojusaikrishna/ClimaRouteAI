
import osmnx as ox
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT / "dataset/processed/"
    "warangal_weather_road_network.graphml"
)

G = ox.load_graphml(GRAPH_FILE)

attributes = [
    "length",
    "travel_time_minutes",
    "comfort_score",
    "weather_cost"
]

print("\n========== EDGE ATTRIBUTE CHECK ==========")

for attribute in attributes:

    missing = 0
    non_numeric = 0
    total = 0

    for _, _, _, data in G.edges(keys=True, data=True):

        total += 1
        value = data.get(attribute)

        if value is None:
            missing += 1
            continue

        try:
            float(value)
        except (ValueError, TypeError):
            non_numeric += 1

    print(f"\n{attribute}")
    print("Total:", total)
    print("Missing:", missing)
    print("Non-numeric:", non_numeric)

    if non_numeric:
        print("Examples:")

        shown = 0
        for u, v, key, data in G.edges(keys=True, data=True):
            value = data.get(attribute)

            try:
                float(value)
            except (ValueError, TypeError):
                print(u, v, key, repr(value))
                shown += 1

                if shown == 5:
                    break

print("\n========== CHECK COMPLETED ==========")
