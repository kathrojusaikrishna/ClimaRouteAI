
import osmnx as ox
import networkx as nx
import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = (
    PROJECT_ROOT
    / "dataset/processed/warangal_weather_road_network.graphml"
)


class RouteService:

    def __init__(self):
        print("Loading Warangal road network...")

        self.graph = ox.load_graphml(GRAPH_PATH)

        # Convert GraphML string attributes to numeric values.
        for _, _, data in self.graph.edges(data=True):
            for key in [
                "length",
                "travel_time_minutes",
                "comfort_score",
            ]:
                if key in data:
                    data[key] = float(data[key])

        print(
            f"Loaded graph: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )

    def nearest_node(self, latitude, longitude):
        return ox.distance.nearest_nodes(
            self.graph,
            X=longitude,
            Y=latitude
        )

    def route_metrics(self, route):
        total_distance = 0
        total_time = 0
        weighted_comfort = 0
        minimum_comfort = 100

        for u, v in zip(route[:-1], route[1:]):

            edge_data = self.graph.get_edge_data(u, v)

            # Select the parallel edge with minimum travel time.
            edge = min(
                edge_data.values(),
                key=lambda x: float(x["travel_time_minutes"])
            )

            distance = float(edge["length"])
            travel_time = float(edge["travel_time_minutes"])
            comfort = float(edge["comfort_score"])

            total_distance += distance
            total_time += travel_time

            weighted_comfort += travel_time * comfort
            minimum_comfort = min(minimum_comfort, comfort)

        average_comfort = (
            weighted_comfort / total_time
            if total_time > 0 else 0
        )

        return {
            "distance_km": round(total_distance / 1000, 2),
            "travel_time_minutes": round(total_time, 2),
            "average_comfort": round(average_comfort, 2),
            "minimum_comfort": round(minimum_comfort, 2),
            "number_of_nodes": len(route),
        }

    def recommend_route(
        self,
        origin,
        destination
    ):
        origin_node = self.nearest_node(
            origin["latitude"],
            origin["longitude"]
        )

        destination_node = self.nearest_node(
            destination["latitude"],
            destination["longitude"]
        )

        fastest_route = nx.shortest_path(
            self.graph,
            origin_node,
            destination_node,
            weight="travel_time_minutes"
        )

        return {
            "origin_node": origin_node,
            "destination_node": destination_node,
            "fastest_route": {
                "nodes": fastest_route,
                "metrics": self.route_metrics(fastest_route),
            },
        }


if __name__ == "__main__":

    service = RouteService()

    # Test coordinates: replace these with any valid Warangal locations.
    origin = {
        "latitude": 17.8772681,
        "longitude": 79.8044951,
    }

    destination = {
        "latitude": 17.9745559,
        "longitude": 79.6037279,
    }

    result = service.recommend_route(
        origin,
        destination
    )

    print("\n========== ROUTE SERVICE TEST ==========")
    print("Origin node:", result["origin_node"])
    print("Destination node:", result["destination_node"])

    print("\nFASTEST ROUTE")
    for key, value in result["fastest_route"]["metrics"].items():
        print(f"{key}: {value}")

    print("\nRoute service test completed.")
