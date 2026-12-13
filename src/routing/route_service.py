
import sys
import math
import osmnx as ox
import networkx as nx
import pandas as pd
import numpy as np

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.comfort.predict_comfort import predict_comfort


GRAPH_PATH = (
    PROJECT_ROOT
    / "dataset/processed/warangal_weather_road_network.graphml"
)

DETOUR_LIMIT = 0.15
WEATHER_WEIGHT = 5.0

# Reject locations that are too far from the downloaded road network.
MAX_SNAP_DISTANCE_METERS = 2000


class RouteService:

    def __init__(self):
        print("Loading Warangal road network...")

        if not GRAPH_PATH.exists():
            raise FileNotFoundError(
                f"Road network not found: {GRAPH_PATH}"
            )

        self.graph = ox.load_graphml(GRAPH_PATH)

        self._convert_attributes()

        print(
            f"Loaded graph: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )

    # --------------------------------------------------
    # CONVERT GRAPH ATTRIBUTES
    # --------------------------------------------------

    def _convert_attributes(self):

        numeric_attributes = [
            "length",
            "travel_time_minutes",
            "comfort_score",
            "apparent_temperature",
            "wind_speed_10m",
            "wind_gusts_10m",
            "relative_humidity_2m",
            "precipitation",
        ]

        for _, _, data in self.graph.edges(data=True):

            for key in numeric_attributes:

                if key in data:
                    data[key] = float(data[key])

        for _, data in self.graph.nodes(data=True):

            for key in numeric_attributes:

                if key in data:
                    data[key] = float(data[key])

    # --------------------------------------------------
    # HAVERSINE DISTANCE
    # --------------------------------------------------

    @staticmethod
    def haversine_distance(lat1, lon1, lat2, lon2):

        radius = 6371000

        lat1 = math.radians(lat1)
        lon1 = math.radians(lon1)
        lat2 = math.radians(lat2)
        lon2 = math.radians(lon2)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(lat1)
            * math.cos(lat2)
            * math.sin(dlon / 2) ** 2
        )

        return 2 * radius * math.asin(math.sqrt(a))

    # --------------------------------------------------
    # FIND NEAREST ROAD NODE
    # --------------------------------------------------

    def nearest_node(self, latitude, longitude):

        latitude = float(latitude)
        longitude = float(longitude)

        node = ox.distance.nearest_nodes(
            self.graph,
            X=longitude,
            Y=latitude
        )

        node_data = self.graph.nodes[node]

        distance_m = self.haversine_distance(
            latitude,
            longitude,
            float(node_data["y"]),
            float(node_data["x"])
        )

        if distance_m > MAX_SNAP_DISTANCE_METERS:

            raise ValueError(
                f"Selected location is {distance_m:.1f} m "
                "away from the nearest road node. "
                "Choose a location closer to the mapped road network."
            )

        return node, distance_m

    # --------------------------------------------------
    # PERSONALIZED NODE COMFORT SCORES
    # --------------------------------------------------

    def calculate_personalized_node_scores(self, preferences):

        rows = []
        node_ids = []

        required = [
            "apparent_temperature",
            "precipitation",
            "wind_gusts_10m",
        ]

        for node, data in self.graph.nodes(data=True):

            if not all(key in data for key in required):
                continue

            rows.append({
                "apparent_temperature": data["apparent_temperature"],
                "precipitation": data["precipitation"],
                "wind_gusts_10m": data["wind_gusts_10m"],
            })

            node_ids.append(node)

        if not rows:
            raise ValueError(
                "No nodes contain the required weather data."
            )

        weather_df = pd.DataFrame(rows)

        scores_df = predict_comfort(
            weather_df,
            preferences
        )

        if isinstance(scores_df, pd.DataFrame):

            scores = scores_df["comfort_score"].to_numpy()

        else:

            scores = np.asarray(scores_df).reshape(-1)

        if len(scores) != len(node_ids):

            raise ValueError(
                "Comfort prediction count does not match node count."
            )

        return {
            node: float(score)
            for node, score in zip(node_ids, scores)
        }

    # --------------------------------------------------
    # BUILD PERSONALIZED ROUTING GRAPH
    # --------------------------------------------------

    def build_personalized_graph(self, preferences):

        node_scores = self.calculate_personalized_node_scores(
            preferences
        )

        graph = self.graph.copy()

        for node, score in node_scores.items():

            graph.nodes[node]["personalized_comfort"] = score

        for u, v, data in graph.edges(data=True):

            if u not in node_scores or v not in node_scores:

                raise ValueError(
                    f"Missing personalized comfort score "
                    f"for edge {u} -> {v}"
                )

            edge_comfort = (
                node_scores[u] + node_scores[v]
            ) / 2

            travel_time = float(data["travel_time_minutes"])

            discomfort = max(0, 100 - edge_comfort) / 100

            data["personalized_comfort"] = edge_comfort

            data["weather_cost"] = (
                travel_time * discomfort
            )

            data["personalized_cost"] = (
                travel_time
                + WEATHER_WEIGHT * data["weather_cost"]
            )

        return graph

    # --------------------------------------------------
    # ROUTE METRICS
    # --------------------------------------------------

    def route_metrics(
        self,
        graph,
        route,
        comfort_key,
        edge_weight
    ):

        total_distance = 0
        total_time = 0
        weighted_comfort = 0
        minimum_comfort = 100

        for u, v in zip(route[:-1], route[1:]):

            edge_data = graph.get_edge_data(u, v)

            if not edge_data:

                raise ValueError(
                    f"Missing edge between {u} and {v}"
                )

            # Select the parallel edge corresponding
            # to the route optimization objective.

            edge = min(
                edge_data.values(),
                key=lambda x: float(x[edge_weight])
            )

            distance = float(edge["length"])
            travel_time = float(edge["travel_time_minutes"])
            comfort = float(edge[comfort_key])

            total_distance += distance
            total_time += travel_time

            weighted_comfort += travel_time * comfort

            minimum_comfort = min(
                minimum_comfort,
                comfort
            )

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

    # --------------------------------------------------
    # FORMAT ROUTE COORDINATES
    # --------------------------------------------------

    def format_route(
        self,
        route,
        graph,
        comfort_key,
        edge_weight,
        origin,
        destination,
        origin_snap_distance,
        destination_snap_distance
    ):

        coordinates = []

        # Exact selected starting coordinate.
        coordinates.append({
            "latitude": float(origin["latitude"]),
            "longitude": float(origin["longitude"]),
        })

        # Nearest road node and remaining road nodes.
        for node in route:

            data = graph.nodes[node]

            coordinates.append({
                "latitude": float(data["y"]),
                "longitude": float(data["x"]),
            })

        # Exact selected destination coordinate.
        coordinates.append({
            "latitude": float(destination["latitude"]),
            "longitude": float(destination["longitude"]),
        })

        metrics = self.route_metrics(
            graph,
            route,
            comfort_key,
            edge_weight
        )

        return {
            "coordinates": coordinates,

            "metrics": metrics,

            "origin_snap_distance_m": round(
                origin_snap_distance, 2
            ),

            "destination_snap_distance_m": round(
                destination_snap_distance, 2
            ),

            "snapped_origin": {
                "latitude": float(
                    graph.nodes[route[0]]["y"]
                ),
                "longitude": float(
                    graph.nodes[route[0]]["x"]
                ),
            },

            "snapped_destination": {
                "latitude": float(
                    graph.nodes[route[-1]]["y"]
                ),
                "longitude": float(
                    graph.nodes[route[-1]]["x"]
                ),
            },
        }

    # --------------------------------------------------
    # RECOMMEND ROUTE
    # --------------------------------------------------

    def recommend_route(
        self,
        origin,
        destination,
        preferences
    ):

        # Find nearest road nodes and snap distances.

        origin_node, origin_snap_distance = self.nearest_node(
            origin["latitude"],
            origin["longitude"]
        )

        destination_node, destination_snap_distance = self.nearest_node(
            destination["latitude"],
            destination["longitude"]
        )

        print("\n========== ROUTE SNAP DIAGNOSTICS ==========")

        print(f"Origin node: {origin_node}")
        print(f"Destination node: {destination_node}")

        print(
            f"Origin snap distance: "
            f"{origin_snap_distance:.2f} m"
        )

        print(
            f"Destination snap distance: "
            f"{destination_snap_distance:.2f} m"
        )

        personalized_graph = self.build_personalized_graph(
            preferences
        )

        # ------------------------------------------
        # FASTEST ROUTE
        # ------------------------------------------

        fastest_route = nx.shortest_path(
            personalized_graph,
            origin_node,
            destination_node,
            weight="travel_time_minutes"
        )

        fastest_metrics = self.route_metrics(
            personalized_graph,
            fastest_route,
            "personalized_comfort",
            "travel_time_minutes"
        )

        fastest_time = fastest_metrics["travel_time_minutes"]

        allowed_time = fastest_time * (1 + DETOUR_LIMIT)

        # ------------------------------------------
        # WEATHER-AWARE ROUTE
        # ------------------------------------------

        weather_route = nx.shortest_path(
            personalized_graph,
            origin_node,
            destination_node,
            weight="personalized_cost"
        )

        weather_metrics = self.route_metrics(
            personalized_graph,
            weather_route,
            "personalized_comfort",
            "personalized_cost"
        )

        # Enforce maximum travel-time constraint.

        if weather_metrics["travel_time_minutes"] > allowed_time:

            weather_route = fastest_route
            weather_metrics = fastest_metrics

        # ------------------------------------------
        # FINAL RESPONSE
        # ------------------------------------------

        return {
            "origin_node": origin_node,

            "destination_node": destination_node,

            "detour_limit_percent": DETOUR_LIMIT * 100,

            "fastest_route": self.format_route(
                fastest_route,
                personalized_graph,
                "personalized_comfort",
                "travel_time_minutes",
                origin,
                destination,
                origin_snap_distance,
                destination_snap_distance
            ),

            "personalized_route": self.format_route(
                weather_route,
                personalized_graph,
                "personalized_comfort",
                "personalized_cost",
                origin,
                destination,
                origin_snap_distance,
                destination_snap_distance
            ),
        }


# --------------------------------------------------
# LOCAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    service = RouteService()

    origin = {
        "latitude": 17.8772681,
        "longitude": 79.8044951,
    }

    destination = {
        "latitude": 17.9745559,
        "longitude": 79.6037279,
    }

    profiles = {

        "COLD SENSITIVE": {
            "preferred_temperature": 27,
            "cold_sensitivity": 0.95,
            "heat_sensitivity": 0.2,
            "rain_sensitivity": 0.8,
            "wind_gust_sensitivity": 0.5,
        },

        "HEAT SENSITIVE": {
            "preferred_temperature": 21,
            "cold_sensitivity": 0.2,
            "heat_sensitivity": 0.95,
            "rain_sensitivity": 0.8,
            "wind_gust_sensitivity": 0.5,
        },

        "WIND SENSITIVE": {
            "preferred_temperature": 25,
            "cold_sensitivity": 0.5,
            "heat_sensitivity": 0.5,
            "rain_sensitivity": 0.8,
            "wind_gust_sensitivity": 0.95,
        },
    }

    for profile_name, preferences in profiles.items():

        print(f"\n========== {profile_name} ==========")

        result = service.recommend_route(
            origin,
            destination,
            preferences
        )

        fastest = result["fastest_route"]["metrics"]

        personalized = result["personalized_route"]["metrics"]

        print("\nFASTEST ROUTE")

        for key, value in fastest.items():
            print(f"{key}: {value}")

        print("\nPERSONALIZED WEATHER ROUTE")

        for key, value in personalized.items():
            print(f"{key}: {value}")

        print("\nCOMPARISON")

        print(
            "Additional time:",
            round(
                personalized["travel_time_minutes"]
                - fastest["travel_time_minutes"],
                2
            ),
            "minutes"
        )

        print(
            "Comfort improvement:",
            round(
                personalized["average_comfort"]
                - fastest["average_comfort"],
                3
            )
        )
