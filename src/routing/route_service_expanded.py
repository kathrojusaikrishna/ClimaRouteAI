
import sys
import math
import osmnx as ox
import networkx as nx
import pandas as pd
import numpy as np
import gzip

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.comfort.predict_comfort import predict_comfort


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

GRAPH_PATH = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_weather_road_network.graphml.gz"
)

TEMP_GRAPH_PATH = Path("/tmp/warangal_expanded_weather_road_network.graphml")

DETOUR_LIMIT = 0.15
MIN_COMFORT_IMPROVEMENT = 0.5
MAX_ALTERNATIVE_ROUTES = 100

MAX_SNAP_DISTANCE_METERS = 2000


class RouteService:

    def __init__(self):

        print("Loading expanded Warangal road network...")

        if not GRAPH_PATH.exists():
            raise FileNotFoundError(
                f"Road network not found: {GRAPH_PATH}"
            )

        print("Extracting compressed road network...")

        with gzip.open(GRAPH_PATH, "rb") as source:
            with open(TEMP_GRAPH_PATH, "wb") as destination:
                destination.write(source.read())

        self.graph = ox.load_graphml(TEMP_GRAPH_PATH)

        self._convert_attributes()
        self._remove_invalid_weather_edges()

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
    # REMOVE INVALID WEATHER EDGES
    # --------------------------------------------------

    def _remove_invalid_weather_edges(self):

        invalid_edges = [
            (u, v, key)
            for u, v, key, data in self.graph.edges(
                keys=True,
                data=True
            )
            if str(data.get("weather_valid", "False")).lower()
            != "true"
        ]

        self.graph.remove_edges_from(invalid_edges)

        print(
            f"Removed {len(invalid_edges)} edges "
            "with invalid weather coverage."
        )

        print(
            f"Remaining graph: "
            f"{self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )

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

        # ------------------------------------------
        # COMFORT VARIATION DIAGNOSTICS
        # ------------------------------------------

        scores_array = np.array(
            list(node_scores.values())
        )

        print("\n========== COMFORT VARIATION ==========")

        print(
            "Minimum comfort:",
            round(scores_array.min(), 3)
        )

        print(
            "Maximum comfort:",
            round(scores_array.max(), 3)
        )

        print(
            "Mean comfort:",
            round(scores_array.mean(), 3)
        )

        print(
            "Standard deviation:",
            round(scores_array.std(), 3)
        )

        print(
            "Unique comfort values:",
            len(np.unique(np.round(scores_array, 3)))
        )

        print(
            "Nodes with comfort below 70:",
            np.sum(scores_array < 70)
        )

        print(
            "Nodes with comfort above 90:",
            np.sum(scores_array > 90)
        )

        # ------------------------------------------
        # COPY GRAPH AND ASSIGN PERSONALIZED SCORES
        # ------------------------------------------

        graph = self.graph.copy()

        for node, score in node_scores.items():

            graph.nodes[node]["personalized_comfort"] = score

        # ------------------------------------------
        # CALCULATE PERSONALIZED EDGE COSTS
        # ------------------------------------------

        for u, v, data in graph.edges(data=True):

            if u not in node_scores or v not in node_scores:

                raise ValueError(
                    f"Missing personalized comfort score "
                    f"for edge {u} -> {v}"
                )

            edge_comfort = (
                node_scores[u] + node_scores[v]
            ) / 2

            travel_time = float(
                data["travel_time_minutes"]
            )

            discomfort = max(
                0,
                100 - edge_comfort
            ) / 100

            data["personalized_comfort"] = edge_comfort

            data["weather_cost"] = (
                travel_time * discomfort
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
        total_distance = 0.0
        total_time = 0.0
        weighted_comfort = 0.0
        minimum_comfort = 100.0

        weather_totals = {
            "apparent_temperature": 0.0,
            "wind_speed_10m": 0.0,
            "wind_gusts_10m": 0.0,
            "precipitation": 0.0,
        }

        for u, v in zip(route[:-1], route[1:]):

            edge_data = graph.get_edge_data(u, v)

            if not edge_data:
                raise ValueError(
                    f"Missing edge between {u} and {v}"
                )

            # Select the parallel edge used by the route.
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

            # Calculate average weather across edge endpoints.
            for key in weather_totals:

                start_value = float(
                    graph.nodes[u][key]
                )

                end_value = float(
                    graph.nodes[v][key]
                )

                edge_weather = (
                    start_value + end_value
                ) / 2

                weather_totals[key] += (
                    edge_weather * travel_time
                )

        average_comfort = (
            weighted_comfort / total_time
            if total_time > 0 else 0
        )

        average_weather = {
            key: round(
                value / total_time, 2
            ) if total_time > 0 else 0
            for key, value in weather_totals.items()
        }

        return {
            "distance_km": round(
                total_distance / 1000, 2
            ),

            "travel_time_minutes": round(
                total_time, 2
            ),

            "average_comfort": round(
                average_comfort, 2
            ),

            "minimum_comfort": round(
                minimum_comfort, 2
            ),

            "number_of_nodes": len(route),

            "weather": average_weather,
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
                origin_snap_distance,
                2
            ),

            "destination_snap_distance_m": round(
                destination_snap_distance,
                2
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

        # 1. Find nearest road nodes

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
        print(f"Origin snap distance: {origin_snap_distance:.2f} m")
        print(f"Destination snap distance: {destination_snap_distance:.2f} m")

        # 2. Build graph using user preferences

        personalized_graph = self.build_personalized_graph(
            preferences
        )

        # 3. Find fastest route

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

        # 4. Create simple graph for alternative path search.
        # Keep the fastest parallel edge for each node pair.

        simple_graph = nx.DiGraph()
        simple_graph.add_nodes_from(personalized_graph.nodes(data=True))

        for u, v, key, data in personalized_graph.edges(
            keys=True,
            data=True
        ):

            current = simple_graph.get_edge_data(u, v)

            if (
                current is None
                or float(data["travel_time_minutes"])
                < float(current["travel_time_minutes"])
            ):

                simple_graph.add_edge(
                    u,
                    v,
                    **data
                )

        # 5. Generate candidate routes in travel-time order

        candidate_generator = nx.shortest_simple_paths(
            simple_graph,
            origin_node,
            destination_node,
            weight="travel_time_minutes"
        )

        eligible_routes = []
        best_route = fastest_route
        best_metrics = fastest_metrics

        for index, candidate in enumerate(candidate_generator):

            if index >= MAX_ALTERNATIVE_ROUTES:
                break

            metrics = self.route_metrics(
                personalized_graph,
                candidate,
                "personalized_comfort",
                "travel_time_minutes"
            )

            candidate_time = metrics["travel_time_minutes"]

            # Routes are generated in increasing travel time.
            # Stop when the detour limit is exceeded.

            if candidate_time > allowed_time:
                break

            eligible_routes.append({
                "route": candidate,
                "metrics": metrics
            })

            if (
                metrics["average_comfort"]
                > best_metrics["average_comfort"]
            ):

                best_route = candidate
                best_metrics = metrics

        # 6. Check meaningful comfort improvement

        comfort_improvement = (
            best_metrics["average_comfort"]
            - fastest_metrics["average_comfort"]
        )

        if comfort_improvement < MIN_COMFORT_IMPROVEMENT:

            print(
                "\nNo alternative offers meaningful comfort improvement."
            )

            selected_route = fastest_route
            selected_metrics = fastest_metrics

        else:

            print(
                "\nA more comfortable alternative was found."
            )

            selected_route = best_route
            selected_metrics = best_metrics

        # 7. Diagnostics

        print("\n========== CONSTRAINED ROUTING RESULTS ==========")

        print(f"Fastest time: {fastest_time:.2f} minutes")
        print(f"Maximum allowed time: {allowed_time:.2f} minutes")
        print(f"Eligible alternatives evaluated: {len(eligible_routes)}")

        print(
            f"Fastest comfort: "
            f"{fastest_metrics['average_comfort']:.2f}"
        )

        print(
            f"Best candidate comfort: "
            f"{best_metrics['average_comfort']:.2f}"
        )

        print(
            f"Comfort improvement: "
            f"{comfort_improvement:.2f}"
        )

        print(
            f"Selected route time: "
            f"{selected_metrics['travel_time_minutes']:.2f} minutes"
        )

        best_candidate_time = best_metrics["travel_time_minutes"]

        additional_time = (
            best_candidate_time - fastest_time
        )

        route_selected = (
            comfort_improvement >= MIN_COMFORT_IMPROVEMENT
        )
        # 8. Final response

        return {
            "origin_node": origin_node,
            "destination_node": destination_node,

            "detour_limit_percent": DETOUR_LIMIT * 100,

            "alternatives_evaluated": len(eligible_routes),

            "comfort_improvement": round(
                comfort_improvement,
                2
            ),
            "best_candidate_comfort": round(
                best_metrics["average_comfort"], 2
            ),

            "best_candidate_time_minutes": round(
                best_candidate_time, 2
            ),

            "additional_time_minutes": round(
                additional_time, 2
            ),

            "personalized_route_selected": route_selected,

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
                selected_route,
                personalized_graph,
                "personalized_comfort",
                "travel_time_minutes",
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
        "latitude": 18.0030411,
        "longitude": 79.5553818
    }

    destination = {
        "latitude": 17.9907956,
        "longitude": 79.5343895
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
