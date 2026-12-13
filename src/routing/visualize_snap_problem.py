
import osmnx as ox
import folium
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = (
    PROJECT_ROOT
    / "dataset/processed/warangal_weather_road_network.graphml"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports/routing/snap_diagnostic_map.html"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

graph = ox.load_graphml(GRAPH_PATH)

origin = (18.0030411, 79.5553818)
destination = (17.9907956, 79.5343895)

center = (
    (origin[0] + destination[0]) / 2,
    (origin[1] + destination[1]) / 2,
)

m = folium.Map(
    location=center,
    zoom_start=12,
    tiles="CartoDB dark_matter"
)

# Display road network
nodes, edges = ox.graph_to_gdfs(graph)

folium.GeoJson(
    edges,
    name="Road network",
    style_function=lambda feature: {
        "color": "#38bdf8",
        "weight": 1.5,
        "opacity": 0.7,
    }
).add_to(m)

# Selected origin
folium.Marker(
    origin,
    tooltip="Selected origin",
    popup="Origin",
    icon=folium.Icon(color="green", icon="play")
).add_to(m)

# Selected destination
folium.Marker(
    destination,
    tooltip="Selected destination",
    popup="Destination",
    icon=folium.Icon(color="red", icon="flag")
).add_to(m)

# Nearest nodes
for label, location, color in [
    ("Nearest origin road node", origin, "orange"),
    ("Nearest destination road node", destination, "purple"),
]:
    node = ox.distance.nearest_nodes(
        graph,
        X=location[1],
        Y=location[0]
    )

    data = graph.nodes[node]
    node_location = (float(data["y"]), float(data["x"]))

    folium.CircleMarker(
        node_location,
        radius=7,
        color=color,
        fill=True,
        fill_opacity=1,
        tooltip=f"{label}: {node}"
    ).add_to(m)

    folium.PolyLine(
        [location, node_location],
        color=color,
        weight=3,
        dash_array="6, 8",
        tooltip=label
    ).add_to(m)

folium.LayerControl().add_to(m)

m.save(str(OUTPUT_PATH))

print("Diagnostic map saved:")
print(OUTPUT_PATH)
