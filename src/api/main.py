import os
from pathlib import Path
import sys
import networkx as nx
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import json
import urllib.parse
import urllib.request
import urllib.error

from fastapi import Query

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict_next_hour_weather import predict_next_hour_weather
from src.routing.route_service_expanded import RouteService


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="ClimaRoute AI API",
    description="Personalized weather-aware route recommendation",
    version="1.1.0",
)

frontend_url = os.getenv("FRONTEND_URL", "").strip()

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

if frontend_url:
    allowed_origins.append(frontend_url.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# ROUTING SERVICE
# --------------------------------------------------

route_service = None


@app.on_event("startup")
def initialize_services():
    global route_service

    print("Initializing ClimaRoute AI services...")

    route_service = RouteService()

    print("Routing service initialized successfully.")


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class WeatherRecord(BaseModel):
    time: str

    temperature_2m: float
    apparent_temperature: float
    relative_humidity_2m: float
    wind_speed_10m: float
    wind_direction_10m: float
    wind_gusts_10m: float
    precipitation: float
    cloud_cover: float
    shortwave_radiation: float


class UserPreferences(BaseModel):
    preferred_temperature: float = Field(25, ge=-20, le=50)
    cold_sensitivity: float = Field(0.5, ge=0, le=1)
    heat_sensitivity: float = Field(0.5, ge=0, le=1)
    rain_sensitivity: float = Field(0.5, ge=0, le=1)
    wind_gust_sensitivity: float = Field(0.5, ge=0, le=1)


class PredictionRequest(BaseModel):
    history: list[WeatherRecord]
    preferences: UserPreferences


class Location(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)


class RouteRequest(BaseModel):
    origin: Location
    destination: Location
    preferences: UserPreferences


# --------------------------------------------------
# RESPONSE HELPERS
# --------------------------------------------------

def extract_score(value):

    if isinstance(value, pd.DataFrame):
        return float(value.iloc[0]["comfort_score"])

    if isinstance(value, pd.Series):
        return float(value["comfort_score"])

    if isinstance(value, dict):
        return float(value["comfort_score"])

    return float(value)


def preferences_to_dict(preferences):
    if hasattr(preferences, "model_dump"):
        return preferences.model_dump()

    return preferences.dict()


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to ClimaRoute AI API",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "ClimaRoute AI",
        "routing_initialized": route_service is not None,
    }

# --------------------------------------------------
# LOCATION SEARCH
# --------------------------------------------------

@app.get("/location/search")
def search_locations(
    query: str = Query(..., min_length=2, max_length=100)
):
    """
    Search for places within the current Warangal road-network coverage.
    Uses OpenStreetMap Nominatim.
    """

    # Expanded road-network bounding box
    params = {
        "q": query,
        "format": "jsonv2",
        "limit": 6,
        "countrycodes": "in",
        "bounded": 1,
        "viewbox": "79.37031,18.84246,80.21210,17.25329",
        "addressdetails": 1,
    }

    url = (
        "https://nominatim.openstreetmap.org/search?"
        + urllib.parse.urlencode(params)
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ClimaRouteAI/1.0",
            "Accept": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))

        results = []

        for place in data:
            results.append({
                "name": place.get("name") or place.get("display_name", ""),
                "display_name": place.get("display_name", ""),
                "latitude": float(place["lat"]),
                "longitude": float(place["lon"]),
                "type": place.get("type", ""),
                "category": place.get("category", ""),
            })

        return {
            "success": True,
            "results": results,
        }

    except urllib.error.HTTPError as error:
        raise HTTPException(
            status_code=502,
            detail=f"Location search provider returned HTTP {error.code}.",
        )

    except urllib.error.URLError:
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to the location search service.",
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Location search failed: {str(error)}",
        )

# --------------------------------------------------
# NEXT-HOUR WEATHER PREDICTION
# --------------------------------------------------

@app.post("/predict/next-hour")
def predict_next_hour(request: PredictionRequest):

    try:
        if len(request.history) != 24:
            raise HTTPException(
                status_code=400,
                detail="Exactly 24 hourly weather records are required.",
            )

        records = []

        for record in request.history:
            if hasattr(record, "model_dump"):
                records.append(record.model_dump())
            else:
                records.append(record.dict())

        history_df = pd.DataFrame(records)

        history_df["time"] = pd.to_datetime(
            history_df["time"],
            utc=True,
            errors="raise",
        )

        history_df = history_df.sort_values("time")

        if history_df["time"].duplicated().any():
            raise HTTPException(
                status_code=400,
                detail="Duplicate timestamps found.",
            )

        differences = history_df["time"].diff().dropna()

        if not (differences == pd.Timedelta(hours=1)).all():
            raise HTTPException(
                status_code=400,
                detail="Records must be consecutive hourly records.",
            )

        preferences = preferences_to_dict(request.preferences)

        result = predict_next_hour_weather(
            history_df,
            preferences,
        )

        response = {
            "forecast_time": str(result["forecast_time"]),
            "weather": result["weather"],
            "rain_probability": float(result["rain_probability"]),
            "rain_predicted": bool(result["rain_predicted"]),
            "comfort_score": extract_score(result["comfort_score"]),
        }

        return {
            "success": True,
            "prediction": response,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )


# --------------------------------------------------
# PERSONALIZED ROUTE RECOMMENDATION
# --------------------------------------------------

@app.post("/route/recommend")
def recommend_route(request: RouteRequest):

    if route_service is None:
        raise HTTPException(
            status_code=503,
            detail="Routing service is not initialized.",
        )

    try:

        origin = {
            "latitude": request.origin.latitude,
            "longitude": request.origin.longitude,
        }

        destination = {
            "latitude": request.destination.latitude,
            "longitude": request.destination.longitude,
        }

        preferences = preferences_to_dict(request.preferences)

        result = route_service.recommend_route(
            origin,
            destination,
            preferences,
        )

        fastest = result["fastest_route"]
        personalized = result["personalized_route"]

        fastest_metrics = fastest["metrics"]
        personalized_metrics = personalized["metrics"]

        comparison = {
            "additional_time_minutes": round(
                personalized_metrics["travel_time_minutes"]
                - fastest_metrics["travel_time_minutes"],
                2,
            ),
            "comfort_improvement": round(
                personalized_metrics["average_comfort"]
                - fastest_metrics["average_comfort"],
                2,
            ),
            "detour_percent": round(
                (
                    personalized_metrics["travel_time_minutes"]
                    / fastest_metrics["travel_time_minutes"]
                    - 1
                ) * 100,
                2,
            ) if fastest_metrics["travel_time_minutes"] > 0 else 0,
        }

        return {
            "success": True,

            "origin_node": result["origin_node"],
            "destination_node": result["destination_node"],

            "detour_limit_percent": result["detour_limit_percent"],

            "alternatives_evaluated": result["alternatives_evaluated"],
            "comfort_improvement": result["comfort_improvement"],
            "best_candidate_comfort": result["best_candidate_comfort"],
            "best_candidate_time_minutes": result["best_candidate_time_minutes"],
            "additional_time_minutes": result["additional_time_minutes"],
            "personalized_route_selected": result["personalized_route_selected"],

            # Route search diagnostics
            "alternatives_evaluated": result["alternatives_evaluated"],
            "comfort_improvement": result["comfort_improvement"],

            "fastest_route": fastest,
            "personalized_route": personalized,

            "comparison": comparison,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except nx.NetworkXNoPath:
        raise HTTPException(
            status_code=404,
            detail="No route found between the selected locations.",
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Route recommendation failed: {str(error)}",
        )
