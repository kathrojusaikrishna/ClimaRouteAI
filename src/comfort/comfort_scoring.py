
import numpy as np
import pandas as pd


# =====================================
# DEFAULT SCORING WEIGHTS
# =====================================

WEIGHTS = {
    "thermal": 0.60,
    "rain": 0.25,
    "wind_gust": 0.15
}


# =====================================
# VALIDATE USER PREFERENCES
# =====================================

def validate_preferences(preferences):

    required = [
        "preferred_temperature",
        "cold_sensitivity",
        "heat_sensitivity",
        "rain_sensitivity",
        "wind_gust_sensitivity"
    ]

    for key in required:
        if key not in preferences:
            raise ValueError(f"Missing preference: {key}")

    sensitivity_keys = [
        "cold_sensitivity",
        "heat_sensitivity",
        "rain_sensitivity",
        "wind_gust_sensitivity"
    ]

    for key in sensitivity_keys:
        value = preferences[key]

        if not 0 <= value <= 1:
            raise ValueError(
                f"{key} must be between 0 and 1"
            )


# =====================================
# 1. THERMAL COMFORT
# =====================================

def calculate_thermal_score(
    apparent_temperature,
    preferences
):

    preferred = preferences["preferred_temperature"]

    cold_sensitivity = preferences["cold_sensitivity"]
    heat_sensitivity = preferences["heat_sensitivity"]

    # Higher sensitivity means lower tolerance
    cold_sigma = 12 - (8 * cold_sensitivity)
    heat_sigma = 12 - (8 * heat_sensitivity)

    difference = apparent_temperature - preferred

    if isinstance(difference, pd.Series):

        sigma = np.where(
            difference < 0,
            cold_sigma,
            heat_sigma
        )

    else:

        sigma = (
            cold_sigma
            if difference < 0
            else heat_sigma
        )

    score = 100 * np.exp(
        -(difference ** 2) / (2 * sigma ** 2)
    )

    return np.clip(score, 0, 100)


# =====================================
# 2. RAIN COMFORT
# =====================================

def calculate_rain_score(
    precipitation,
    preferences
):

    sensitivity = preferences["rain_sensitivity"]

    # Smoothly increasing penalty as rainfall increases
    rain_penalty = precipitation / (precipitation + 2)

    score = 100 * (
        1 - sensitivity * rain_penalty
    )

    return np.clip(score, 0, 100)


# =====================================
# 3. WIND-GUST COMFORT
# =====================================

def calculate_wind_gust_score(
    wind_gusts,
    preferences
):

    sensitivity = preferences["wind_gust_sensitivity"]

    # Initial experimental gust threshold: 25 km/h
    excess_wind = np.maximum(wind_gusts - 25, 0)

    gust_penalty = excess_wind / (excess_wind + 20)

    score = 100 * (
        1 - sensitivity * gust_penalty
    )

    return np.clip(score, 0, 100)


# =====================================
# 4. OVERALL COMFORT SCORE
# =====================================

def calculate_comfort_score(
    weather,
    preferences
):

    validate_preferences(preferences)

    if isinstance(weather, dict):

        weather = pd.DataFrame([weather])

    required_weather = [
        "apparent_temperature",
        "precipitation",
        "wind_gusts_10m"
    ]

    for column in required_weather:

        if column not in weather.columns:
            raise ValueError(
                f"Missing weather feature: {column}"
            )

    if weather[required_weather].isnull().any().any():
        raise ValueError(
            "Weather inputs contain missing values"
        )

    if (weather["precipitation"] < 0).any():
        raise ValueError("Precipitation cannot be negative")

    if (weather["wind_gusts_10m"] < 0).any():
        raise ValueError("Wind gusts cannot be negative")

    # Individual component scores
    thermal = calculate_thermal_score(
        weather["apparent_temperature"],
        preferences
    )

    rain = calculate_rain_score(
        weather["precipitation"],
        preferences
    )

    wind = calculate_wind_gust_score(
        weather["wind_gusts_10m"],
        preferences
    )

    # Weighted overall score
    overall = (
        WEIGHTS["thermal"] * thermal
        + WEIGHTS["rain"] * rain
        + WEIGHTS["wind_gust"] * wind
    )

    result = weather.copy()

    result["thermal_score"] = thermal
    result["rain_score"] = rain
    result["wind_gust_score"] = wind
    result["comfort_score"] = overall

    return result
