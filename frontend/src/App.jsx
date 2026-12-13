import { useEffect, useRef, useState } from "react";
import axios from "axios";

import {
  Map,
  NavigationControl,
  Marker,
  LngLatBounds,
  setWorkerUrl,
} from "maplibre-gl";

import {
  MapPin,
  Navigation,
  Route,
  Clock3,
  Thermometer,
  Wind,
  CloudRain,
  Sparkles,
  LoaderCircle,
  ArrowUpRight,
  MousePointer2,
  X,
} from "lucide-react";

import "./App.css";

setWorkerUrl(
  new URL("maplibre-gl/dist/maplibre-gl-worker.mjs", import.meta.url).href,
);

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const TOUR_STEPS = [
  {
    target: '[data-tour="origin"]',
    title: "Choose your starting point",
    description:
      "Enter your coordinates, select a point on the map, or use your current location.",
  },
  {
    target: '[data-tour="destination"]',
    title: "Choose your destination",
    description:
      "Set where you want to travel. You can enter coordinates or select a location directly on the map.",
  },
  {
    target: '[data-tour="preferences"]',
    title: "Personalize your comfort",
    description:
      "Adjust your preferred temperature and sensitivity to cold, heat, rain, and wind. Your preferences influence route recommendations.",
  },
  {
    target: '[data-tour="map"]',
    title: "Explore the map",
    description:
      "View your journey and compare the fastest route with the weather-personalized route.",
  },
  {
    target: '[data-tour="results"]',
    title: "Understand your route",
    description:
      "Compare distance, travel time, and comfort scores. You can also inspect the weather forecast along your route.",
  },
];
const INITIAL_ORIGIN = {
  latitude: "17.8772681",
  longitude: "79.8044951",
};

const INITIAL_DESTINATION = {
  latitude: "17.9745559",
  longitude: "79.6037279",
};

const INITIAL_PREFERENCES = {
  preferred_temperature: 25,
  cold_sensitivity: 0.7,
  heat_sensitivity: 0.6,
  rain_sensitivity: 0.8,
  wind_gust_sensitivity: 0.5,
};

function App() {
  const mapContainer = useRef(null);
  const mapRef = useRef(null);

  const locationMarkersRef = useRef([]);
  const pickingTargetRef = useRef(null);

  const [origin, setOrigin] = useState(INITIAL_ORIGIN);
  const [destination, setDestination] = useState(INITIAL_DESTINATION);

  const [preferences, setPreferences] = useState(INITIAL_PREFERENCES);

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [locating, setLocating] = useState(false);
  const [placeSearch, setPlaceSearch] = useState({
    origin: "",
    destination: "",
  });

  const [placeResults, setPlaceResults] = useState({
    origin: [],
    destination: [],
  });

  const [placeSearching, setPlaceSearching] = useState({
    origin: false,
    destination: false,
  });

  const [selectedPlace, setSelectedPlace] = useState({
    origin: "",
    destination: "",
  });

  const [selectedRoute, setSelectedRoute] = useState("personalized");
  const [pickingTarget, setPickingTarget] = useState(null);

  const [showTourWelcome, setShowTourWelcome] = useState(
    () => !localStorage.getItem("climaroute-tour-choice"),
  );

  const [tourStep, setTourStep] = useState(-1);

  // ------------------------------------------
  // MAP INITIALIZATION
  // ------------------------------------------

  useEffect(() => {
    if (!mapContainer.current || mapRef.current) return;

    const map = new Map({
      container: mapContainer.current,
      style: "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
      center: [79.5941, 17.9689],
      zoom: 12,
      attributionControl: true,
    });

    map.on("error", (event) => {
      console.error("MapLibre error:", event.error);
    });

    map.addControl(new NavigationControl(), "top-right");

    // Handle clicks when the user is selecting a location.
    map.on("click", (event) => {
      const target = pickingTargetRef.current;

      if (!target) return;

      const latitude = event.lngLat.lat.toFixed(7);
      const longitude = event.lngLat.lng.toFixed(7);

      if (target === "origin") {
        setOrigin({
          latitude,
          longitude,
        });
      }

      if (target === "destination") {
        setDestination({
          latitude,
          longitude,
        });
      }

      // Invalidate previously calculated routes.
      setResult(null);
      setError("");

      pickingTargetRef.current = null;
      setPickingTarget(null);
    });

    map.on("load", () => {
      map.addSource("routes", {
        type: "geojson",
        data: {
          type: "FeatureCollection",
          features: [],
        },
      });

      map.addLayer({
        id: "fastest-route-line",
        type: "line",
        source: "routes",
        filter: ["==", ["get", "route"], "fastest"],
        layout: {
          "line-join": "round",
          "line-cap": "round",
        },
        paint: {
          "line-color": "#27c5e8",
          "line-width": 9,
          "line-opacity": 0.75,
        },
      });

      map.addLayer({
        id: "personalized-route-line",
        type: "line",
        source: "routes",
        filter: ["==", ["get", "route"], "personalized"],
        layout: {
          "line-join": "round",
          "line-cap": "round",
        },
        paint: {
          "line-color": "#a78bfa",
          "line-width": 4,
          "line-opacity": 1,
          "line-dasharray": [2, 1],
        },
      });

      mapRef.current = map;
      map.__ready = true;

      window.dispatchEvent(new Event("climaroute-map-ready"));
    });

    return () => {
      locationMarkersRef.current.forEach((marker) => marker.remove());
      locationMarkersRef.current = [];

      map.remove();
      mapRef.current = null;
    };
  }, []);

  // ------------------------------------------
  // PLACE SEARCH
  // ------------------------------------------

  useEffect(() => {
    const timers = {};
    const controllers = {};

    ["origin", "destination"].forEach((target) => {
      const query = placeSearch[target].trim();

      if (query.length < 2 || selectedPlace[target] === query) {
        setPlaceResults((previous) => ({
          ...previous,
          [target]: [],
        }));

        setPlaceSearching((previous) => ({
          ...previous,
          [target]: false,
        }));

        return;
      }

      // Debounce requests to avoid excessive geocoding requests.
      timers[target] = setTimeout(async () => {
        const controller = new AbortController();
        controllers[target] = controller;

        setPlaceSearching((previous) => ({
          ...previous,
          [target]: true,
        }));

        try {
          const response = await axios.get(`${API_URL}/location/search`, {
            params: { query },
            signal: controller.signal,
          });

          setPlaceResults((previous) => ({
            ...previous,
            [target]: response.data.results || [],
          }));
        } catch (err) {
          if (!axios.isCancel(err)) {
            console.error("Place search failed:", err);
            setPlaceResults((previous) => ({
              ...previous,
              [target]: [],
            }));
          }
        } finally {
          if (!controller.signal.aborted) {
            setPlaceSearching((previous) => ({
              ...previous,
              [target]: false,
            }));
          }
        }
      }, 1000);
    });

    return () => {
      Object.values(timers).forEach(clearTimeout);
      Object.values(controllers).forEach((controller) => controller.abort());
    };
  }, [placeSearch, selectedPlace]);

  // ------------------------------------------
  // MAP PICKING CURSOR
  // ------------------------------------------

  useEffect(() => {
    const map = mapRef.current;

    if (!map) return;

    map.getCanvas().style.cursor = pickingTarget ? "crosshair" : "";
  }, [pickingTarget]);

  // ------------------------------------------
  // ORIGIN AND DESTINATION MARKERS
  // ------------------------------------------

  useEffect(() => {
    const updateLocationMarkers = () => {
      const map = mapRef.current;

      if (!map || !map.__ready) return;

      locationMarkersRef.current.forEach((marker) => marker.remove());
      locationMarkersRef.current = [];

      const addLocationMarker = (location, color, label) => {
        const element = document.createElement("div");

        element.className = "map-marker";
        element.style.backgroundColor = color;
        element.textContent = label;

        const marker = new Marker({
          element,
          anchor: "center",
        })
          .setLngLat([Number(location.longitude), Number(location.latitude)])
          .addTo(map);

        locationMarkersRef.current.push(marker);
      };

      if (
        Number.isFinite(Number(origin.latitude)) &&
        Number.isFinite(Number(origin.longitude)) &&
        origin.latitude !== "" &&
        origin.longitude !== ""
      ) {
        addLocationMarker(origin, "#22c5e8", "A");
      }

      if (
        Number.isFinite(Number(destination.latitude)) &&
        Number.isFinite(Number(destination.longitude)) &&
        destination.latitude !== "" &&
        destination.longitude !== ""
      ) {
        addLocationMarker(destination, "#a78bfa", "B");
      }
    };

    const map = mapRef.current;

    if (map?.__ready) {
      updateLocationMarkers();
    } else {
      window.addEventListener("climaroute-map-ready", updateLocationMarkers, {
        once: true,
      });

      return () => {
        window.removeEventListener(
          "climaroute-map-ready",
          updateLocationMarkers,
        );
      };
    }
  }, [origin, destination]);

  // ------------------------------------------
  // DRAW ROUTES
  // ------------------------------------------

  useEffect(() => {
    if (!result) {
      const map = mapRef.current;

      if (map?.__ready && map.getSource("routes")) {
        map.getSource("routes").setData({
          type: "FeatureCollection",
          features: [],
        });
      }

      return;
    }

    const updateMap = () => {
      const map = mapRef.current;

      if (!map || !map.__ready) return;

      const source = map.getSource("routes");

      if (!source) return;

      const features = [];

      const addRoute = (route, routeName) => {
        if (!route?.coordinates?.length) return;

        features.push({
          type: "Feature",
          properties: {
            route: routeName,
          },
          geometry: {
            type: "LineString",
            coordinates: route.coordinates.map((point) => [
              Number(point.longitude),
              Number(point.latitude),
            ]),
          },
        });
      };

      addRoute(result.fastest_route, "fastest");
      addRoute(result.personalized_route, "personalized");

      source.setData({
        type: "FeatureCollection",
        features,
      });

      const route =
        result[
          selectedRoute === "fastest" ? "fastest_route" : "personalized_route"
        ];

      if (route?.coordinates?.length) {
        const bounds = new LngLatBounds();

        route.coordinates.forEach((point) => {
          bounds.extend([Number(point.longitude), Number(point.latitude)]);
        });

        map.fitBounds(bounds, {
          padding: 90,
          maxZoom: 14,
          duration: 1000,
        });
      }
    };

    if (mapRef.current?.__ready) {
      updateMap();
    } else {
      window.addEventListener("climaroute-map-ready", updateMap, {
        once: true,
      });

      return () => {
        window.removeEventListener("climaroute-map-ready", updateMap);
      };
    }
  }, [result, selectedRoute]);

  // ------------------------------------------
  // LOCATION SELECTION
  // ------------------------------------------

  const startPickingLocation = (target) => {
    pickingTargetRef.current = target;
    setPickingTarget(target);

    setError("");
  };

  const cancelPickingLocation = () => {
    pickingTargetRef.current = null;
    setPickingTarget(null);
  };

  const useCurrentLocation = () => {
    if (!navigator.geolocation) {
      setError("Geolocation is not supported by your browser.");
      return;
    }

    setLocating(true);
    setError("");

    navigator.geolocation.getCurrentPosition(
      (position) => {
        const latitude = position.coords.latitude.toFixed(7);
        const longitude = position.coords.longitude.toFixed(7);

        setOrigin({ latitude, longitude });
        setResult(null);
        setLocating(false);

        const map = mapRef.current;

        if (map) {
          map.flyTo({
            center: [Number(longitude), Number(latitude)],
            zoom: 14,
            duration: 1200,
          });
        }
      },
      (locationError) => {
        const messages = {
          1: "Location permission denied. Please allow location access or enter coordinates manually.",
          2: "Your current location could not be determined. Please try again.",
          3: "Location request timed out. Please try again.",
        };

        setError(
          messages[locationError.code] ||
            "Unable to retrieve your current location.",
        );

        setLocating(false);
      },
      {
        enableHighAccuracy: true,
        timeout: 15000,
        maximumAge: 60000,
      },
    );
  };

  // ------------------------------------------
  // GUIDED APP TOUR
  // ------------------------------------------

  const startTour = () => {
    localStorage.setItem("climaroute-tour-choice", "in-progress");
    setShowTourWelcome(false);
    setTourStep(0);
  };

  const skipTour = () => {
    localStorage.setItem("climaroute-tour-choice", "skipped");
    setShowTourWelcome(false);
    setTourStep(-1);
  };

  const finishTour = () => {
    localStorage.setItem("climaroute-tour-choice", "completed");
    setTourStep(-1);
    setShowTourWelcome(false);
  };

  const nextTourStep = () => {
    if (tourStep === TOUR_STEPS.length - 1) {
      finishTour();
    } else {
      setTourStep((previous) => previous + 1);
    }
  };

  const previousTourStep = () => {
    setTourStep((previous) => Math.max(0, previous - 1));
  };

  // Highlight the current section during the tour.
  useEffect(() => {
    document
      .querySelectorAll(".tour-highlight")
      .forEach((element) => element.classList.remove("tour-highlight"));

    if (tourStep < 0) return;

    const currentStep = TOUR_STEPS[tourStep];
    const target = document.querySelector(currentStep.target);

    if (!target) return;

    target.scrollIntoView({
      behavior: "smooth",
      block: "center",
    });

    target.classList.add("tour-highlight");

    return () => {
      target.classList.remove("tour-highlight");
    };
  }, [tourStep]);

  const handleLocationChange = (target, key, value) => {
    if (target === "origin") {
      setOrigin((previous) => ({
        ...previous,
        [key]: value,
      }));
    } else {
      setDestination((previous) => ({
        ...previous,
        [key]: value,
      }));
    }

    setResult(null);
  };

  const handlePlaceSearch = (target, value) => {
    setPlaceSearch((previous) => ({
      ...previous,
      [target]: value,
    }));

    setSelectedPlace((previous) => ({
      ...previous,
      [target]: "",
    }));

    setPlaceResults((previous) => ({
      ...previous,
      [target]: [],
    }));
  };

  const selectPlace = (target, place) => {
    const latitude = place.latitude.toFixed(7);
    const longitude = place.longitude.toFixed(7);
    const label = place.name || place.display_name;

    if (target === "origin") {
      setOrigin({ latitude, longitude });
    } else {
      setDestination({ latitude, longitude });
    }

    setPlaceSearch((previous) => ({
      ...previous,
      [target]: label,
    }));

    setSelectedPlace((previous) => ({
      ...previous,
      [target]: label,
    }));

    setPlaceResults((previous) => ({
      ...previous,
      [target]: [],
    }));

    setResult(null);
    setError("");
    setPickingTarget(null);
    pickingTargetRef.current = null;

    const map = mapRef.current;

    if (map) {
      map.flyTo({
        center: [Number(longitude), Number(latitude)],
        zoom: 14,
        duration: 1200,
      });
    }
  };

  // ------------------------------------------
  // PREFERENCES
  // ------------------------------------------

  const updatePreference = (key, value) => {
    setPreferences((previous) => ({
      ...previous,
      [key]: Number(value),
    }));
  };

  // ------------------------------------------
  // ROUTE API REQUEST
  // ------------------------------------------

  const recommendRoute = async (event) => {
    event.preventDefault();

    const originLat = Number(origin.latitude);
    const originLng = Number(origin.longitude);
    const destinationLat = Number(destination.latitude);
    const destinationLng = Number(destination.longitude);

    if (
      !Number.isFinite(originLat) ||
      !Number.isFinite(originLng) ||
      !Number.isFinite(destinationLat) ||
      !Number.isFinite(destinationLng)
    ) {
      setError("Please enter valid latitude and longitude values.");
      return;
    }

    if (
      Math.abs(originLat) > 90 ||
      Math.abs(destinationLat) > 90 ||
      Math.abs(originLng) > 180 ||
      Math.abs(destinationLng) > 180
    ) {
      setError("Please enter valid geographical coordinates.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await axios.post(`${API_URL}/route/recommend`, {
        origin: {
          latitude: originLat,
          longitude: originLng,
        },
        destination: {
          latitude: destinationLat,
          longitude: destinationLng,
        },
        preferences,
      });

      setResult(response.data);
      setSelectedRoute("personalized");
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          "Unable to generate a route. Check that the backend is running.",
      );
    } finally {
      setLoading(false);
    }
  };

  // ------------------------------------------
  // ACTIVE ROUTE METRICS
  // ------------------------------------------

  const activeRoute = result
    ? result[
        selectedRoute === "fastest" ? "fastest_route" : "personalized_route"
      ]
    : null;

  const metrics = activeRoute?.metrics;

  // ------------------------------------------
  // RENDER
  // ------------------------------------------

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-symbol animated-brand">
            <svg
              className="brand-route-svg"
              viewBox="0 0 48 48"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
            >
              <path
                className="brand-route-path"
                d="M10 35 C10 25 19 27 22 20 S32 11 38 13"
                stroke="white"
                strokeWidth="2.5"
                strokeLinecap="round"
              />

              <circle cx="10" cy="35" r="3.5" fill="#A78BFA" />

              <circle
                className="brand-destination"
                cx="38"
                cy="13"
                r="4"
                fill="#36C9E8"
              />

              <circle className="brand-moving-dot" r="3" fill="white">
                <animateMotion
                  dur="3s"
                  repeatCount="indefinite"
                  path="M10 35 C10 25 19 27 22 20 S32 11 38 13"
                />
              </circle>

              <circle
                className="brand-pulse"
                cx="38"
                cy="13"
                r="7"
                stroke="#36C9E8"
                strokeWidth="1"
              />
            </svg>
          </div>

          <div>
            <h1>
              ClimaRoute<span> AI</span>
            </h1>
            <p>Weather-aware navigation</p>
          </div>
        </div>

        <div className="sidebar-heading">
          <span>ROUTE PLANNER</span>
          <span className="live-indicator">● LIVE</span>
        </div>

        <form onSubmit={recommendRoute}>
          {/* ORIGIN */}

          <div className="location-field" data-tour="origin">
            <label>
              <MapPin size={16} />
              Starting point
            </label>
            <div className="place-search-wrapper">
              <input
                type="text"
                className="place-search-input"
                placeholder="Search starting place..."
                value={placeSearch.origin}
                onChange={(e) => handlePlaceSearch("origin", e.target.value)}
                autoComplete="off"
              />

              {placeSearching.origin && (
                <span className="place-search-status">Searching...</span>
              )}

              {placeResults.origin.length > 0 && (
                <div className="place-search-results">
                  {placeResults.origin.map((place, index) => (
                    <button
                      type="button"
                      className="place-search-result"
                      key={`${place.latitude}-${place.longitude}-${index}`}
                      onClick={() => selectPlace("origin", place)}
                    >
                      <MapPin size={15} />

                      <span>
                        <strong>{place.name}</strong>
                        <small>{place.display_name}</small>
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <input
              type="number"
              step="any"
              placeholder="Latitude"
              value={origin.latitude}
              onChange={(e) =>
                handleLocationChange("origin", "latitude", e.target.value)
              }
              required
            />

            <input
              type="number"
              step="any"
              placeholder="Longitude"
              value={origin.longitude}
              onChange={(e) =>
                handleLocationChange("origin", "longitude", e.target.value)
              }
              required
            />
            <button
              type="button"
              className="current-location-button"
              onClick={useCurrentLocation}
              disabled={locating}
            >
              <Navigation size={15} />
              {locating
                ? "Detecting your location..."
                : "Use my current location"}
            </button>

            <button
              type="button"
              className={`map-pick-button ${
                pickingTarget === "origin" ? "active" : ""
              }`}
              onClick={() => startPickingLocation("origin")}
            >
              <MousePointer2 size={14} />
              {pickingTarget === "origin"
                ? "Click map to select origin"
                : "Select origin on map"}
            </button>
          </div>

          {/* DESTINATION */}

          <div className="location-field" data-tour="destination">
            <label>
              <Navigation size={16} />
              Destination
            </label>

            <div className="place-search-wrapper">
              <input
                type="text"
                className="place-search-input"
                placeholder="Search destination..."
                value={placeSearch.destination}
                onChange={(e) =>
                  handlePlaceSearch("destination", e.target.value)
                }
                autoComplete="off"
              />

              {placeSearching.destination && (
                <span className="place-search-status">Searching...</span>
              )}

              {placeResults.destination.length > 0 && (
                <div className="place-search-results">
                  {placeResults.destination.map((place, index) => (
                    <button
                      type="button"
                      className="place-search-result"
                      key={`${place.latitude}-${place.longitude}-${index}`}
                      onClick={() => selectPlace("destination", place)}
                    >
                      <MapPin size={15} />

                      <span>
                        <strong>{place.name}</strong>
                        <small>{place.display_name}</small>
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <input
              type="number"
              step="any"
              placeholder="Latitude"
              value={destination.latitude}
              onChange={(e) =>
                handleLocationChange("destination", "latitude", e.target.value)
              }
              required
            />

            <input
              type="number"
              step="any"
              placeholder="Longitude"
              value={destination.longitude}
              onChange={(e) =>
                handleLocationChange("destination", "longitude", e.target.value)
              }
              required
            />

            <button
              type="button"
              className={`map-pick-button ${
                pickingTarget === "destination" ? "active" : ""
              }`}
              onClick={() => startPickingLocation("destination")}
            >
              <MousePointer2 size={14} />
              {pickingTarget === "destination"
                ? "Click map to select destination"
                : "Select destination on map"}
            </button>
          </div>

          {pickingTarget && (
            <div className="selection-notice">
              <MousePointer2 size={16} />

              <span>
                Select your{" "}
                {pickingTarget === "origin" ? "starting point" : "destination"}{" "}
                by clicking on the map.
              </span>

              <button
                type="button"
                onClick={cancelPickingLocation}
                aria-label="Cancel map selection"
              >
                <X size={15} />
              </button>
            </div>
          )}

          <div className="section-divider" />

          {/* COMFORT PREFERENCES */}

          <div className="preferences-heading" data-tour="preferences">
            <div>
              <Sparkles size={17} />
              <span>Comfort preferences</span>
            </div>
            <span>PERSONALIZED</span>
          </div>

          <div className="preference-control">
            <div className="preference-label">
              <span>
                <Thermometer size={15} />
                Preferred temperature
              </span>
              <strong>{preferences.preferred_temperature}°C</strong>
            </div>

            <input
              type="range"
              min="10"
              max="40"
              value={preferences.preferred_temperature}
              onChange={(e) =>
                updatePreference("preferred_temperature", e.target.value)
              }
            />
          </div>

          {[
            {
              key: "cold_sensitivity",
              label: "Cold sensitivity",
              icon: <Thermometer size={15} />,
            },
            {
              key: "heat_sensitivity",
              label: "Heat sensitivity",
              icon: <Thermometer size={15} />,
            },
            {
              key: "rain_sensitivity",
              label: "Rain sensitivity",
              icon: <CloudRain size={15} />,
            },
            {
              key: "wind_gust_sensitivity",
              label: "Wind sensitivity",
              icon: <Wind size={15} />,
            },
          ].map((item) => (
            <div className="preference-control" key={item.key}>
              <div className="preference-label">
                <span>
                  {item.icon}
                  {item.label}
                </span>

                <strong>{preferences[item.key].toFixed(1)}</strong>
              </div>

              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={preferences[item.key]}
                onChange={(e) => updatePreference(item.key, e.target.value)}
              />
            </div>
          ))}

          <button className="recommend-button" type="submit" disabled={loading}>
            {loading ? (
              <>
                <LoaderCircle className="spin" size={18} />
                Finding routes...
              </>
            ) : (
              <>
                <Sparkles size={18} />
                Find best route
                <ArrowUpRight size={17} />
              </>
            )}
          </button>
        </form>

        {error && <div className="error-message">{error}</div>}

        <div className="sidebar-footer">
          <span className="status-dot" />
          <span>Warangal, Telangana</span>
          <span>India</span>
        </div>
      </aside>

      {/* MAIN DASHBOARD */}

      <main className="main-content">
        <header className="topbar">
          <div>
            <p className="eyebrow">PERSONALIZED ROUTE INTELLIGENCE</p>
            <h2>Explore your journey</h2>
          </div>

          <div className="topbar-actions">
            <button
              type="button"
              className="replay-tour-button"
              onClick={startTour}
            >
              <Sparkles size={14} />
              Replay tour
            </button>

            <div className="topbar-status">
              <span className="status-dot" />
              API Connected
            </div>
          </div>
        </header>
        <div className="coverage-banner">
          <div className="coverage-banner-content">
            <div className="coverage-badge">
              <span className="coverage-dot" />
              CURRENT COVERAGE
            </div>

            <div className="coverage-message">
              <strong>
                ClimaRoute AI is currently available in Warangal, Telangana.
              </strong>
              <span>
                Weather-aware navigation for Warangal. Expanding to more cities
                across India — coming soon!
              </span>
            </div>

            <div className="coverage-icon">
              <MapPin size={22} />
            </div>
          </div>

          <div className="coverage-marquee">
            <div className="coverage-marquee-track">
              {Array.from({ length: 2 }).map((_, index) => (
                <span key={index}>
                  CURRENTLY IN WARANGAL
                  <span> ✦ </span>
                  MORE CITIES COMING SOON
                  <span> ✦ </span>
                  EXPANDING ACROSS INDIA
                  <span> ✦ </span>
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* MAP */}

        <section className="map-section" data-tour="map">
          <div className="map-header">
            <div>
              <h3>Route visualization</h3>
              <p>Weather-aware navigation across Warangal</p>
            </div>

            <div className="map-legend">
              <span>
                <i className="legend-fastest" />
                Fastest
              </span>

              <span>
                <i className="legend-personalized" />
                Personalized
              </span>
            </div>
          </div>

          <div className="map-container">
            <div ref={mapContainer} className="map-canvas" />

            {!result && !pickingTarget && (
              <div className="map-placeholder">
                <div className="placeholder-icon">
                  <Route size={28} />
                </div>

                <h3>Your journey starts here</h3>

                <p>
                  Select your starting point and destination using the map or
                  enter coordinates manually.
                </p>
              </div>
            )}

            {pickingTarget && (
              <div className="map-selection-banner">
                <MousePointer2 size={16} />
                Click on the map to select{" "}
                {pickingTarget === "origin"
                  ? "your starting point"
                  : "your destination"}
              </div>
            )}
          </div>
        </section>

        {/* ROUTE RESULTS */}

        <section className="results-section" data-tour="results">
          <div className="results-heading">
            <div>
              <h3>Route analysis</h3>
              <p>Compare travel time and weather comfort</p>
            </div>

            {result && <span className="success-tag">ROUTES GENERATED</span>}
          </div>

          {result ? (
            <>
              <div className="route-cards">
                <button
                  className={`route-card ${
                    selectedRoute === "fastest" ? "selected" : ""
                  }`}
                  onClick={() => setSelectedRoute("fastest")}
                  type="button"
                >
                  <div className="route-card-top">
                    <span className="route-icon fastest-icon">
                      <Clock3 size={19} />
                    </span>

                    <span className="route-type">FASTEST ROUTE</span>
                  </div>

                  <h2>
                    {result.fastest_route.metrics.travel_time_minutes}
                    <small> min</small>
                  </h2>

                  <p>
                    {result.fastest_route.metrics.distance_km} km
                    {" · "}
                    {result.fastest_route.metrics.average_comfort}/100 comfort
                  </p>
                </button>

                <button
                  className={`route-card ${
                    selectedRoute === "personalized" ? "selected" : ""
                  }`}
                  onClick={() => setSelectedRoute("personalized")}
                  type="button"
                >
                  <div className="route-card-top">
                    <span className="route-icon personalized-icon">
                      <Sparkles size={19} />
                    </span>

                    <span className="route-type">PERSONALIZED ROUTE</span>
                  </div>

                  <h2>
                    {result.personalized_route.metrics.travel_time_minutes}
                    <small> min</small>
                  </h2>

                  <p>
                    {result.personalized_route.metrics.distance_km} km
                    {" · "}
                    {result.personalized_route.metrics.average_comfort}/100
                    comfort
                  </p>
                </button>
              </div>
              {result.personalized_route_selected === false && (
                <div className="route-notice">
                  <div className="route-notice-icon">
                    <Sparkles size={19} />
                  </div>

                  <div>
                    <h4>Your fastest route is also your best comfort route</h4>
                    <p>
                      We couldn't find an alternative that meaningfully improves
                      weather comfort within your 15% detour limit. We've
                      selected the fastest route for your journey.
                    </p>
                  </div>
                </div>
              )}
              <div className="metrics-grid">
                <div className="metric-card">
                  <span>Distance</span>
                  <strong>{metrics.distance_km} km</strong>
                  <Route size={18} />
                </div>

                <div className="metric-card">
                  <span>Travel time</span>
                  <strong>{metrics.travel_time_minutes} min</strong>
                  <Clock3 size={18} />
                </div>

                <div className="metric-card">
                  <span>Average comfort</span>
                  <strong>{metrics.average_comfort}/100</strong>
                  <Sparkles size={18} />
                </div>

                <div className="metric-card">
                  <span>Minimum comfort</span>
                  <strong>{metrics.minimum_comfort}/100</strong>
                  <Wind size={18} />
                </div>
              </div>

              {/* ROUTE WEATHER CONDITIONS */}

              <div className="weather-panel">
                <div className="weather-panel-heading">
                  <div>
                    <h3>Weather along your route</h3>
                    <p>Travel-time-weighted forecast conditions</p>
                  </div>

                  <span className="weather-live-tag">FORECAST</span>
                </div>

                <div className="weather-grid">
                  <div className="weather-card">
                    <Thermometer size={20} />
                    <span>Feels like</span>
                    <strong>
                      {metrics.weather?.apparent_temperature ?? "--"}°C
                    </strong>
                  </div>

                  <div className="weather-card">
                    <Wind size={20} />
                    <span>Wind speed</span>
                    <strong>
                      {metrics.weather?.wind_speed_10m ?? "--"} km/h
                    </strong>
                  </div>

                  <div className="weather-card">
                    <Wind size={20} />
                    <span>Wind gusts</span>
                    <strong>
                      {metrics.weather?.wind_gusts_10m ?? "--"} km/h
                    </strong>
                  </div>

                  <div className="weather-card">
                    <CloudRain size={20} />
                    <span>Precipitation</span>
                    <strong>{metrics.weather?.precipitation ?? "--"} mm</strong>
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="empty-results">
              <Route size={23} />
              <p>Your route metrics will appear here.</p>
            </div>
          )}
        </section>
      </main>
      {/* FIRST-VISIT WELCOME */}

      {showTourWelcome && (
        <div className="tour-overlay">
          <div className="tour-welcome">
            <div className="tour-welcome-icon">
              <Sparkles size={28} />
            </div>

            <p className="tour-eyebrow">WELCOME TO CLIMAROUTE AI</p>

            <h2>Navigate with weather comfort in mind.</h2>

            <p>
              Let's take a quick tour and explore how ClimaRoute AI helps you
              find comfortable routes based on your preferences.
            </p>

            <button
              type="button"
              className="tour-primary-button"
              onClick={startTour}
            >
              Take a tour
              <ArrowUpRight size={16} />
            </button>

            <button
              type="button"
              className="tour-skip-button"
              onClick={skipTour}
            >
              Skip for now
            </button>
          </div>
        </div>
      )}

      {/* GUIDED TOUR */}

      {tourStep >= 0 && (
        <div className="tour-guide-panel">
          <div className="tour-guide-top">
            <span>CLIMAROUTE AI TOUR</span>

            <button type="button" onClick={skipTour} aria-label="Skip tour">
              <X size={17} />
            </button>
          </div>

          <div className="tour-progress">
            {TOUR_STEPS.map((step, index) => (
              <span
                key={step.target}
                className={index <= tourStep ? "active" : ""}
              />
            ))}
          </div>

          <p className="tour-step-count">
            STEP {tourStep + 1} OF {TOUR_STEPS.length}
          </p>

          <h3>{TOUR_STEPS[tourStep].title}</h3>

          <p className="tour-description">{TOUR_STEPS[tourStep].description}</p>

          <div className="tour-guide-actions">
            <button
              type="button"
              className="tour-back-button"
              onClick={previousTourStep}
              disabled={tourStep === 0}
            >
              Back
            </button>

            <button
              type="button"
              className="tour-next-button"
              onClick={nextTourStep}
            >
              {tourStep === TOUR_STEPS.length - 1 ? "Finish" : "Next"}
              <ArrowUpRight size={15} />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
