# 🌦️ ClimaRoute AI
### Personalized Weather-Aware Route Recommendation System

ClimaRoute AI is an intelligent navigation platform that recommends routes based not only on distance and travel time but also on predicted weather conditions and individual comfort preferences.

Traditional navigation systems primarily optimize routes based on distance or estimated travel time. However, weather conditions such as extreme temperatures, strong winds, humidity, and rainfall can significantly affect outdoor travel experiences.

ClimaRoute AI addresses this problem by combining **Deep Learning, Machine Learning, Weather Forecasting, Geospatial Data, and Graph Algorithms** to identify routes that offer better weather comfort while maintaining reasonable travel times.

---

# 1. Problem Statement

Most navigation applications focus on finding the shortest or fastest route between two geographical locations.

However, the shortest route is not necessarily the most comfortable route.

Consider two possible routes:

- Route A takes 20 minutes but experiences uncomfortable temperatures and strong winds.
- Route B takes 23 minutes but offers more favorable weather conditions.

A person who prefers cooler temperatures and lower wind speeds might prefer Route B, even though it takes slightly longer.

Traditional navigation systems generally do not incorporate personalized weather comfort into route recommendations.

**ClimaRoute AI introduces weather comfort as an additional optimization factor in navigation.**

# 2. Project Objectives

The primary objectives are:

1. Collect and process historical weather data across geographical locations in India.
2. Predict upcoming weather conditions using deep learning.
3. Predict rainfall using machine learning.
4. Estimate personalized weather comfort based on individual preferences.
5. Integrate weather information with geographical road networks.
6. Generate and evaluate alternative routes.
7. Recommend routes that balance travel time and personalized weather comfort.

The historical weather dataset covers multiple locations across India, while the initial operational road-network implementation focuses on Warangal, Telangana.

# 3. Key Features

- **Personalized Weather Preferences:** Evaluate weather conditions according to individual comfort preferences.
- **Weather Forecasting:** Predict upcoming weather conditions using an LSTM model.
- **Rainfall Prediction:** Estimate rainfall probability and intensity using XGBoost.
- **Comfort Prediction:** Generate personalized weather comfort scores using XGBoost.
- **Weather-Aware Navigation:** Evaluate alternative routes using weather information.
- **Detour-Constrained Optimization:** Balance route comfort and travel time using a maximum 15% detour constraint.
- **Interactive Map:** Select geographical locations and visualize route recommendations.
- **Location Search:** Search for starting points and destinations.

# 4. System Architecture

ClimaRoute AI consists of five major components:

1. Weather Data Collection
2. Weather Forecasting
3. Rainfall Prediction
4. Personalized Comfort Prediction
5. Weather-Aware Route Optimization

### High-Level Architecture

```mermaid
flowchart TD
    A[Open-Meteo Historical Weather API] --> B[Weather Data Collection]
    B --> C[Data Cleaning and Preprocessing]
    C --> D[Historical Weather Dataset]

    D --> E[LSTM Weather Forecasting]
    D --> F[XGBoost Rainfall Prediction]
    D --> G[XGBoost Comfort Prediction]

    H[OpenStreetMap] --> I[Road Network Construction]

    E --> J[Predicted Weather]
    F --> J
    G --> K[Personalized Comfort Scores]

    I --> L[Route Optimization]
    J --> L
    K --> L

    L --> M[FastAPI Backend]
    M --> N[React Frontend]
    N --> O[Interactive Navigation Interface]
```

# 5. Weather Data Collection

## Data Source

Historical weather information is collected using the Open-Meteo Historical Weather API.

API:

https://archive-api.open-meteo.com/v1/archive

## Dataset Statistics

| Metric | Value |
|---|---:|
| Geographical coverage | India |
| Unique geographical grid points | 289 |
| Collection period | January–December 2024 |
| Total hourly records | 2,538,576 |
| Temporal resolution | Hourly |
| Missing values after validation | 0 |
| Duplicate records after validation | 0 |

The geographical grid covers different regions of India, allowing the models to learn weather patterns across diverse locations.

## Weather Features

The following meteorological variables were collected:

| Feature | Description |
|---|---|
| `temperature_2m` | Air temperature at 2 metres |
| `apparent_temperature` | Feels-like temperature |
| `relative_humidity_2m` | Relative humidity |
| `wind_speed_10m` | Wind speed at 10 metres |
| `wind_direction_10m` | Wind direction |
| `wind_gusts_10m` | Wind gust speed |
| `precipitation` | Precipitation amount |
| `cloud_cover` | Cloud coverage percentage |
| `shortwave_radiation` | Incoming shortwave solar radiation |

Additional geographical information includes latitude, longitude, elevation, and location identifiers.

## Data Collection Pipeline

1. Generate geographical grid points across India.
2. Collect hourly weather information using the Open-Meteo API.
3. Process API requests in batches.
4. Handle request failures and rate limits using retry mechanisms.
5. Validate individual location datasets.
6. Check missing values and duplicate records.
7. Combine location datasets into a unified dataset.
8. Prepare time-series data for model training.

The final dataset contains more than 2.5 million hourly weather observations.

# 6. Machine Learning and Deep Learning Models

ClimaRoute AI uses multiple models for different prediction tasks.

Each model has a specific responsibility in the overall system.

## 6.1 LSTM – Next-Hour Weather Forecasting

**Objective:** Predict upcoming weather conditions using historical time-series observations.

Long Short-Term Memory (LSTM) is a type of recurrent neural network designed to learn temporal dependencies in sequential data.

Weather conditions are time-dependent. Temperature, wind speed, humidity, and precipitation at a particular hour can be influenced by previous observations.

An LSTM model learns these temporal patterns using historical weather sequences.

### Input

- 24 consecutive hourly observations.
- Multiple meteorological features.

### Predicted Variables

The model predicts the following next-hour weather conditions:

- Apparent temperature
- Wind speed
- Wind gusts
- Precipitation
- Relative humidity

### Processing Pipeline

```text
Historical Weather Data
        |
        v
Feature Selection
        |
        v
Feature Scaling
        |
        v
24-Hour Sequence Generation
        |
        v
LSTM Model
        |
        v
Next-Hour Prediction
        |
        v
Inverse Scaling
        |
        v
Predicted Weather Conditions
```

### Why LSTM?

- Learns temporal dependencies in sequential data.
- Captures patterns across consecutive observations.
- Suitable for time-series forecasting.
- Uses historical context to generate future predictions.

## 6.2 XGBoost – Rainfall Prediction

**Objective:** Predict rainfall occurrence and estimate rainfall intensity.

Rainfall is an important factor in determining outdoor travel comfort.

An XGBoost-based approach is implemented using two prediction stages.

### Stage 1: Rainfall Classification

A classification model estimates whether rainfall is likely to occur.

### Stage 2: Rainfall Regression

A regression model estimates the rainfall intensity.

The outputs of both stages are combined to generate the rainfall prediction.

### Why XGBoost?

- Captures nonlinear relationships.
- Works effectively with structured tabular datasets.
- Learns interactions between meteorological variables.
- Provides an efficient gradient-boosting approach.

## 6.3 XGBoost – Personalized Comfort Prediction

**Objective:** Estimate how comfortable a set of weather conditions is for an individual.

Weather comfort is subjective.

For example:

- One person may prefer cooler temperatures.
- Another person may prefer warmer conditions.
- Some individuals may be sensitive to strong winds.
- Rainfall can negatively affect outdoor travel comfort.

ClimaRoute AI incorporates individual preferences into its comfort prediction component.

### Input Weather Features

- Apparent temperature
- Precipitation
- Wind gust speed

### Personalization

The user's weather preferences are passed to the XGBoost comfort model.

The model produces comfort scores that are subsequently used by the route optimization component.

The objective is to evaluate weather conditions according to individual preferences rather than relying exclusively on fixed comfort categories.

# 7. Road Network Construction

## Data Source

The road network is constructed using OpenStreetMap data and OSMnx.

Technologies:

- OpenStreetMap
- OSMnx
- NetworkX
- GeoPandas

## Warangal Road Network

The expanded Warangal road network contains:

| Metric | Value |
|---|---:|
| Nodes | 59,829 |
| Edges | 151,974 |
| Geographic coverage | Warangal region |

The road network is represented as a graph.

- Nodes represent geographical road-network locations.
- Edges represent connections between road nodes.
- Edge attributes contain road and weather-related information.

## Weather Integration

Weather information is associated with road-network locations and edges.

The routing implementation uses the following attributes:

- Apparent temperature
- Wind speed
- Wind gusts
- Relative humidity
- Precipitation
- Travel time
- Comfort score

Edges without valid weather coverage are removed before route optimization.

# 8. Personalized Route Optimization

This is the central component of ClimaRoute AI.

The routing engine attempts to identify routes that provide a balance between travel time and personalized weather comfort.

## Step 1: Source and Destination Selection

The user selects:

- Starting location
- Destination
- Personal weather comfort preferences

The geographical coordinates are mapped to their nearest road-network nodes.

A maximum snapping distance of 2,000 metres is enforced.

## Step 2: Generate Candidate Routes

The routing system generates candidate paths between the source and destination.

Travel time is considered when identifying the initial route and evaluating alternatives.

## Step 3: Calculate Personalized Comfort Scores

Weather conditions associated with road-network nodes are passed to the comfort prediction model.

The model generates personalized comfort scores based on the user's preferences.

These scores are used to evaluate the comfort of different route alternatives.

## Step 4: Apply the Detour Constraint

The system uses a maximum detour limit of 15%.

This prevents the algorithm from recommending routes that are significantly longer simply because they offer better weather conditions.

The constraint is:

\[
T_{\text{candidate}} \leq 1.15 \times T_{\text{baseline}}
\]

Where:

- \(T_{\text{candidate}}\) represents candidate route travel time.
- \(T_{\text{baseline}}\) represents baseline route travel time.

## Step 5: Select the Preferred Route

Candidate routes are compared using their predicted comfort scores and travel times.

The implementation evaluates up to 100 alternative routes and uses a minimum comfort-improvement threshold of 0.5.

The final selection aims to provide a meaningful improvement in weather comfort without exceeding the allowed travel-time detour.

### Routing Configuration

| Parameter | Value |
|---|---:|
| Maximum detour | 15% |
| Maximum alternative routes | 100 |
| Minimum comfort improvement | 0.5 |
| Maximum snapping distance | 2,000 metres |

# 9. Technology Stack

### Machine Learning and Data Science

- Python
- TensorFlow
- Keras
- XGBoost
- Scikit-learn
- NumPy
- Pandas
- SciPy
- Joblib

### Geospatial Processing and Routing

- OpenStreetMap
- OSMnx
- NetworkX
- GeoPandas
- Shapely

### Backend

- FastAPI
- Uvicorn
- Pydantic
- Requests
- HTTPX

### Frontend

- React
- Vite
- JavaScript
- CSS
- MapLibre GL

### Deployment and Development

- Git
- GitHub
- Vercel
- Render
- Docker

# 10. Application Workflow

The application follows this workflow:

1. The user opens the ClimaRoute AI frontend.
2. The user selects a starting location and destination.
3. The user configures personal weather comfort preferences.
4. The frontend sends the request to the FastAPI backend.
5. The backend retrieves or predicts relevant weather conditions.
6. The comfort prediction component evaluates the weather using the user's preferences.
7. The routing component evaluates candidate routes.
8. The route selection algorithm identifies a suitable alternative under the detour constraint.
9. The frontend visualizes the recommended route and associated information.

# 11. Backend API

The FastAPI backend exposes the following endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Check backend health |
| `/location/search` | GET | Search geographical locations |
| `/predict/next-hour` | POST | Generate next-hour weather predictions |
| `/route/recommend` | POST | Generate personalized route recommendations |

Interactive API documentation is available through FastAPI Swagger UI:

```text
http://127.0.0.1:8000/docs
```

# 12. Project Structure

```text
ClimaRouteAI/
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   ├── App.jsx
│   │   └── App.css
│   ├── index.html
│   └── package.json
│
├── src/
│   ├── api/
│   │   └── main.py
│   │
│   ├── models/
│   │   ├── predict_weather.py
│   │   ├── predict_rainfall.py
│   │   └── predict_next_hour_weather.py
│   │
│   ├── comfort/
│   │   └── predict_comfort.py
│   │
│   └── routing/
│       └── route_service_expanded.py
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── requirements.txt
├── .gitignore
└── README.md
```

# 13. Local Installation and Setup

## Prerequisites

- Python 3.11
- Node.js and npm
- Git

## Clone the Repository

```bash
git clone https://github.com/kathrojusaikrishna/ClimaRouteAI.git

cd ClimaRouteAI
```

## Backend Setup

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate it:

macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the backend from the project root:

```bash
PYTHONPATH="$(pwd)" uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Backend URL:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

## Frontend Setup

Open another terminal:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Create a `.env` file inside the frontend directory:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Start the development server:

```bash
npm run dev
```

Frontend URL:

```text
http://localhost:5173
```

# 14. Deployment

ClimaRoute AI uses a separate frontend and backend deployment architecture.

| Component | Platform | Technology |
|---|---|---|
| Frontend | Vercel | React + Vite |
| Backend | Render | FastAPI |
| Source code | GitHub | Version control |

The frontend communicates with the backend using the `VITE_API_URL` environment variable.

The backend configures cross-origin access using the `FRONTEND_URL` environment variable.

# 15. Challenges and Engineering Decisions

## Large-Scale Weather Data Collection

Collecting weather information across hundreds of geographical points creates a large time-series dataset.

**Approach:** Implemented batch API requests, retry mechanisms, data validation, and dataset consolidation.

## Time-Series Weather Forecasting

Weather prediction requires understanding temporal dependencies.

**Approach:** Used LSTM networks with 24-hour historical sequences to predict next-hour weather conditions.

## Personalized Comfort Estimation

A fixed comfort score cannot represent every individual's weather preferences.

**Approach:** Incorporated individual preferences into the comfort prediction component.

## Geospatial Route Optimization

The road network contains tens of thousands of nodes and edges.

**Approach:** Used OSMnx and NetworkX to construct and process the road network and evaluate route alternatives.

## Balancing Comfort and Travel Time

A route with better weather conditions may require additional travel time.

**Approach:** Introduced a 15% maximum detour constraint to balance weather comfort and travel efficiency.

# 16. Future Enhancements

- Expand operational road-network coverage to additional Indian cities.
- Integrate more frequent weather updates.
- Improve model performance through systematic evaluation and hyperparameter tuning.
- Improve route optimization efficiency.
- Introduce more advanced personalized comfort preference calibration.
- Incorporate additional weather variables into comfort prediction.
- Evaluate recommendations using real-world travel observations.
- Improve model explainability and route-selection transparency.

# 17. Key Project Metrics

| Category | Metric |
|---|---:|
| Historical weather records | 2,538,576 |
| Geographical grid points | 289 |
| Weather collection period | 12 months |
| Weather forecasting model | LSTM |
| Rainfall prediction model | XGBoost |
| Comfort prediction model | XGBoost |
| Road-network nodes | 59,829 |
| Weather-valid road edges | 151,974 |
| Maximum route detour | 15% |
| Maximum alternative routes | 100 |

These metrics represent the scale of the dataset and the implemented system configuration.

# 18. Conclusion

ClimaRoute AI explores how deep learning, machine learning, weather forecasting, and graph algorithms can be combined to improve outdoor navigation.

Instead of treating every route as a simple distance or travel-time problem, the project introduces personalized weather comfort as an additional factor in route selection.

By combining large-scale historical weather data, LSTM-based forecasting, XGBoost prediction models, and geospatial road-network analysis, ClimaRoute AI demonstrates an approach to more intelligent and personalized navigation.

---

## Author

**K. Saikrishna**

B.Tech – IIIT Kottayam

GitHub: https://github.com/kathrojusaikrishna

**Project:** ClimaRoute AI
