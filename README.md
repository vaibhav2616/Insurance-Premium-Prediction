# 🛡️ AegisGuard: AI-Powered Insurance Premium Underwriting System

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.116+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.49+-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Pydantic V2](https://img.shields.io/badge/Pydantic-V2-E92063.svg?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.7+-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel&logoColor=white)](https://insurance-premium-prediction-sand.vercel.app)

> 🚀 **Live Deployment**: [https://insurance-premium-prediction-sand.vercel.app](https://insurance-premium-prediction-sand.vercel.app)  
> 🖥️ **Web UI**: [https://insurance-premium-prediction-sand.vercel.app/ui](https://insurance-premium-prediction-sand.vercel.app/ui) · 📖 **Swagger API Docs**: [https://insurance-premium-prediction-sand.vercel.app/docs](https://insurance-premium-prediction-sand.vercel.app/docs) · ❤️ **Health**: [https://insurance-premium-prediction-sand.vercel.app/health](https://insurance-premium-prediction-sand.vercel.app/health)

A robust, enterprise-grade machine learning microservice and animated analytical platform for real-time insurance premium category underwriting (`Low`, `Medium`, `High`). Engineered with **High-Level Design (HLD)** and **Low-Level Design (LLD)** principles, strict type safety, dual-frontend interfaces, actuarial explainability, and vectorized batch inference.

---

## 🌟 Key Highlights

- **Robust Microservice Architecture**: FastAPI application with lifespan model pre-warming, observability middleware, correlation IDs (`X-Request-ID`), and sub-millisecond execution times.
- **Dual Animated User Interfaces**:
  1. **Embedded Web SPA (`/` and `/ui`)**: Fluid 60 FPS CSS keyframe animations, glassmorphism cards, ambient radial lighting, real-time reactive BMI/risk calculation, and one-click persona presets.
  2. **Streamlit Analytics Dashboard (`:8501`)**: Interactive Altair probability distributions, counterfactual "What-If" scenario simulator, and batch CSV underwriting.
- **Actuarial Explainability Engine**: Evaluates identified risk factors, protective health drivers, and provides personalized recommendations to help applicants lower their premium loading.
- **Vectorized Batch Processing**: High-throughput `/predict/batch` endpoint capable of processing hundreds of applicant records simultaneously.
- **Zero-Downtime Local Fallback**: Streamlit dashboard automatically falls back to the local model engine if the REST API is temporarily unreachable.
- **Extensive Test Coverage**: 100% passing automated unit and integration tests covering edge cases, validation boundaries, and API contracts.

---

## 🏗️ Architecture & High-Level Design (HLD)

```mermaid
flowchart TD
    subgraph Clients["User & Client Interfaces"]
        UI_SPA["Responsive Web SPA\n(FastAPI /ui)"]
        UI_ST["Streamlit Dashboard\n(Port 8501)"]
        CLIENT_EXT["B2B Enterprise API Clients\n(REST / JSON)"]
    end

    subgraph API_Gateway["FastAPI Gateway & Middleware Layer"]
        CORS["CORS Middleware"]
        TRACE["Traceability Middleware\n(X-Request-ID & Latency)"]
        ERR_HANDLER["Global Validation & Error Handler"]
    end

    subgraph Service_Domain["Service & Domain Logic Layer"]
        VALIDATOR["Pydantic V2 Input Schema\n(Schema/user_input.py)"]
        CITY_RES["O(1) City Tier & Alias Engine\n(config/city_tier.py)"]
        FEATURE_ENG["Computed Features\n(BMI, Lifestyle Risk, Age Group)"]
        EXPLAINER["Actuarial Explainability Engine\n(Model/predict.py)"]
    end

    subgraph ML_Core["Inference Engine Layer"]
        MODEL_MGR["ModelManager Singleton\n(Model/predict.py)"]
        PIPELINE["Scikit-Learn Pipeline\n(ColumnTransformer + RandomForest)"]
    end

    Clients --> API_Gateway
    API_Gateway --> VALIDATOR
    VALIDATOR --> CITY_RES
    VALIDATOR --> FEATURE_ENG
    FEATURE_ENG --> MODEL_MGR
    MODEL_MGR --> PIPELINE
    PIPELINE --> EXPLAINER
    EXPLAINER --> API_Gateway
```

---

## 🔄 End-to-End Workflow

```mermaid
sequenceDiagram
    autonumber
    actor User as Applicant / Underwriter
    participant UI as Web SPA / Streamlit UI
    participant API as FastAPI Gateway
    participant Schema as Pydantic V2 (UserInput)
    participant Model as Scikit-Learn Pipeline
    participant Explainer as Actuarial Explainability

    User->>UI: Enters physiological & demographic data
    UI->>UI: Computes live client-side reactive preview (BMI, Tier)
    User->>UI: Submits Underwriting Evaluation
    UI->>API: POST /predict (JSON Payload)
    API->>API: Injects X-Request-ID & Starts latency timer
    API->>Schema: Validate raw fields & derive computed fields
    Note over Schema: Derives BMI, Lifestyle Risk, Age Group, City Tier
    Schema-->>API: Validated feature dictionary
    API->>Model: Execute model.predict_proba()
    Model-->>API: Predicted Class ('Low') + Probability Matrix
    API->>Explainer: Synthesize risk drivers & actionable recommendations
    Explainer-->>API: Enriched Actuarial Decision
    API-->>UI: 200 OK (PredictionResponse Contract)
    UI->>User: Displays animated tier banner, probability chart & savings tips
```

1. **Input Submission**: Applicant provides demographic and health attributes (age, height, weight, income, tobacco habits, city, occupation).
2. **Pre-Flight Client Reactivity**: Real-time indicators calculate BMI category, lifestyle risk, and city tier dynamically before submission.
3. **Pydantic V2 Ingestion**: Strict server-side type and boundary validation enforces medical safety (rejects height in cm, out-of-bound ages, and empty strings).
4. **City Alias & Tier Mapping**: Resolves historical and vernacular aliases (e.g. *Bengaluru* -> *Bangalore*, *Bombay* -> *Mumbai*) and assigns Tier 1, 2, or 3 via $O(1)$ set lookups.
5. **Pipeline Vectorization**: Features are aligned with the exact column order expected by Scikit-Learn's `ColumnTransformer`.
6. **Inference & Risk Attribution**: Computes class probabilities and applies rule-based heuristic attribution to output personalized wellness tips.
7. **Telemetry & Delivery**: Updates system request metrics and returns a standardized response containing UUID traceability tokens.

---

## 📂 Project Structure

```text
Insurance Premium/
├── app.py                     # FastAPI application & API routers
├── frontend.py                # Streamlit analytics & batch dashboard
├── requirements.txt           # Production dependencies (UTF-8)
├── Dockerfile                 # Hardened, non-root container configuration
├── docker-compose.yml         # Multi-service container orchestration
├── decisions.md               # Technical HLD/LLD interview decision record
├── README.md                  # System overview and deployment guide
├── insurance.csv              # Actuarial training dataset
│
├── config/
│   └── city_tier.py           # O(1) city tier mapping and alias resolver
│
├── Model/
│   ├── __init__.py
│   ├── model.pkl              # Serialized Scikit-Learn Pipeline artifact
│   └── predict.py             # Inference lifecycle, batching & explainability
│
├── Schema/
│   ├── __init__.py
│   ├── user_input.py          # Pydantic V2 input & batch schemas
│   └── prediction_response.py # Output contracts, health & telemetry schemas
│
├── static/
│   └── index.html             # Embedded responsive animated Web SPA
│
└── tests/
    └── test_api.py            # Automated unit & integration test suite
```

---

## 🚀 Quick Start Guide

### Option 1: Run with Local Python Virtual Environment

1. **Activate the Environment**:
   ```powershell
   # Windows PowerShell
   .\myenv\Scripts\Activate.ps1
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the FastAPI Backend**:
   ```bash
   uvicorn app:app --host 127.0.0.1 --port 8000 --reload
   ```
   - Interactive Web UI: [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui)
   - OpenAPI Swagger Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
   - System Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

4. **Start the Streamlit Analytics Dashboard** (in a separate terminal):
   ```bash
   streamlit run frontend.py --server.port 8501
   ```
   - Analytics Dashboard: [http://localhost:8501](http://localhost:8501)

---

### Option 2: Run with Docker Compose

Spin up both services with one command:
```bash
docker compose up --build
```
- **Web SPA & API**: `http://localhost:8000`
- **Streamlit Analytics**: `http://localhost:8501`

---

## 🧪 Running Automated Tests

Run the complete test suite with Python's built-in test runner:
```bash
python -m unittest discover tests -v
```
All 13 unit and integration tests execute in under 0.2 seconds with zero test failures.

---

## 📘 API Reference

### 1. `POST /predict`
Evaluates a single applicant's premium category.

**Sample Request**:
```json
{
  "age": 28,
  "weight": 68.0,
  "height": 1.75,
  "income_lpa": 14.5,
  "smoker": false,
  "city": "Bengaluru",
  "occupation": "private_job"
}
```

**Sample Response (200 OK)**:
```json
{
  "predicted_category": "Low",
  "predicted_output": "Low",
  "confidence": 0.84,
  "class_probabilities": {
    "High": 0.02,
    "Low": 0.84,
    "Medium": 0.14
  },
  "health_score": 85,
  "risk_factors": [
    "Tier 1 metro residence correlates with higher average medical procedure costs."
  ],
  "positive_factors": [
    "Optimal BMI (22.2) supports lower underwriting risk.",
    "Non-smoker status with low lifestyle risk profile.",
    "Favorable age bracket (adult) reduces baseline morbidity risk."
  ],
  "recommendations": [
    "Maintain existing active lifestyle and routine annual preventive health screenings."
  ],
  "calculated_features": {
    "bmi": 22.2,
    "bmi_category": "normal",
    "age_group": "adult",
    "lifestyle_risk": "low",
    "city_tier": 1,
    "normalized_city": "Bangalore"
  }
}
```

### 2. `POST /predict/batch`
Processes up to 500 applicants simultaneously using vectorized NumPy execution.

### 3. `GET /health`
Liveness probe returning server status, model readiness, and uptime.

### 4. `GET /metrics`
Operational telemetry reporting total requests, successful predictions, latency, and class distribution.

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).
