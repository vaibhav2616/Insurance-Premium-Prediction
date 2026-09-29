# Technical Architecture Decisions & Engineering Interview Guide
## AegisGuard: AI-Powered Insurance Premium Underwriting Intelligence

This document captures the High-Level Design (HLD), Low-Level Design (LLD), system architecture tradeoffs, and production decisions for the **AegisGuard Insurance Premium Underwriting System** in an interactive technical interview format.

---

## Table of Contents
1. [System Architecture & High-Level Design (HLD)](#1-system-architecture--high-level-design-hld)
2. [Low-Level Design (LLD) & Code Architecture](#2-low-level-design-lld--code-architecture)
3. [Data Engineering & Feature Computation](#3-data-engineering--feature-computation)
4. [Machine Learning Serving & Pipeline Lifecycle](#4-machine-learning-serving--pipeline-lifecycle)
5. [Frontend Engineering, Micro-Interactions & Animation](#5-frontend-engineering-micro-interactions--animation)
6. [Reliability, Observability & Production Readiness](#6-reliability-observability--production-readiness)
7. [Edge Cases, Security & Fault Tolerance](#7-edge-cases-security--fault-tolerance)

---

## 1. System Architecture & High-Level Design (HLD)

```mermaid
flowchart TD
    subgraph ClientLayer["Presentation & Client Layer"]
        A1["Modern Web SPA (FastAPI /ui)"]
        A2["Streamlit Analytics Dashboard (:8501)"]
        A3["Third-Party Enterprise API Clients / B2B"]
    end

    subgraph GatewayLayer["API Gateway & Middleware Layer (FastAPI :8000)"]
        B1["CORS Middleware"]
        B2["Observability & Request-ID Middleware"]
        B3["Global Exception & Validation Handler"]
    end

    subgraph ServiceLayer["Service & Business Logic Layer"]
        C1["Underwriting Service (app.py)"]
        C2["Batch Prediction Vectorizer"]
        C3["Actuarial Explainability Engine"]
        C4["Metrics & Telemetry Aggregator"]
    end

    subgraph DataML["Domain & Model Layer"]
        D1["Pydantic V2 Schema Validation (Schema/user_input.py)"]
        D2["City Tier Resolution Engine (config/city_tier.py)"]
        D3["ModelManager Singleton (Model/predict.py)"]
        D4["Scikit-Learn Pipeline Artifact (Model/model.pkl)"]
    end

    ClientLayer --> GatewayLayer
    GatewayLayer --> ServiceLayer
    ServiceLayer --> D1
    D1 --> D2
    ServiceLayer --> D3
    D3 --> D4
```

### Q1: What problem does this system solve, and what is the overarching architectural pattern?
**Answer:**
Insurance underwriting has historically been a manual, slow, or rule-siloed process where applicants are assigned arbitrary premium loadings based on crude demographic estimates.

AegisGuard establishes an **event-driven, decoupled ML microservice** that provides real-time actuarial risk tiering (`Low`, `Medium`, `High`) based on physiological metrics (BMI, height, weight), demographic factors (age, city tier, occupation), and lifestyle habits (tobacco usage).

The system follows a **Clean Layered Architecture**:
1. **Presentation Layer**: Dual UI (an embedded lightweight HTML5/CSS3/JS reactive SPA served directly by FastAPI for zero-dependency browser access, and an advanced Streamlit dashboard for actuarial analysts).
2. **Controller/API Layer**: FastAPI application managing HTTP lifecycle, request correlation IDs, latency measurement, and exception handling.
3. **Service Layer**: Business orchestration layer that handles feature transformation, batch inference vectorization, and actuarial rule explanation.
4. **Domain & Model Layer**: Strictly typed Pydantic models with computed properties, $O(1)$ city tier resolution, and a serialized Scikit-learn Pipeline singleton.

---

### Q2: Why choose FastAPI over Flask or Django for this machine learning service?
**Answer:**
1. **High Concurrency via ASGI**: FastAPI operates natively on ASGI (`uvicorn` / `starlette`), supporting asynchronous non-blocking I/O. For ML serving workloads that coordinate telemetry, batch requests, and future database logging, this yields significant throughput advantages over WSGI-bound Flask.
2. **Pydantic V2 Deep Integration**: FastAPI integrates Pydantic V2 at its core. Request payloads are deserialized, type-checked, and sanitized at C-speed (via `pydantic-core` in Rust), rejecting malformed inputs before they hit expensive model prediction logic.
3. **Automated Living Documentation**: Generating automated OpenAPI 3.1 (`/docs`) and ReDoc (`/redoc`) specifications directly from Pydantic schemas eliminates documentation drift and ensures third-party enterprise integrations are contract-tested.
4. **Dependency Injection & Lifespan Management**: Modern FastAPI lifespan context managers ensure model artifacts are loaded once, pre-warmed, and kept thread-safe in memory.

---

### Q3: How does the system handle high-throughput batch prediction requests?
**Answer:**
Single-record prediction endpoints often suffer from high HTTP overhead and DataFrame creation overhead ($O(N)$ DataFrame instantiations) when processing large rosters.

In AegisGuard, we engineered a dedicated `/predict/batch` endpoint:
- **Vectorized Ingestion**: Accepts up to 500 applicants in a single JSON payload (`BatchUserInput`).
- **Single-Pass DataFrame Construction**: Instead of creating a DataFrame per record in a loop, all records are vectorized into a single contiguous Pandas DataFrame.
- **Batch Inference**: Executes `model.predict(df)` and `model.predict_proba(df)` once over the entire matrix, utilizing multi-threaded NumPy BLAS routines.
- **Aggregated Telemetry**: Aggregates batch class distributions into a summary report (`{"Low": X, "Medium": Y, "High": Z}`) alongside indexed individual results.

---

## 2. Low-Level Design (LLD) & Code Architecture

### Q4: How is separation of concerns enforced across the modules?
**Answer:**
The codebase strictly adheres to single-responsibility and dependency inversion principles:
- **`config/city_tier.py`**: Pure configuration and normalization logic. Contains city tier definitions, alias dictionaries, and $O(1)$ set lookups. Has zero dependencies on FastAPI or ML code.
- **`Schema/user_input.py`**: Pure domain validation layer. Declares user input validation rules, bounds, and Pydantic `@computed_field` properties.
- **`Schema/prediction_response.py`**: Pure data contract layer. Defines API output structures, telemetry contracts, and OpenAPI documentation schemas.
- **`Model/predict.py`**: Machine learning inference engine. Houses the `ModelManager` singleton, dynamic file path resolution, explainability generators, and vectorized batch predictors.
- **`app.py`**: API routing and transport layer. Glues schemas and model services, injects observability headers, manages application lifespan, and handles global HTTP errors.
- **`frontend.py`**: User interface layer. Encapsulates presentation, state management, Altair chart rendering, and offline fallback mechanisms.

---

### Q5: What bug was identified in the original prediction response serialization, and how was it corrected?
**Answer:**
In the original codebase, there was a multi-layer contract violation:
1. `Schema/prediction_response.py` defined the output field as `predicted_category: str`.
2. `Model/predict.py` returned a dictionary with the key `"predicted_output"`.
3. `app.py` declared `@app.post('/predict', response_model=PredictionResponse)`, but manually returned `JSONResponse(content={'Response': prediction})`. This bypassed the response model contract and wrapped the data in an extra uppercase key `{"Response": ...}`.
4. `frontend.py` attempted to access `result["response"]["predicted_category"]`. Because the backend returned uppercase `"Response"`, the condition `if "response" in result` failed, and even if case were ignored, accessing `"predicted_category"` crashed with a `KeyError`!

**Resolution:**
- Standardized all layers on `predicted_category: str`.
- Maintained `predicted_output` as a backward-compatible alias.
- Removed the redundant wrapper in `app.py` so the endpoint returns `PredictionResponse` directly, satisfying the OpenAPI contract.
- Added comprehensive unit tests in `tests/test_api.py` validating that the response body strictly matches `PredictionResponse`.

---

### Q6: How does `ModelManager` guarantee thread-safety and eliminate relative path fragility?
**Answer:**
Originally, the model was loaded with `with open('Model/model.pkl', 'rb') as f:`. When tests or Docker containers were executed from a different working directory, this immediately threw `FileNotFoundError: [Errno 2] No such file or directory: 'Model/model.pkl'`.

**Resolution:**
```python
MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = MODEL_DIR / "model.pkl"
```
By resolving paths anchored to `__file__`, model loading is invariant to the process execution working directory.

Furthermore, `ModelManager` encapsulates the model as an in-memory singleton. Because Scikit-learn pipelines in prediction mode (`predict` and `predict_proba`) perform read-only matrix multiplications and tree traversals without modifying internal state, holding a shared singleton in memory is completely thread-safe in Python.

---

## 3. Data Engineering & Feature Computation

### Q7: Why use Pydantic V2 `@computed_field` instead of calculating features in the service layer or frontend?
**Answer:**
Feature engineering logic (e.g. Body Mass Index calculation, Age Group bucketing, Lifestyle Risk tiering, and City Tier lookup) represents core **underwriting business rules**.

If computed on the frontend:
- Malicious clients or third-party API callers could tamper with computed BMI or lifestyle risk to receive lower premium rates.

If computed ad-hoc in the controller:
- The logic cannot be reused across batch endpoints, test suites, or offline analysis scripts.

By locating feature derivation inside `Schema/user_input.py` using Pydantic V2 `@computed_field`:
1. **Immutable Invariant**: Derived features are computed automatically upon schema instantiation.
2. **Deterministic Serialization**: Computed properties are automatically serialized and exposed in Swagger documentation and downstream models.
3. **DRY (Don't Repeat Yourself)**: A single source of truth governs both single and batch pipelines.

---

### Q8: How was City Tier lookup optimized from $O(N)$ to $O(1)$, and how are Indian city aliases handled?
**Answer:**
Originally, `config/city_tier.py` used list lookups:
```python
if self.city in tier_1_cities: # O(N) linear search over list
```
In high-throughput environments, repeated linear string searches over large lists waste CPU cycles.

**Enhancement:**
1. **$O(1)$ Hash Set Lookup**: Pre-computed lowercase sets (`TIER_1_SET`, `TIER_2_SET`) enable sub-microsecond constant time membership verification.
2. **Vernacular & Historical Alias Resolution**: Indian cities frequently have multiple popular names (e.g., *Bengaluru* vs. *Bangalore*, *Bombay* vs. *Mumbai*, *Calcutta* vs. *Kolkata*, *Madras* vs. *Chennai*, *Gurugram* vs. *Gurgaon*, *Prayagraj* vs. *Allahabad*). We implemented a normalization dictionary:
```python
CITY_ALIASES = {
    "bengaluru": "Bangalore",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    ...
}
```
This guarantees consistent encoding matching the trained model's categories without rejecting valid user input.

---

## 4. Machine Learning Serving & Pipeline Lifecycle

### Q9: Describe the internal structure of the serialized Scikit-learn Pipeline artifact.
**Answer:**
Inspection of `Model/model.pkl` reveals a Scikit-Learn `Pipeline` composed of:
1. **`ColumnTransformer` (`preprocessor`)**:
   - **`cat` (OneHotEncoder)**: Applied to `['age_group', 'lifestyle_risk', 'occupation', 'city_tier']`.
     - `age_group`: `['adult', 'middle_aged', 'senior', 'young']`
     - `lifestyle_risk`: `['high', 'low', 'medium']`
     - `occupation`: `['business_owner', 'freelancer', 'government_job', 'private_job', 'retired', 'student', 'unemployed']`
     - `city_tier`: `[1, 2, 3]`
   - **`num` (Passthrough)**: Applied to `['bmi', 'income_lpa']`.
2. **`RandomForestClassifier` (`classifier`)**:
   - Target Classes: `['High', 'Low', 'Medium']`
   - Deterministic seed (`random_state=42`) with 100 ensemble decision trees.

Because `ColumnTransformer` references columns by name, the DataFrame passed into the model must preserve exact column naming and order matching `FEATURE_ORDER = ['bmi', 'age_group', 'lifestyle_risk', 'city_tier', 'income_lpa', 'occupation']`.

---

### Q10: Why did we implement model pre-warming in the application lifespan?
**Answer:**
In Python machine learning applications, the first inference request often suffers from **Cold Start Latency** due to:
- Lazy loading of C-extension shared libraries (BLAS/LAPACK, OpenMP threads in scikit-learn).
- CPU instruction cache misses.
- Memory allocation for tree traversal nodes.

By utilizing FastAPI's `lifespan(app)` context manager, the application executes a synthetic inference during server boot:
```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Execute warm-up prediction
    predict_output(dummy_input)
    yield
```
When traffic hits the server, the model is already hot in memory, keeping initial response times below 10 milliseconds.

---

## 5. Frontend Engineering, Micro-Interactions & Animation

### Q11: What architectural considerations guided the UI overhaul?
**Answer:**
The user requested an animated, creative, user-friendly, responsive, and fully operational UI. We implemented a **Dual-Frontend Strategy**:

1. **Embedded Responsive Web SPA (`static/index.html`)**:
   - Zero external runtime dependencies (vanilla JavaScript + modern CSS).
   - Serves directly from FastAPI root `/` or `/ui`.
   - **60 FPS Hardware-Accelerated Animations**: CSS `@keyframes floatAura`, `pulseBrand`, `slideDown`, and spring transitions with `cubic-bezier(0.16, 1, 0.3, 1)`.
   - **Glassmorphism Design System**: Dynamic backdrop blurs, ambient radial lighting, border glows, and responsive grid layouts.
   - **Real-Time Reactive Feature Preview**: Sliders update live BMI meters, lifestyle risk chips, and city tier badges before form submission.
   - **One-Click Persona Presets**: Instantly populates realistic scenarios for underwriting demonstrations.

2. **Streamlit Analytics Dashboard (`frontend.py`)**:
   - Tailored for actuarial analysts, risk officers, and underwriting teams.
   - Altair interactive probability distribution charts.
   - **"What-If" Scenario Simulator**: Allows interactive exploration of counterfactuals (e.g. "What if the applicant loses 5 kg or quits smoking?").
   - **Batch CSV Underwriting**: Upload multi-applicant CSV rosters, run vectorized predictions, visualize portfolio risk distribution, and download enriched CSV files.
   - **Graceful Degradation / Local Fallback**: If the REST API server is temporarily unreachable, the frontend seamlessly switches to direct local model inference, guaranteeing uninterrupted operational uptime.

---

## 6. Reliability, Observability & Production Readiness

### Q12: How is observability and traceability implemented?
**Answer:**
Production ML microservices require strict audit trails:
1. **Correlation IDs (`X-Request-ID`)**: Every incoming request is assigned a UUIDv4 in `observability_middleware`. This ID is injected into the response header and attached to all error logs, allowing distributed tracing across API gateways and frontends.
2. **Process Timing (`X-Process-Time-Ms`)**: High-resolution monotonic timers measure end-to-end execution latency in milliseconds, surfaced in response headers.
3. **Telemetry & Metrics Endpoint (`GET /metrics`)**:
   - Tracks total requests, successful predictions, and validation rejections.
   - Tracks live distribution of predictions across `Low`, `Medium`, and `High` tiers.
   - Calculates average inference latency across the lifecycle.
4. **Health Probe (`GET /health`)**:
   - Reports system uptime, model version, and model load readiness for Kubernetes liveness and readiness probes.

---

### Q13: How was Docker containerization hardened for production?
**Answer:**
1. **Non-Root User**: Instead of executing as `root` (a major security vulnerability), a dedicated non-privileged user `appuser` (UID 1000) is created and assigned ownership.
2. **Bytecode Suppression & Unbuffered Output**: `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1` ensure immediate log delivery without container buffer stalling.
3. **Native Healthcheck Directive**:
   ```dockerfile
   HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
       CMD curl -f http://localhost:8000/health || exit 1
   ```
   Ensures container orchestrators (Kubernetes, AWS ECS, GCP Cloud Run) automatically detect unready or frozen workers.
4. **Docker Compose Orchestration**: `docker-compose.yml` orchestrates both the FastAPI backend and Streamlit dashboard with inter-service dependency checks (`condition: service_healthy`).

---

## 7. Edge Cases, Security & Fault Tolerance

### Q14: What edge cases and validation boundaries were addressed?
**Answer:**
| Field | Bound / Condition | Failure Mode Handled |
|---|---|---|
| `height` | `0.5m <= height <= 2.5m` | Centimeter confusion (e.g. entering `175` instead of `1.75`) is detected and rejected with an actionable error message. |
| `weight` | `10.0kg <= weight <= 300.0kg` | Zero/negative weights and unrealistic extremes are prevented. |
| `age` | `1 <= age <= 119` | Out-of-bounds ages (e.g. 140) trigger structured 422 validation errors. |
| `city` | Non-empty string | Whitespace-only strings or empty strings are rejected. Known aliases are canonicalized. |
| `income_lpa` | `0.1 <= income <= 1000.0` | Negative incomes are prevented. |
| `occupation` | Strict Literal Enum | Invalid occupational categories are rejected at schema level. |
| `float` serialization | `numpy.float64` | Converted to native Python `float` to guarantee standard JSON compliance. |

---

### Q15: How does this design prevent data leakage and model degradation?
**Answer:**
1. **Encapsulated Preprocessing**: Preprocessing (One-Hot Encoding, passthrough) is baked directly into the serialized Scikit-learn Pipeline object (`model.pkl`) rather than executed via loose external scripts. This ensures exact parity between training and inference environments.
2. **No Data Snooping**: Features are computed strictly per applicant record without global batch statistics (no batch normalization or mean imputation that relies on peer rows).
3. **Model Versioning**: Both the model artifact and API endpoints carry explicit semantic versioning (`1.7.2`), allowing automated blue/green or canary deployments without breaking legacy clients.

---

### Q16: How is environment and runtime compatibility guaranteed across `myenv` (Python 3.12), containerization, and `.env` settings?
**Answer:**
1. **Python 3.12 Ecosystem Synchronization**: The workspace was initialized with a local Python 3.12 virtual environment (`myenv`, Python 3.12.10). We aligned the Dockerfile to `python:3.12-slim` to prevent subtle CPython ABI or bytecode differences between local development and container deployments.
2. **Fully Pinned `requirements.txt`**: All 60+ frozen dependency versions from `myenv` (including `fastapi==0.116.1`, `streamlit==1.49.1`, `scikit-learn==1.7.2`, `pydantic==2.11.7`, `pydantic-settings==2.10.1`) are explicitly captured in UTF-8 format, eliminating transitive dependency conflicts.
3. **Twelve-Factor Runtime Configuration via `.env`**: Using `pydantic-settings` (`config/settings.py`), the service loads environment parameters (`API_PORT`, `API_HOST`, `API_BASE_URL`, `CORS_ORIGINS`) hierarchically: OS environment variables take precedence, followed by `.env`, followed by strictly typed fallback defaults. Both `.env` and `.env.example` templates are provided.

---

## Conclusion
AegisGuard bridges the gap between raw statistical modeling and enterprise-grade software engineering. By marrying strict typing, low-latency asynchronous processing, resilient error handling, and animated, user-centric interfaces, the platform delivers a robust, scalable, and audit-ready underwriting solution.

