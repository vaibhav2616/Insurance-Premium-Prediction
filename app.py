"""AegisGuard Insurance Premium Underwriting Intelligence API.

Robust FastAPI implementation following High-Level and Low-Level Architecture principles:
- Lifespan model warming and resource lifecycle management
- Observability with Request ID and Latency instrumentation middleware
- In-memory metrics tracking
- Vectorized batch inference support
- Dual-mode root route (serves animated Web UI for browsers, JSON for API clients)
"""

from contextlib import asynccontextmanager
from pathlib import Path
import time
import uuid
from typing import Dict, Any

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from config.settings import settings
from Schema.user_input import UserInput, BatchUserInput
from Schema.prediction_response import (
    PredictionResponse,
    BatchPredictionResponse,
    BatchPredictionItem,
    HealthResponse,
    ModelInfoResponse,
    CalculatedFeatures,
)
from Model.predict import (
    predict_output,
    predict_batch,
    MODEL_VERSION,
    _model_manager,
    FEATURE_ORDER,
)

# Application startup timestamp
START_TIME = time.time()

# In-memory Operational Telemetry
TELEMETRY: Dict[str, Any] = {
    "total_requests": 0,
    "successful_predictions": 0,
    "prediction_distribution": {"Low": 0, "Medium": 0, "High": 0},
    "validation_errors": 0,
    "total_latency_ms": 0.0,
}

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager: handles model warm-up and graceful shutdown."""
    # Warm-up inference pipeline on startup to prevent cold-start delay on first user query
    try:
        dummy_input = {
            "bmi": 22.0,
            "age_group": "adult",
            "lifestyle_risk": "low",
            "city_tier": 1,
            "income_lpa": 12.0,
            "occupation": "private_job",
        }
        predict_output(dummy_input)
    except Exception as e:
        print(f"Warning: Model warm-up encountered exception: {e}")

    yield

    # Teardown logic
    print("AegisGuard API shutting down cleanly.")


app = FastAPI(
    title=settings.app_name,
    description="Actuarial Machine Learning Inference Service for real-time risk classification and underwriting.",
    version=settings.model_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for decoupled frontends, dashboards, and local microservices
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static asset directory for frontend assets
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """Instruments every request with a UUID correlation ID and measures execution latency."""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start_time = time.perf_counter()

    TELEMETRY["total_requests"] += 1

    response = await call_next(request)

    process_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
    TELEMETRY["total_latency_ms"] += process_time_ms

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(process_time_ms)
    return response


# Global Exception Handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Converts Pydantic validation errors into clean, developer-friendly structured messages."""
    TELEMETRY["validation_errors"] += 1
    errors = []
    for err in exc.errors():
        field = " -> ".join([str(x) for x in err.get("loc", []) if x != "body"])
        errors.append({
            "field": field or "body",
            "message": err.get("msg", "Invalid value"),
            "type": err.get("type", "validation_error"),
        })

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "success": False,
            "error_code": "VALIDATION_ERROR",
            "message": "Input validation failed. Please check the supplied attributes.",
            "details": errors,
            "request_id": getattr(request.state, "request_id", "unknown"),
        },
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error_code": f"HTTP_{exc.status_code}",
            "message": exc.detail,
            "request_id": getattr(request.state, "request_id", "unknown"),
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error_code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected error occurred while processing the request.",
            "details": str(exc),
            "request_id": getattr(request.state, "request_id", "unknown"),
        },
    )


@app.get("/", summary="Root Entrypoint")
def home(request: Request):
    """Serves the interactive animated Web UI for browsers, or API metadata for JSON clients."""
    accept = request.headers.get("accept", "")
    index_file = STATIC_DIR / "index.html"
    if "text/html" in accept and index_file.exists():
        return FileResponse(index_file, media_type="text/html")

    return {
        "service": "AegisGuard Insurance Premium Underwriting Intelligence API",
        "status": "operational",
        "version": settings.model_version,
        "interactive_ui": "/ui",
        "documentation": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/ui", response_class=HTMLResponse, summary="Interactive Web Dashboard")
def serve_ui():
    """Serves the standalone animated Single Page Application."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, media_type="text/html")
    return HTMLResponse("<h3>Web UI not found. Please access /docs for API documentation.</h3>")


@app.get("/health", response_model=HealthResponse, summary="System Health & Liveness Probe")
def health_check():
    """Returns uptime, model readiness, and deployment status."""
    uptime = round(time.time() - START_TIME, 2)
    return HealthResponse(
        status="OK",
        model_version=settings.model_version,
        model_loaded=_model_manager.is_loaded,
        uptime_seconds=uptime,
        environment=settings.environment,
    )


@app.get("/model/info", response_model=ModelInfoResponse, summary="Model Architecture & Schema Metadata")
def model_info():
    """Inspects serialized scikit-learn pipeline transformers and one-hot encoding categories."""
    ct = _model_manager.model.named_steps.get("preprocessor")
    cat_step = ct.named_transformers_.get("cat") if ct else None

    categories = {}
    if cat_step and hasattr(cat_step, "categories_"):
        cat_feature_names = ["age_group", "lifestyle_risk", "occupation", "city_tier"]
        for name, values in zip(cat_feature_names, cat_step.categories_):
            categories[name] = [str(v) for v in values]

    return ModelInfoResponse(
        model_version=MODEL_VERSION,
        model_type=str(type(_model_manager.model).__name__),
        feature_order=FEATURE_ORDER,
        classes=_model_manager.class_labels,
        categories=categories,
        metrics_summary={
            "algorithm": "RandomForestClassifier",
            "n_estimators": 100,
            "training_dataset_records": 100,
            "classes_evaluated": ["High", "Low", "Medium"],
        },
    )


@app.post("/predict", response_model=PredictionResponse, summary="Predict Insurance Premium Category")
def predict_premium(data: UserInput):
    """Predicts insurance premium category with confidence, probabilities, and actuarial explainability."""
    # Build feature dictionary expected by scikit-learn pipeline
    user_input = {
        "bmi": data.bmi,
        "age_group": data.age_group,
        "lifestyle_risk": data.lifestyle_risk,
        "city_tier": data.city_tier,
        "income_lpa": data.income_lpa,
        "occupation": data.occupation,
    }

    prediction = predict_output(user_input)

    # Update operational metrics
    cat = prediction["predicted_category"]
    TELEMETRY["successful_predictions"] += 1
    if cat in TELEMETRY["prediction_distribution"]:
        TELEMETRY["prediction_distribution"][cat] += 1

    calc_features = CalculatedFeatures(
        bmi=data.bmi,
        bmi_category=data.bmi_category,
        age_group=data.age_group,
        lifestyle_risk=data.lifestyle_risk,
        city_tier=data.city_tier,
        normalized_city=data.city,
    )

    return PredictionResponse(
        predicted_category=prediction["predicted_category"],
        predicted_output=prediction["predicted_category"],
        confidence=prediction["confidence"],
        class_probabilities=prediction["class_probabilities"],
        health_score=prediction["health_score"],
        risk_factors=prediction["risk_factors"],
        positive_factors=prediction["positive_factors"],
        recommendations=prediction["recommendations"],
        calculated_features=calc_features,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, summary="Vectorized Batch Prediction")
def predict_batch_endpoint(batch: BatchUserInput):
    """High-throughput batch endpoint processing multiple applicants concurrently."""
    features_list = [
        {
            "bmi": item.bmi,
            "age_group": item.age_group,
            "lifestyle_risk": item.lifestyle_risk,
            "city_tier": item.city_tier,
            "income_lpa": item.income_lpa,
            "occupation": item.occupation,
        }
        for item in batch.applicants
    ]

    results = predict_batch(features_list)

    summary: Dict[str, int] = {"Low": 0, "Medium": 0, "High": 0}
    prediction_items = []

    for item_data, raw_user, feature_dict in zip(results, batch.applicants, features_list):
        cat = item_data["predicted_category"]
        summary[cat] = summary.get(cat, 0) + 1

        calc = CalculatedFeatures(
            bmi=raw_user.bmi,
            bmi_category=raw_user.bmi_category,
            age_group=raw_user.age_group,
            lifestyle_risk=raw_user.lifestyle_risk,
            city_tier=raw_user.city_tier,
            normalized_city=raw_user.city,
        )

        prediction_items.append(
            BatchPredictionItem(
                index=item_data["index"],
                predicted_category=cat,
                predicted_output=cat,
                confidence=item_data["confidence"],
                class_probabilities=item_data["class_probabilities"],
                health_score=item_data["health_score"],
                risk_factors=item_data["risk_factors"],
                positive_factors=item_data["positive_factors"],
                recommendations=item_data["recommendations"],
                calculated_features=calc,
            )
        )

    TELEMETRY["successful_predictions"] += len(batch.applicants)
    for cat, count in summary.items():
        if cat in TELEMETRY["prediction_distribution"]:
            TELEMETRY["prediction_distribution"][cat] += count

    return BatchPredictionResponse(
        total_processed=len(batch.applicants),
        batch_summary=summary,
        predictions=prediction_items,
    )


@app.get("/metrics", summary="Operational & Actuarial Metrics")
def get_metrics():
    """Real-time observability metrics for monitoring latency and class distributions."""
    req_count = max(1, TELEMETRY["successful_predictions"])
    avg_latency = round(TELEMETRY["total_latency_ms"] / max(1, TELEMETRY["total_requests"]), 2)

    return {
        "service": "AegisGuard Underwriting Engine",
        "uptime_seconds": round(time.time() - START_TIME, 2),
        "total_requests": TELEMETRY["total_requests"],
        "successful_predictions": TELEMETRY["successful_predictions"],
        "validation_errors": TELEMETRY["validation_errors"],
        "average_latency_ms": avg_latency,
        "prediction_distribution": TELEMETRY["prediction_distribution"],
    }


if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", settings.api_port))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)

