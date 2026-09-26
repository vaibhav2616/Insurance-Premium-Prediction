"""Pydantic schemas for prediction outputs, system health, and model metadata.

Provides strictly-typed, Swagger-documented responses including confidence scores,
class probability distributions, and actuarial explainability insights.
Fully compliant with Pydantic V2 specification.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class CalculatedFeatures(BaseModel):
    """Engineered underwriting features automatically derived by the system."""

    bmi: float = Field(..., description="Computed Body Mass Index", examples=[22.86])
    bmi_category: str = Field(..., description="BMI Classification", examples=["normal"])
    age_group: str = Field(..., description="Underwriting age bracket", examples=["adult"])
    lifestyle_risk: str = Field(..., description="Lifestyle risk level", examples=["low"])
    city_tier: int = Field(..., description="Resolved City Tier (1, 2, or 3)", examples=[1])
    normalized_city: str = Field(..., description="Canonical resolved city", examples=["Mumbai"])


class PredictionResponse(BaseModel):
    """Standardized single applicant prediction response."""

    predicted_category: str = Field(
        ...,
        description="Predicted insurance premium category ('Low', 'Medium', 'High')",
        examples=["Low"],
    )
    predicted_output: Optional[str] = Field(
        None,
        description="Backward-compatible alias for predicted_category",
        examples=["Low"],
    )
    confidence: float = Field(
        ...,
        description="Model confidence score between 0.0 and 1.0",
        examples=[0.842],
    )
    class_probabilities: Dict[str, float] = Field(
        ...,
        description="Probability distribution across all premium tiers",
        examples=[{"High": 0.041, "Low": 0.842, "Medium": 0.117}],
    )
    health_score: Optional[int] = Field(
        None,
        description="Holistic health & wellness score out of 100",
        examples=[85],
    )
    risk_factors: Optional[List[str]] = Field(
        default_factory=list,
        description="Identified risk drivers contributing to premium tier",
        examples=[["Tier 1 metro residence correlates with higher procedure costs."]],
    )
    positive_factors: Optional[List[str]] = Field(
        default_factory=list,
        description="Protective factors lowering underwriting risk",
        examples=[["Optimal BMI (22.86) supports lower underwriting risk."]],
    )
    recommendations: Optional[List[str]] = Field(
        default_factory=list,
        description="Actionable lifestyle and policy recommendations",
        examples=[["Maintain existing active lifestyle and routine annual checkups."]],
    )
    calculated_features: Optional[CalculatedFeatures] = Field(
        None,
        description="Underwriting intermediate features derived from input",
    )


class BatchPredictionItem(PredictionResponse):
    """Single item inside a batch response with record index."""

    index: int = Field(..., description="Original applicant index from input array", examples=[0])


class BatchPredictionResponse(BaseModel):
    """Response container for high-throughput batch predictions."""

    total_processed: int = Field(..., description="Total applicants assessed", examples=[10])
    batch_summary: Dict[str, int] = Field(
        ...,
        description="Aggregation of predicted classes across the batch",
        examples=[{"Low": 6, "Medium": 3, "High": 1}],
    )
    predictions: List[BatchPredictionItem] = Field(
        ...,
        description="List of individual applicant prediction results",
    )


class HealthResponse(BaseModel):
    """Application health and liveness telemetry."""

    status: str = Field(..., examples=["OK"])
    model_version: str = Field(..., examples=["1.7.2"])
    model_loaded: bool = Field(..., examples=[True])
    uptime_seconds: float = Field(..., examples=[120.45])
    environment: str = Field(..., examples=["production"])


class ModelInfoResponse(BaseModel):
    """Detailed architectural and feature metadata for the ML model."""

    model_version: str = Field(..., examples=["1.7.2"])
    model_type: str = Field(..., examples=["scikit-learn Pipeline (RandomForestClassifier)"])
    feature_order: List[str] = Field(
        ...,
        examples=[["bmi", "age_group", "lifestyle_risk", "city_tier", "income_lpa", "occupation"]],
    )
    classes: List[str] = Field(..., examples=[["High", "Low", "Medium"]])
    categories: Dict[str, List[Any]] = Field(
        ...,
        description="Categorical feature one-hot encoding values",
    )
    metrics_summary: Dict[str, Any] = Field(
        ...,
        description="Training accuracy, F1-score, and validation statistics",
    )
