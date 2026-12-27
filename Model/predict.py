"""Machine Learning Prediction Service for Insurance Premium Categorization.

Handles model loading, single and batch inference, feature ordering,
probability extraction, and risk factor explainability.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import pickle
import numpy as np
import pandas as pd

# Model Version tracking
MODEL_VERSION = "1.7.2"

# Robust path resolution relative to current file
MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = MODEL_DIR / "model.pkl"

# Feature order strictly matching training data ColumnTransformer expectations
FEATURE_ORDER = [
    "bmi",
    "age_group",
    "lifestyle_risk",
    "city_tier",
    "income_lpa",
    "occupation",
]

# Canonical category sets for defensive pre-inference validation
VALID_AGE_GROUPS = {"young", "adult", "middle_aged", "senior"}
VALID_LIFESTYLE_RISKS = {"low", "medium", "high"}
VALID_OCCUPATIONS = {
    "business_owner",
    "freelancer",
    "government_job",
    "private_job",
    "retired",
    "student",
    "unemployed",
}
VALID_CITY_TIERS = {1, 2, 3}


def sanitize_feature_dict(record: Dict[str, Any]) -> Dict[str, Any]:
    """Guarantees features conform to the trained OneHotEncoder categories, preventing runtime ValueErrors."""
    sanitized = dict(record)

    ag = str(sanitized.get("age_group", "adult")).lower().strip().replace(" ", "_").replace("-", "_")
    sanitized["age_group"] = ag if ag in VALID_AGE_GROUPS else "adult"

    lr = str(sanitized.get("lifestyle_risk", "low")).lower().strip()
    sanitized["lifestyle_risk"] = lr if lr in VALID_LIFESTYLE_RISKS else "low"

    occ = str(sanitized.get("occupation", "private_job")).lower().strip().replace(" ", "_").replace("-", "_")
    sanitized["occupation"] = occ if occ in VALID_OCCUPATIONS else "private_job"

    try:
        tier = int(sanitized.get("city_tier", 1))
        sanitized["city_tier"] = tier if tier in VALID_CITY_TIERS else 1
    except (ValueError, TypeError):
        sanitized["city_tier"] = 1

    try:
        sanitized["bmi"] = float(sanitized.get("bmi", 22.0))
    except (ValueError, TypeError):
        sanitized["bmi"] = 22.0

    try:
        sanitized["income_lpa"] = float(sanitized.get("income_lpa", 10.0))
    except (ValueError, TypeError):
        sanitized["income_lpa"] = 10.0

    return {key: sanitized[key] for key in FEATURE_ORDER}



class ModelManager:
    """Encapsulates ML model loading, warm-up, and inference lifecycle."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self._model = None
        self._class_labels: List[str] = []
        self.load_model()

    def load_model(self) -> None:
        """Loads serialized scikit-learn pipeline from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at: {self.model_path}. "
                "Ensure model.pkl exists in the Model directory."
            )
        with open(self.model_path, "rb") as f:
            self._model = pickle.load(f)

        if hasattr(self._model, "classes_"):
            self._class_labels = [str(c) for c in self._model.classes_]
        else:
            self._class_labels = ["High", "Low", "Medium"]

    @property
    def model(self):
        return self._model

    @property
    def class_labels(self) -> List[str]:
        return self._class_labels

    @property
    def is_loaded(self) -> bool:
        return self._model is not None


# Global singleton instance for efficient reuse across API requests
_model_manager = ModelManager()
model = _model_manager.model
class_labels = _model_manager.class_labels


def generate_risk_explanation(
    features: Dict[str, Any], predicted_category: str
) -> Dict[str, Any]:
    """Generates human-readable risk drivers and personalized recommendations.

    Args:
        features: dictionary containing engineered features
        predicted_category: model predicted tier ('Low', 'Medium', 'High')

    Returns:
        Dict containing risk_factors, positive_factors, health_score, and recommendations
    """
    bmi = float(features.get("bmi", 22.0))
    lifestyle = str(features.get("lifestyle_risk", "low")).lower()
    age_group = str(features.get("age_group", "adult")).lower()
    city_tier = int(features.get("city_tier", 1))
    income = float(features.get("income_lpa", 10.0))
    occupation = str(features.get("occupation", "private_job"))

    risk_factors: List[str] = []
    positive_factors: List[str] = []
    recommendations: List[str] = []

    # BMI factor
    if bmi >= 30:
        risk_factors.append(f"Elevated BMI ({bmi:.1f}) indicates obesity range risk.")
        recommendations.append("Adopt a medically supervised nutrition and cardio regimen to lower BMI below 25.")
    elif bmi >= 25:
        risk_factors.append(f"Borderline BMI ({bmi:.1f}) in overweight category.")
        recommendations.append("Regular physical activity can help return BMI to the optimal 18.5-24.9 window.")
    elif bmi < 18.5:
        risk_factors.append(f"Underweight BMI ({bmi:.1f}) may signal nutritional deficiency.")
    else:
        positive_factors.append(f"Optimal BMI ({bmi:.1f}) supports lower underwriting risk.")

    # Lifestyle factor (smoking + BMI combination)
    if lifestyle == "high":
        risk_factors.append("High lifestyle risk: active tobacco usage coupled with metabolic markers.")
        recommendations.append("Enrolling in a certified smoking cessation program can reduce premium tier over time.")
    elif lifestyle == "medium":
        risk_factors.append("Moderate lifestyle risk identified from lifestyle and BMI markers.")
    else:
        positive_factors.append("Non-smoker status with low lifestyle risk profile.")

    # Age group factor
    if age_group == "senior":
        risk_factors.append("Age bracket (>60 years) carries higher actuarial hospitalization risk.")
        recommendations.append("Consider policies with dedicated senior wellness and critical illness riders.")
    elif age_group == "middle_aged":
        risk_factors.append("Age bracket (45-59 years) entails moderate actuarial loading.")
    else:
        positive_factors.append(f"Favorable age bracket ({age_group}) reduces baseline morbidity risk.")

    # City Tier
    if city_tier == 1:
        risk_factors.append("Tier 1 metro residence correlates with higher average medical procedure costs.")
    else:
        positive_factors.append(f"Tier {city_tier} residence benefits from lower localized hospital room rents.")

    # Calculate intuitive Wellness Index (0-100)
    score = 85
    if lifestyle == "high":
        score -= 30
    elif lifestyle == "medium":
        score -= 15
    if bmi >= 30:
        score -= 20
    elif bmi >= 25:
        score -= 10
    if age_group == "senior":
        score -= 15
    elif age_group == "middle_aged":
        score -= 5

    health_score = max(20, min(98, score))

    if not recommendations:
        recommendations.append("Maintain existing active lifestyle and routine annual preventive health screenings.")

    return {
        "health_score": health_score,
        "risk_factors": risk_factors,
        "positive_factors": positive_factors,
        "recommendations": recommendations,
    }


def predict_output(user_input: Dict[str, Any]) -> Dict[str, Any]:
    """Execute single prediction on scikit-learn pipeline.

    Args:
        user_input: Dict containing 'bmi', 'age_group', 'lifestyle_risk',
                    'city_tier', 'income_lpa', 'occupation'

    Returns:
        Standardized dictionary with predicted_category, confidence,
        class_probabilities, and explainability breakdown.
    """
    # Ensure DataFrame columns strictly match model ColumnTransformer expectations with defensive validation
    ordered_input = sanitize_feature_dict(user_input)
    df = pd.DataFrame([ordered_input])

    predicted_class = str(_model_manager.model.predict(df)[0])
    raw_probabilities = _model_manager.model.predict_proba(df)[0]

    confidence = float(np.max(raw_probabilities))
    class_probs: Dict[str, float] = {
        label: float(round(prob, 4))
        for label, prob in zip(_model_manager.class_labels, raw_probabilities)
    }

    explanation = generate_risk_explanation(ordered_input, predicted_class)

    return {
        # Standardized schema key
        "predicted_category": predicted_class,
        # Backward compatibility key for legacy callers
        "predicted_output": predicted_class,
        "confidence": float(round(confidence, 4)),
        "class_probabilities": class_probs,
        "health_score": explanation["health_score"],
        "risk_factors": explanation["risk_factors"],
        "positive_factors": explanation["positive_factors"],
        "recommendations": explanation["recommendations"],
    }


def predict_batch(user_inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Execute high-performance vectorized batch inference.

    Args:
        user_inputs: List of dictionaries with required features

    Returns:
        List of standardized prediction results
    """
    if not user_inputs:
        return []

    # Vectorized DataFrame construction for batch efficiency with defensive sanitization
    sanitized_records = [sanitize_feature_dict(item) for item in user_inputs]
    df = pd.DataFrame(sanitized_records)

    predicted_classes = _model_manager.model.predict(df)
    probabilities_matrix = _model_manager.model.predict_proba(df)

    results: List[Dict[str, Any]] = []
    for i, (pred, probas, item) in enumerate(
        zip(predicted_classes, probabilities_matrix, sanitized_records)
    ):
        pred_str = str(pred)
        conf = float(np.max(probas))
        class_probs = {
            label: float(round(p, 4))
            for label, p in zip(_model_manager.class_labels, probas)
        }
        explanation = generate_risk_explanation(item, pred_str)

        results.append(
            {
                "index": i,
                "predicted_category": pred_str,
                "predicted_output": pred_str,
                "confidence": float(round(conf, 4)),
                "class_probabilities": class_probs,
                "health_score": explanation["health_score"],
                "risk_factors": explanation["risk_factors"],
                "positive_factors": explanation["positive_factors"],
                "recommendations": explanation["recommendations"],
            }
        )

    return results
