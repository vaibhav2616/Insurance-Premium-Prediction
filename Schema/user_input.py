"""Pydantic schemas for applicant input validation and feature computation.

Validates physiological and demographic attributes, normalizes city data,
and derives underwriting features (BMI, Lifestyle Risk, Age Group, City Tier).
"""

from typing import Literal, Annotated, List, Any
from pydantic import BaseModel, Field, computed_field, field_validator
from config.city_tier import get_city_tier, resolve_city_name

# Valid occupation categories matching model pipeline training distribution
OccupationType = Literal[
    "retired",
    "freelancer",
    "student",
    "government_job",
    "business_owner",
    "unemployed",
    "private_job",
]


class UserInput(BaseModel):
    """Single policy applicant input schema with strict validation and computed features."""

    age: Annotated[
        int,
        Field(
            ...,
            ge=1,
            le=119,
            description="Age of the applicant in years (1 to 119)",
            examples=[30],
        ),
    ]
    weight: Annotated[
        float,
        Field(
            ...,
            ge=10.0,
            le=300.0,
            description="Weight of the applicant in kilograms (10.0 to 300.0 kg)",
            examples=[68.5],
        ),
    ]
    height: Annotated[
        float,
        Field(
            ...,
            ge=0.5,
            le=2.5,
            description="Height of the applicant in meters (0.5 to 2.5 m). If in cm, divide by 100.",
            examples=[1.72],
        ),
    ]
    income_lpa: Annotated[
        float,
        Field(
            ...,
            ge=0.1,
            le=1000.0,
            description="Annual income in Lakhs Per Annum (LPA, 0.1 to 1000.0)",
            examples=[12.5],
        ),
    ]
    smoker: Annotated[
        bool,
        Field(
            ...,
            description="Whether the applicant actively uses tobacco or smoking products",
            examples=[False],
        ),
    ]
    city: Annotated[
        str,
        Field(
            ...,
            min_length=1,
            max_length=100,
            description="Applicant primary city of residence in India",
            examples=["Mumbai"],
        ),
    ]
    occupation: Annotated[
        OccupationType,
        Field(
            ...,
            description="Primary occupation category of the applicant",
            examples=["private_job"],
        ),
    ]

    @field_validator("city")
    @classmethod
    def validate_and_normalize_city(cls, v: str) -> str:
        """Sanitize city string and normalize formatting."""
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("City name cannot be empty or whitespace only.")
        return resolve_city_name(cleaned)

    @field_validator("occupation", mode="before")
    @classmethod
    def validate_and_normalize_occupation(cls, v: Any) -> str:
        """Sanitize and canonicalize occupation strings, handling casing, spaces, and aliases."""
        if not isinstance(v, str):
            return "private_job"
        s = v.strip().lower().replace(" ", "_").replace("-", "_")
        alias_map = {
            "salaried": "private_job",
            "employee": "private_job",
            "employed": "private_job",
            "corporate": "private_job",
            "it": "private_job",
            "software": "private_job",
            "private": "private_job",
            "govt": "government_job",
            "gov": "government_job",
            "public_sector": "government_job",
            "civil_services": "government_job",
            "business": "business_owner",
            "self_employed": "business_owner",
            "entrepreneur": "business_owner",
            "founder": "business_owner",
            "independent": "freelancer",
            "consultant": "freelancer",
            "contractor": "freelancer",
            "studying": "student",
            "college": "student",
            "pensioner": "retired",
            "retiree": "retired",
            "jobless": "unemployed",
            "none": "unemployed",
        }
        return alias_map.get(s, s)

    @field_validator("height")
    @classmethod
    def validate_height_units(cls, v: float) -> float:
        """Safety check against accidental centimeter inputs (e.g. 175 instead of 1.75)."""
        if v > 3.0:
            raise ValueError(
                f"Height ({v}) appears to be in centimeters. Please provide height in meters (e.g. {v/100:.2f})."
            )
        return round(v, 3)

    @computed_field
    @property
    def bmi(self) -> float:
        """Body Mass Index calculated as weight (kg) / height (m)^2."""
        return round(self.weight / (self.height**2), 2)

    @computed_field
    @property
    def bmi_category(self) -> str:
        """Clinical BMI classification."""
        if self.bmi < 18.5:
            return "underweight"
        elif self.bmi < 25.0:
            return "normal"
        elif self.bmi < 30.0:
            return "overweight"
        return "obese"

    @computed_field
    @property
    def lifestyle_risk(self) -> str:
        """Lifestyle risk derived from tobacco habits and BMI thresholds."""
        if self.smoker and self.bmi > 30:
            return "high"
        elif self.smoker or self.bmi > 27:
            return "medium"
        else:
            return "low"

    @computed_field
    @property
    def age_group(self) -> str:
        """Age demographic bracket corresponding to underwriting tiers."""
        if self.age < 25:
            return "young"
        elif self.age < 45:
            return "adult"
        elif self.age < 60:
            return "middle_aged"
        return "senior"

    @computed_field
    @property
    def city_tier(self) -> int:
        """City tier classification (1: Top Metros, 2: Major Cities, 3: Others)."""
        tier, _ = get_city_tier(self.city)
        return tier

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 29,
                "weight": 70.0,
                "height": 1.75,
                "income_lpa": 14.5,
                "smoker": False,
                "city": "Bengaluru",
                "occupation": "private_job",
            }
        }
    }


class BatchUserInput(BaseModel):
    """Schema for high-throughput batch prediction requests."""

    applicants: List[UserInput] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="List of applicant records for batch assessment (max 500 per request)",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "applicants": [
                    {
                        "age": 24,
                        "weight": 62.0,
                        "height": 1.72,
                        "income_lpa": 8.0,
                        "smoker": False,
                        "city": "Pune",
                        "occupation": "private_job",
                    },
                    {
                        "age": 58,
                        "weight": 86.0,
                        "height": 1.68,
                        "income_lpa": 25.0,
                        "smoker": True,
                        "city": "Delhi",
                        "occupation": "business_owner",
                    },
                ]
            }
        }
    }
