"""Unit & Integration Test Suite for AegisGuard Insurance Premium Underwriting System.

Verifies:
- Data validation rules and boundary conditions (UserInput schema)
- Automatic feature computation (BMI, Lifestyle Risk, Age Group, City Tier)
- Indian City alias resolution (Bengaluru, Bombay, Calcutta, etc.)
- Model inference pipeline (single & vectorized batch predictions)
- Actuarial explainability (health score, risk factors, recommendations)
- API endpoint handlers (health_check, model_info, predict_premium, predict_batch, metrics)
"""

import unittest
from pydantic import ValidationError
from Schema.user_input import UserInput, BatchUserInput
from Schema.prediction_response import PredictionResponse, BatchPredictionResponse
from Model.predict import predict_output, predict_batch, generate_risk_explanation
from config.city_tier import get_city_tier, resolve_city_name
from app import health_check, model_info, predict_premium, predict_batch_endpoint, get_metrics


class TestAegisGuardSystem(unittest.TestCase):
    """Exhaustive tests for underwriting schemas, ML prediction, and business rules."""

    def test_01_city_resolution_and_tier_mapping(self):
        """Verify city normalization, alias mapping, and tier assignment."""
        # Tier 1 Metros
        t1, name1 = get_city_tier("Bengaluru")
        self.assertEqual(t1, 1)
        self.assertEqual(name1, "Bangalore")

        t2, name2 = get_city_tier("Bombay")
        self.assertEqual(t2, 1)
        self.assertEqual(name2, "Mumbai")

        t3, name3 = get_city_tier("Calcutta")
        self.assertEqual(t3, 1)
        self.assertEqual(name3, "Kolkata")

        # Tier 2 Major Urban
        t4, name4 = get_city_tier("Jaipur")
        self.assertEqual(t4, 2)
        self.assertEqual(name4, "Jaipur")

        t5, name5 = get_city_tier("Gurugram")
        self.assertEqual(t5, 2)

        # Tier 3 Remote / Regional
        t6, name6 = get_city_tier("Almora")
        self.assertEqual(t6, 3)

    def test_02_computed_features(self):
        """Verify BMI, age group, lifestyle risk, and tier are correctly derived."""
        user = UserInput(
            age=22,
            weight=68.0,
            height=1.75,
            income_lpa=8.0,
            smoker=False,
            city="Pune",
            occupation="student",
        )
        self.assertAlmostEqual(user.bmi, 22.2, places=1)
        self.assertEqual(user.bmi_category, "normal")
        self.assertEqual(user.age_group, "young")
        self.assertEqual(user.lifestyle_risk, "low")
        self.assertEqual(user.city_tier, 1)

    def test_03_high_lifestyle_risk_computed(self):
        """Smoker with high BMI (>30) must be classified as high lifestyle risk."""
        user = UserInput(
            age=52,
            weight=98.0,
            height=1.70,
            income_lpa=20.0,
            smoker=True,
            city="Lucknow",
            occupation="business_owner",
        )
        self.assertGreater(user.bmi, 30.0)
        self.assertEqual(user.bmi_category, "obese")
        self.assertEqual(user.lifestyle_risk, "high")
        self.assertEqual(user.age_group, "middle_aged")
        self.assertEqual(user.city_tier, 2)

    def test_04_validation_rejection_invalid_age(self):
        """Age must be between 1 and 119."""
        with self.assertRaises(ValidationError):
            UserInput(
                age=140,  # Invalid
                weight=70.0,
                height=1.75,
                income_lpa=10.0,
                smoker=False,
                city="Delhi",
                occupation="private_job",
            )

    def test_05_validation_rejection_centimeter_height(self):
        """Height provided in cm (e.g. 175) must be caught by height validator."""
        with self.assertRaises(ValidationError):
            UserInput(
                age=30,
                weight=70.0,
                height=175.0,  # Invalid unit
                income_lpa=10.0,
                smoker=False,
                city="Delhi",
                occupation="private_job",
            )

    def test_06_validation_rejection_empty_city(self):
        """Whitespace or empty city must be rejected."""
        with self.assertRaises(ValidationError):
            UserInput(
                age=30,
                weight=70.0,
                height=1.75,
                income_lpa=10.0,
                smoker=False,
                city="   ",  # Invalid empty
                occupation="private_job",
            )

    def test_07_model_single_prediction_low_risk(self):
        """Test model predict_output with low risk attributes."""
        features = {
            "bmi": 21.5,
            "age_group": "young",
            "lifestyle_risk": "low",
            "city_tier": 1,
            "income_lpa": 14.0,
            "occupation": "private_job",
        }
        res = predict_output(features)
        self.assertIn(res["predicted_category"], ["Low", "Medium", "High"])
        self.assertGreaterEqual(res["confidence"], 0.33)
        self.assertIn("Low", res["class_probabilities"])
        self.assertIn("High", res["class_probabilities"])
        self.assertIn("Medium", res["class_probabilities"])
        self.assertGreater(res["health_score"], 50)

    def test_08_model_batch_prediction(self):
        """Test vectorized batch inference returns correct count and data structure."""
        features_list = [
            {
                "bmi": 22.0,
                "age_group": "young",
                "lifestyle_risk": "low",
                "city_tier": 1,
                "income_lpa": 10.0,
                "occupation": "student",
            },
            {
                "bmi": 33.5,
                "age_group": "senior",
                "lifestyle_risk": "high",
                "city_tier": 3,
                "income_lpa": 3.5,
                "occupation": "retired",
            },
        ]
        batch_results = predict_batch(features_list)
        self.assertEqual(len(batch_results), 2)
        self.assertEqual(batch_results[0]["index"], 0)
        self.assertEqual(batch_results[1]["index"], 1)
        self.assertEqual(batch_results[1]["predicted_category"], "High")

    def test_09_api_health_endpoint(self):
        """Test health_check() response handler."""
        res = health_check()
        self.assertEqual(res.status, "OK")
        self.assertTrue(res.model_loaded)
        self.assertEqual(res.model_version, "1.7.2")

    def test_10_api_model_info_endpoint(self):
        """Test model_info() metadata handler."""
        info = model_info()
        self.assertEqual(info.model_version, "1.7.2")
        self.assertEqual(info.classes, ["High", "Low", "Medium"])
        self.assertIn("occupation", info.categories)

    def test_11_api_predict_premium_endpoint(self):
        """Test predict_premium endpoint handler with UserInput."""
        user = UserInput(
            age=28,
            weight=68.0,
            height=1.75,
            income_lpa=16.0,
            smoker=False,
            city="Bengaluru",
            occupation="private_job",
        )
        res = predict_premium(user)
        self.assertIsInstance(res, PredictionResponse)
        self.assertIn(res.predicted_category, ["Low", "Medium", "High"])
        self.assertEqual(res.calculated_features.city_tier, 1)
        self.assertEqual(res.calculated_features.normalized_city, "Bangalore")

    def test_12_api_predict_batch_endpoint(self):
        """Test predict_batch_endpoint handler with BatchUserInput."""
        batch = BatchUserInput(
            applicants=[
                UserInput(
                    age=25,
                    weight=60.0,
                    height=1.70,
                    income_lpa=9.0,
                    smoker=False,
                    city="Mumbai",
                    occupation="private_job",
                ),
                UserInput(
                    age=65,
                    weight=90.0,
                    height=1.60,
                    income_lpa=4.0,
                    smoker=True,
                    city="Indore",
                    occupation="retired",
                ),
            ]
        )
        res = predict_batch_endpoint(batch)
        self.assertIsInstance(res, BatchPredictionResponse)
        self.assertEqual(res.total_processed, 2)
        self.assertEqual(len(res.predictions), 2)
        self.assertIn("Low", res.batch_summary)

    def test_13_api_metrics_endpoint(self):
        """Test get_metrics() returns updated counts."""
        m = get_metrics()
        self.assertIn("successful_predictions", m)
        self.assertIn("prediction_distribution", m)
        self.assertGreaterEqual(m["successful_predictions"], 1)

    def test_14_occupation_normalization(self):
        """Verify robust normalization of occupation aliases and varying casing."""
        u1 = UserInput(
            age=29, weight=65.0, height=1.70, income_lpa=12.0, smoker=False, city="Pune", occupation="Salaried"
        )
        self.assertEqual(u1.occupation, "private_job")

        u2 = UserInput(
            age=35, weight=75.0, height=1.75, income_lpa=25.0, smoker=False, city="Mumbai", occupation="Business Owner"
        )
        self.assertEqual(u2.occupation, "business_owner")

        u3 = UserInput(
            age=40, weight=72.0, height=1.72, income_lpa=15.0, smoker=False, city="Delhi", occupation="Govt"
        )
        self.assertEqual(u3.occupation, "government_job")

    def test_15_kochi_and_gurugram_city_tier(self):
        """Verify Kochi and Gurugram resolve to Tier 2 major urban centers."""
        t_kochi, name_kochi = get_city_tier("Cochin")
        self.assertEqual(t_kochi, 2)
        self.assertEqual(name_kochi, "Kochi")

        t_gurugram, name_gurugram = get_city_tier("Gurgaon")
        self.assertEqual(t_gurugram, 2)
        self.assertEqual(name_gurugram, "Gurugram")

    def test_16_defensive_feature_sanitization(self):
        """Verify model handles unexpected or unknown category values without raising ValueError."""
        anomalous_features = {
            "bmi": "invalid_num",
            "age_group": "UNKNOWN_GROUP",
            "lifestyle_risk": "EXTREME",
            "city_tier": "99",
            "income_lpa": "N/A",
            "occupation": "astronaut",
        }
        res = predict_output(anomalous_features)
        self.assertIn(res["predicted_category"], ["Low", "Medium", "High"])
        self.assertGreaterEqual(res["confidence"], 0.33)


if __name__ == "__main__":
    unittest.main()
