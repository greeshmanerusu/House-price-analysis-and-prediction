"""Smoke and input-validation checks for the House Price Analysis and Prediction Flask app."""
import sys
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import app as housing_app


class HousePriceAppTests(unittest.TestCase):
    def setUp(self):
        self.client = housing_app.app.test_client()
        self.original_history_path = housing_app.HISTORY_PATH
        self.history_path = PROJECT_ROOT / "outputs" / f".test_history_{uuid.uuid4().hex}.json"
        housing_app.HISTORY_PATH = self.history_path
        self.original_model = housing_app.model
        self.valid_input = {
            "area": 1200, "quality": 6, "year": 2000, "basement": 700,
            "garage": 2, "bedrooms": 2, "bathrooms": 2, "neighborhood": "NAmes",
        }

    def tearDown(self):
        housing_app.HISTORY_PATH = self.original_history_path
        housing_app.model = self.original_model
        if self.history_path.exists():
            self.history_path.unlink()

    def test_pages_and_report_charts_load(self):
        for route in ["/", "/home", "/dashboard", "/predict", "/analytics", "/properties", "/history"]:
            with self.subTest(route=route):
                self.assertEqual(self.client.get(route).status_code, 200)
        for name in ["actual_vs_predicted.png", "feature_importance.png", "correlation_heatmap.png"]:
            with self.subTest(chart=name):
                response = self.client.get(f"/charts/{name}")
                self.assertEqual(response.status_code, 200)
                self.assertGreater(len(response.data), 1000)
                response.close()

    def test_valid_prediction_is_saved(self):
        response = self.client.post("/predict", json=self.valid_input)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["success"])
        self.assertIsInstance(response.json["prediction"], (int, float))
        self.assertTrue(self.history_path.exists())

    def test_invalid_inputs_return_clear_client_errors(self):
        invalid_cases = [
            ({"area": -1}, "Living area"),
            ({"area": 100000}, "Living area"),
            ({"area": "not a number"}, "could not convert"),
            ({"quality": 11}, "Quality"),
            ({"neighborhood": "Unknown Place"}, "neighborhood"),
            ({"year": 2023}, "historical dataset"),
        ]
        for changes, message in invalid_cases:
            with self.subTest(changes=changes):
                response = self.client.post("/predict", json={**self.valid_input, **changes})
                self.assertEqual(response.status_code, 400)
                self.assertIn(message.lower(), response.json["error"].lower())

    def test_missing_model_returns_training_guidance(self):
        housing_app.model = None
        response = self.client.post("/predict", json=self.valid_input)
        self.assertEqual(response.status_code, 503)
        self.assertIn("src/train_model.py", response.json["error"])


if __name__ == "__main__":
    unittest.main()
