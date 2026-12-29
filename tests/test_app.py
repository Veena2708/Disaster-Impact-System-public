"""API regression tests using the repository's bundled model and inventory."""
import math
import unittest
from unittest.mock import patch

from backend.app import app, validate_features, run_model_inference


FEATURES = {
    "deaths": 20, "injured": 50, "affected": 1000, "damage": 500,
    "latitude": 17.38, "longitude": 78.48, "month": 8, "disaster_type_code": 4,
}


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home_and_health(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertIn(b"Educational simulation only", self.client.get("/").data)
        self.assertEqual(self.client.get("/health").json["status"], "ok")

    def test_malformed_body(self):
        for body in (None, [], "bad", {"deaths": 1}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/predict", json=body).status_code, 400)
        self.assertEqual(self.client.post("/predict", data="{broken", content_type="application/json").status_code, 400)

    def test_invalid_feature_values(self):
        for field, value in (("deaths", -1), ("injured", True), ("month", 8.5),
                             ("month", 13), ("latitude", 91), ("longitude", -181),
                             ("damage", float("inf")), ("affected", float("nan")),
                             ("disaster_type_code", 99), ("deaths", "20")):
            with self.subTest(field=field, value=value):
                self.assertEqual(self.client.post("/predict", json={**FEATURES, field: value}).status_code, 400)

    def test_invalid_proximity_and_simulation_types(self):
        self.assertEqual(self.client.post("/predict", json={**FEATURES, "proximity": []}).status_code, 400)
        self.assertEqual(self.client.post("/simulate", json={"region": []}).status_code, 400)

    def test_request_size(self):
        self.assertEqual(self.client.post("/predict", data="x" * 20000, content_type="application/json").status_code, 413)

    def test_weather_sample_label(self):
        result = self.client.get("/weather?region=Kerala&season=Monsoon")
        self.assertEqual(result.status_code, 200)
        self.assertIn("not live", result.json["source"])
        self.assertEqual(self.client.get("/weather").status_code, 400)
        self.assertEqual(self.client.get("/weather?region=UNKNOWN&season=Monsoon").status_code, 404)

    def test_historical_lookup_exact_and_separate(self):
        result = self.client.get("/floods/estimate?state=KERALA")
        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.json["found"])
        self.assertIn("historical", result.json["source"])
        self.assertNotIn("affected", result.json)
        self.assertNotIn("damage_value", result.json)
        self.assertFalse(self.client.get("/floods/estimate?state=.*").json["found"])
        self.assertFalse(self.client.get("/floods/estimate?state=%5B").json["found"])

    @patch("backend.app.run_model_inference", side_effect=RuntimeError("private-details"))
    def test_model_failure_sanitized(self, mock):
        response = self.client.post("/predict", json=FEATURES)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(b"private-details", response.data)

    def test_real_model_inference(self):
        response = self.client.post("/predict", json={**FEATURES, "proximity": "monitoring"})
        self.assertEqual(response.status_code, 200, response.json)
        result = response.json
        self.assertIn(result["severity"], ("Low", "Medium", "High"))
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=3)
        self.assertTrue(result["scenario_only"])
        self.assertFalse(result["alert_sent"])
        self.assertIn("not live", result["derived"]["weather_source"])
        self.assertIn("remote", result["guidance"]["proximity"])

    def test_real_simulation_no_alerts(self):
        payload = {"region": "Hyderabad", "disaster_type": "Flood",
                   "intensity": "severe", "proximity": "nearby"}
        response = self.client.post("/simulate", json=payload)
        self.assertEqual(response.status_code, 200, response.json)
        self.assertFalse(response.json["alert_sent"])
        self.assertEqual(response.json["simulation"]["region"], "Hyderabad")
        self.assertTrue(response.json["scenario_only"])


if __name__ == "__main__":
    unittest.main()
