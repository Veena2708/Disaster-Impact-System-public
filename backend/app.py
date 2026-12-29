"""Educational disaster scenario classification API."""
import json
import logging
import math
import os
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = str(Path(__file__).resolve().parents[1])
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
MODEL_DIR = Path(BASE_DIR) / "model"
from expert_system.rules import get_action
from shared.feature_enrichment import augment_feature_vector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
severity_map = {0: "Low", 1: "Medium", 2: "High"}
NOTICE = "Educational scenario only. Not a live prediction, warning, or emergency decision tool. Follow official advisories."
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_artifacts():
    # Only deserialize the bundled, trusted repository artifacts; never user uploads.
    import pickle
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_DIR / "severity_model.h5", compile=False)
    with (MODEL_DIR / "scaler.pkl").open("rb") as source:
        scaler = pickle.load(source)
    if list(scaler.feature_names_in_) != SCALER_COLUMNS:
        raise RuntimeError("Bundled scaler schema mismatch")
    if model.input_shape[-1] != len(SCALER_COLUMNS) or model.output_shape[-1] != len(severity_map):
        raise RuntimeError("Bundled model schema mismatch")
    return model, scaler


def _load_weather():
    with open(Path(BASE_DIR) / "backend/static/weather_samples.json", encoding="utf-8") as source:
        return json.load(source)


@lru_cache(maxsize=1)
def _load_floods():
    return pd.read_csv(Path(BASE_DIR) / "dataset/India_Floods_Inventory_cleaned.csv")


def _normalize_state(value):
    return re.sub(r"\s+", " ", str(value or "").strip()).upper()


def _optional_count(value):
    try:
        number = float(value)
        return int(number) if math.isfinite(number) and number >= 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def _optional_text(value):
    return None if pd.isna(value) else str(value).strip() or None


def _valid_choice(value, choices, field):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"Unsupported {field}")
    return value


def _json_object():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object")
    return data


# Disaster type encoding (matches model training order)
DISASTER_TYPE_CODES = {
    "Drought": 0,
    "Earthquake": 1,
    "Epidemic": 2,
    "Storm": 3,
    "Flood": 4,
    "Mass movement (wet)": 5,
    "Extreme temperature": 6,
    "Wildfire": 7,
    "Mass movement (dry)": 8,
    "Infestation": 9,
    "Glacial lake outburst flood": 10
}

# Scenario profiles (representative coordinates and illustrative multipliers)
REGION_PROFILES = {
    "Delhi NCR": {"latitude": 28.6139, "longitude": 77.2090, "vulnerability": 1.15},
    "Mumbai": {"latitude": 19.0760, "longitude": 72.8777, "vulnerability": 1.25},
    "Chennai": {"latitude": 13.0827, "longitude": 80.2707, "vulnerability": 1.20},
    "Kolkata": {"latitude": 22.5726, "longitude": 88.3639, "vulnerability": 1.30},
    "Hyderabad": {"latitude": 17.3850, "longitude": 78.4867, "vulnerability": 1.05},
    "Ahmedabad": {"latitude": 23.0225, "longitude": 72.5714, "vulnerability": 0.95},
    "Bengaluru": {"latitude": 12.9716, "longitude": 77.5946, "vulnerability": 0.90},
    "Guwahati": {"latitude": 26.1445, "longitude": 91.7362, "vulnerability": 1.40},
    "Bhopal": {"latitude": 23.2599, "longitude": 77.4126, "vulnerability": 1.00},
    "Thiruvananthapuram": {"latitude": 8.5241, "longitude": 76.9366, "vulnerability": 1.10}
}

# Illustrative scenario assumptions; not verified historical averages or predictions.
DISASTER_BASELINES = {
    "Flood": {"deaths": 80, "injured": 350, "affected": 95000, "damage": 48000},
    "Storm": {"deaths": 40, "injured": 220, "affected": 60000, "damage": 75000},
    "Earthquake": {"deaths": 120, "injured": 800, "affected": 120000, "damage": 150000},
    "Drought": {"deaths": 25, "injured": 10, "affected": 250000, "damage": 52000},
    "Extreme temperature": {"deaths": 60, "injured": 140, "affected": 40000, "damage": 18000},
    "Mass movement (wet)": {"deaths": 45, "injured": 160, "affected": 22000, "damage": 26000},
    "Wildfire": {"deaths": 15, "injured": 60, "affected": 18000, "damage": 40000},
    "Epidemic": {"deaths": 90, "injured": 500, "affected": 180000, "damage": 30000},
    "Mass movement (dry)": {"deaths": 20, "injured": 70, "affected": 15000, "damage": 22000},
    "Infestation": {"deaths": 5, "injured": 0, "affected": 110000, "damage": 35000},
    "Glacial lake outburst flood": {"deaths": 65, "injured": 210, "affected": 32000, "damage": 68000}
}

# Seasonal peak month defaults per disaster type
DISASTER_PEAK_MONTH = {
    "Flood": 8,
    "Storm": 10,
    "Earthquake": datetime.now(timezone.utc).month,
    "Drought": 5,
    "Extreme temperature": 6,
    "Mass movement (wet)": 7,
    "Wildfire": 3,
    "Epidemic": 9,
    "Mass movement (dry)": 2,
    "Infestation": 4,
    "Glacial lake outburst flood": 6
}

# Intensity factors influence overall impact
INTENSITY_FACTORS = {
    "emerging": 0.65,
    "escalating": 1.0,
    "severe": 1.75
}

# Proximity configuration
PROXIMITY_CONFIG = {
    "in_zone": {"label": "Hypothetical in-zone observer"},
    "nearby": {"label": "Hypothetical nearby observer"},
    "monitoring": {"label": "Hypothetical remote observer"}
}


def _validate_disaster_type(value):
    return _valid_choice(value, DISASTER_TYPE_CODES, "disaster type")


def _validate_region(value):
    return _valid_choice(value, REGION_PROFILES, "region")


def _validate_intensity(value):
    return _valid_choice(value, INTENSITY_FACTORS, "intensity")


def _validate_proximity(value):
    return _valid_choice(value, PROXIMITY_CONFIG, "proximity")


def _deterministic_variation(region: str, disaster_type: str) -> float:
    """Generate small deterministic variation (±8%) to keep simulations lively."""
    key = (len(region) * 7) + DISASTER_TYPE_CODES[disaster_type] * 11
    return 1 + ((key % 5) - 2) * 0.04  # between ~0.92 and 1.08


def build_simulation_features(region: str, disaster_type: str, intensity: str):
    region = _validate_region(region)
    disaster_type = _validate_disaster_type(disaster_type)
    intensity = _validate_intensity(intensity)

    profile = REGION_PROFILES[region]
    baseline = DISASTER_BASELINES[disaster_type]

    intensity_factor = INTENSITY_FACTORS[intensity]
    variation = _deterministic_variation(region, disaster_type)
    vulnerability = profile["vulnerability"]
    multiplier = intensity_factor * vulnerability * variation

    def scale_value(value: float, scale_multiplier: float) -> float:
        return max(0.0, value * scale_multiplier)

    simulated = {
        "deaths": float(int(scale_value(baseline["deaths"], multiplier))),
        "injured": float(int(scale_value(baseline["injured"], multiplier))),
        "affected": float(int(scale_value(baseline["affected"], multiplier * 1.1))),
        "damage": float(int(scale_value(baseline["damage"], multiplier * 1.2))),
        "latitude": profile["latitude"],
        "longitude": profile["longitude"],
        "month": DISASTER_PEAK_MONTH.get(disaster_type, datetime.now(timezone.utc).month),
        "disaster_type_code": DISASTER_TYPE_CODES[disaster_type]
    }

    return simulated


# Feature order expected by the model
BASE_FEATURES = [
    "deaths",
    "injured",
    "affected",
    "damage",
    "latitude",
    "longitude",
    "month",
    "disaster_type_code"
]

FEATURE_ORDER = BASE_FEATURES + [
    "region_density",
    "weather_temperature",
    "weather_humidity",
    "weather_rain_mm",
    "weather_wind_kmph"
]


SCALER_COLUMNS = [
    "Total Deaths",
    "No. Injured",
    "No. Affected",
    "Total Damage ('000 US$)",
    "Latitude",
    "Longitude",
    "Start Month",
    "Disaster_Type_Code",
    "Region Density",
    "Weather Temperature",
    "Weather Humidity",
    "Weather Rain_mm",
    "Weather Wind_kmph"
]

FEATURE_TO_SCALER = dict(zip(FEATURE_ORDER, SCALER_COLUMNS))


def validate_features(data):
    cleaned = {}
    for field in BASE_FEATURES:
        if field not in data:
            raise ValueError(f"Missing field: {field}")
        value = data[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} must be numeric")
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise ValueError(f"{field} must be finite") from None
        if not math.isfinite(number):
            raise ValueError(f"{field} must be finite")
        cleaned[field] = number
    for field in ("deaths", "injured", "affected", "damage"):
        if not 0 <= cleaned[field] <= 1e12:
            raise ValueError(f"{field} must be between 0 and 1e12")
    for field, lower, upper in (("latitude", -90, 90), ("longitude", -180, 180)):
        if not lower <= cleaned[field] <= upper:
            raise ValueError(f"{field} outside valid range")
    if not cleaned["month"].is_integer() or not 1 <= cleaned["month"] <= 12:
        raise ValueError("month must be an integer from 1 to 12")
    if not cleaned["disaster_type_code"].is_integer() or cleaned["disaster_type_code"] not in DISASTER_TYPE_CODES.values():
        raise ValueError("Unsupported disaster_type_code")
    return cleaned


def run_model_inference(features: dict):
    """Run model prediction and return severity plus probability vector."""
    features = validate_features(features)
    model, scaler = load_artifacts()
    enriched = augment_feature_vector(features, base_dir=BASE_DIR)
    feature_frame = pd.DataFrame([{
        FEATURE_TO_SCALER[key]: float(enriched[key]) for key in FEATURE_ORDER
    }], columns=SCALER_COLUMNS)
    scaled_features = scaler.transform(feature_frame)
    probabilities = np.asarray(model(scaled_features, training=False))[0]
    if probabilities.shape != (3,) or not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1.0, atol=0.001):
        raise RuntimeError("Invalid model output")
    severity_index = int(np.argmax(probabilities))
    severity = severity_map[severity_index]
    probability_map = {
        severity_map[idx]: round(float(prob), 4)
        for idx, prob in enumerate(probabilities)
    }
    return severity, probability_map, enriched


def _response(features, proximity):
    severity, scores, enriched = run_model_inference(features)
    return {
        "severity": severity,
        "probabilities": scores,
        "guidance": get_action(severity, proximity),
        "scenario_only": True,
        "notice": NOTICE,
        "alert_sent": False,
        "derived": {
            "region": enriched["region_key"],
            "season": enriched["season_key"],
            "region_density": enriched["region_density"],
            "weather_source": "bundled seasonal sample or fallback; not live",
            "weather": {
                "temperature": enriched["weather_temperature"],
                "humidity": enriched["weather_humidity"],
                "rain_mm": enriched["weather_rain_mm"],
                "wind_kmph": enriched["weather_wind_kmph"],
            },
        },
    }


@app.get("/")
def home():
    return render_template("index_floods.html")


@app.get("/health")
def health():
    # Liveness, not model readiness: first inference loads the bundled artifacts.
    return jsonify({"status": "ok", "scenario_only": True, "model": "lazy-loaded"})


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Request body too large"}), 413


@app.post("/predict")
def predict():
    try:
        data = _json_object()
        features = validate_features(data)
        proximity = _validate_proximity(data.get("proximity", "in_zone"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    try:
        return jsonify(_response(features, proximity))
    except Exception:
        LOGGER.exception("Scenario inference failed")
        return jsonify({"error": "Scenario model unavailable"}), 503


@app.post("/simulate")
def simulate():
    try:
        data = _json_object()
        region = _validate_region(data.get("region"))
        disaster = _validate_disaster_type(data.get("disaster_type"))
        intensity = _validate_intensity(data.get("intensity"))
        proximity = _validate_proximity(data.get("proximity"))
        features = build_simulation_features(region, disaster, intensity)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    try:
        result = _response(features, proximity)
        result["simulation"] = {
            "region": region, "disaster_type": disaster, "intensity": intensity,
            "proximity": PROXIMITY_CONFIG[proximity], "features": features,
        }
        return jsonify(result)
    except Exception:
        LOGGER.exception("Scenario inference failed")
        return jsonify({"error": "Scenario model unavailable"}), 503


@app.get("/weather")
def weather():
    region, season = request.args.get("region"), request.args.get("season")
    if not region or not season:
        return jsonify({"error": "region and season query params required"}), 400
    try:
        metrics = _load_weather().get(region, {}).get(season)
    except (OSError, ValueError):
        LOGGER.exception("Weather samples unavailable")
        return jsonify({"error": "Weather samples unavailable"}), 503
    if not metrics:
        return jsonify({"error": "No bundled weather sample"}), 404
    return jsonify({"region": region, "season": season, "metrics": metrics,
                    "source": "bundled seasonal sample; not live weather"})


@app.get("/floods/estimate")
def floods_estimate():
    state = _normalize_state(request.args.get("state", ""))
    if not state or len(state) > 100:
        return jsonify({"error": "Valid state query param required"}), 400
    try:
        df = _load_floods()
        # Exact, normalized state names only. Never interpret request text as regex.
        aliases = {"CHHATTISGARH": {"CHHATTISGARH", "CHATTISGARH"},
                   "NEW DELHI": {"NEW DELHI", "DELHI"}}
        states = df["State"].fillna("").map(_normalize_state)
        matches = df[states.isin(aliases.get(state, {state}))].copy()
        matches["parsed"] = pd.to_datetime(matches["Start Date"], errors="coerce")
        matches = matches.dropna(subset=["parsed"]).sort_values("parsed", ascending=False)
        if matches.empty:
            return jsonify({"found": False, "state": state, "source": "historical inventory"})
        row = matches.iloc[0]
        return jsonify({
            "found": True, "state": _optional_text(row["State"]),
            "start_date": _optional_text(row.get("Start Date")),
            "end_date": _optional_text(row.get("End Date")),
            "deaths": _optional_count(row.get("Human fatality")),
            "injured": _optional_count(row.get("Human injured")),
            "displaced": _optional_count(row.get("Human Displaced")),
            "damage_text": _optional_text(row.get("Extent of damage ")),
            "source": "historical inventory; not a prediction",
        })
    except (OSError, ValueError, KeyError):
        LOGGER.exception("Flood inventory unavailable")
        return jsonify({"error": "Historical data unavailable"}), 503


if __name__ == "__main__":
    app.run(debug=False)
