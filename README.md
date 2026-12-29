# Disaster Impact Prediction & Response System

A portfolio project exploring how machine learning, environmental context, and a rule-based expert system can support **educational disaster scenario analysis**. The Flask application classifies hypothetical impact profiles into Low, Medium, or High severity and presents the assumptions and historical context separately.

> **Scope:** This is not a live forecast, evacuation tool, emergency warning service, or source of confirmed disaster conditions. In real emergencies, follow official advisories. No notifications are sent by this public demo.

## Features

- Interactive scenario builder with disaster type, region, season, assumed intensity and hypothetical observer context.
- Severity classification using the existing trained Keras model weights, lightweight NumPy inference and scikit-learn scaler.
- Transparent illustrative scenario inputs and uncalibrated model class scores.
- Bundled seasonal weather context (not live observations).
- Separate historical flood records from the supplied India Floods Inventory; missing counts remain unknown.
- Rule-based preparedness discussion prompts, without automatic emergency alerts.
- Flask JSON endpoints, input validation, bounded request sizes, sanitized errors and regression tests.

## Architecture

```mermaid
flowchart LR
    A[Scenario inputs] --> B[Flask validation]
    B --> C[Feature enrichment]
    C --> D[StandardScaler]
    D --> E[NumPy inference of Keras weights]
    E --> F[Severity class and scores]
    F --> G[Rule-based discussion]
    G --> H[Web results]
    I[Historical flood inventory] --> H
    J[Bundled weather samples] --> C
```

### Model and data

The bundled model consumes 13 features: four assumed impact quantities, coordinates, month, disaster-type code, regional density factor, and four seasonal sample-weather values. The UI produces illustrative inputs from preset baselines, intensity and regional multipliers; these are **inputs**, not casualty or damage predictions from the model. Damage is expressed in thousands of US dollars to match the scaler schema.

The original model and scaler remain unchanged. The scaler records scikit-learn 1.8.0. Training code, label construction, held-out evaluation, calibration and real-world validity have not been established in this repository. Consequently no accuracy, prediction confidence, warning lead time, or real-world reliability is claimed. The model's nearest-region weather proxy can differ from the user's selected region. Historical inventory fields are shown in their original context; displaced counts are not relabeled as affected counts, and free-text historical damage is not converted into a numeric currency estimate.

## Tech stack

Python 3.12 · Flask · NumPy · h5py · scikit-learn · pandas · HTML/CSS/JavaScript · Gunicorn. TensorFlow/Keras is optional for local equivalence verification, not required at runtime.

## Run locally

```bash
git clone https://github.com/Veena2708/Disaster-Impact-System-public.git
cd Disaster-Impact-System-public
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python backend/app.py
```

Open http://localhost:5000. On first scenario inference the bundled model and scaler are loaded. Only load trusted repository model artifacts; pickle is unsafe for untrusted uploads.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Scenario dashboard |
| GET | `/health` | HTTP liveness (not model readiness) |
| POST | `/predict` | Classify supplied hypothetical impact features |
| POST | `/simulate` | Classify a preset city/intensity scenario |
| GET | `/weather?region=Kerala&season=Monsoon` | Bundled seasonal weather sample |
| GET | `/floods/estimate?state=KERALA` | Latest dated exact-state historical record |

Example input for `POST /predict` (synthetic, not an event report):

```json
{
  "deaths": 20,
  "injured": 50,
  "affected": 1000,
  "damage": 500,
  "latitude": 17.38,
  "longitude": 78.48,
  "month": 8,
  "disaster_type_code": 4,
  "proximity": "monitoring"
}
```

## Verification

```bash
python -m unittest discover -s tests -v
```

Ten API regression tests and three lightweight-inference tests exercise malformed and oversized payloads, numeric validation, missing values, historical lookup, safe error responses, home/health routes and real inference with the original bundled model. These verify software behavior, not model predictive accuracy.

### Free-tier inference

The original H5 model and scaler are unchanged. The model has four Dense layers (ReLU, ReLU, ReLU, softmax). The runtime reads the exact existing weights with h5py and applies the equivalent float32 operations with NumPy; it does not import TensorFlow. On the review machine, the original ten-test TensorFlow run peaked at 664,752 KiB (~649 MiB), while the revised thirteen-test run peaked at 161,216 KiB (~157 MiB). These are local process peaks, not measured Render usage. A separate optional reference check matched scores within tolerance and class selections on 1,101 synthetic scaled feature vectors (maximum absolute score difference ~2.3e-6); this is not an accuracy benchmark.

```bash
python -m pip install -r requirements-reference.txt
python scripts/check_model_equivalence.py
```

Install only `requirements.txt` on the hosting service.

## Render deployment

**Hosted demo status:** Currently unavailable or unverified. Use the local instructions above until the Render service has been redeployed and its liveness and inference endpoints have been confirmed.

Use the repository root for the service:

- **Instance:** Free only (512 MB RAM; cold starts and usage limits apply).
- **Python:** `3.12` (specified in `.python-version`; check for an overriding `PYTHON_VERSION` setting in the Render dashboard).
- **Build:** `pip install -r requirements.txt`
- **Start:** `gunicorn --workers 1 --threads 2 --timeout 120 --bind 0.0.0.0:$PORT backend.app:app`
- **Health check:** `/health` (liveness only)

[Render Python version documentation](https://render.com/docs/python-version)

## Repository layout

- `backend/` — API, web dashboard and lightweight inference
- `scripts/check_model_equivalence.py` — optional Keras reference comparison
- `requirements-reference.txt` — optional local reference dependencies
- `shared/feature_enrichment.py` — weather/region/season feature enrichment
- `expert_system/rules.py` — educational discussion prompts
- `model/` — original trained artifacts
- `dataset/` — original CSV datasets
- `tests/` — API regression tests
- `manual.txt` — usage and presentation guide

## Future work

Reproduce training with documented provenance, validate performance on time-separated data, assess uncertainty and calibration, and independently evaluate whether live data supports a legitimate forecasting task. Any actual alerting system would need separate validation and appropriate authorization.

**Author:** Veena Sahithi Gummidelli · [GitHub](https://github.com/Veena2708)

