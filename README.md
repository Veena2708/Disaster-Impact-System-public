# Disaster Impact System

This is a student project that predicts disaster severity and gives basic emergency guidance.
It combines ML prediction, rule-based guidance, weather context, and optional Telegram alerts.

## Main Features

- Predicts severity as `Low`, `Medium`, or `High`
- Simulates disaster impact for selected regions
- Shows estimated deaths, injured, affected population, and damage
- Displays weather context in results
- Sends Telegram alert for `Medium`/`High` (if configured)

## Tech Stack

- Python + Flask
- TensorFlow/Keras
- Pandas + NumPy
- HTML/CSS/JavaScript

## Folder Structure

```text
disaster-impact-system-public/
├── backend/
│   ├── app.py
│   ├── static/weather_samples.json
│   └── templates/index_floods.html
├── dataset/
│   ├── disasterIND.csv
│   ├── India_Floods_Inventory_cleaned.csv
│   └── regional_contacts.csv
├── model/
│   ├── severity_model.h5
│   └── scaler.pkl
├── expert_system/rules.py
├── shared/feature_enrichment.py
├── manual.txt
└── requirements.txt
```

## How to Run

1. Open terminal in project root
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start app:

```bash
cd backend
python app.py
```

4. Open in browser:

```text
http://localhost:5000
```

## Telegram Alerts (Optional)

To test Telegram locally with your own credentials:

- Update token/chat IDs in `backend/app.py`
- Set `TELEGRAM_ENABLED = True`
- Restart server

## Documentation

For detailed explanation of modules and flow, see `manual.txt`.

## Note

This repository is public-safe and does not include private names, phone numbers, or telegram bot credentials.
