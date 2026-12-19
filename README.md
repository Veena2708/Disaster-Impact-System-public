# 🌍 Disaster Impact Prediction & Response System

An AI-powered disaster impact simulation system that predicts disaster severity, estimates potential losses, and provides basic emergency response guidance.

The application combines machine learning, weather context, and a rule-based expert system to support disaster awareness and response planning.

## 🚀 Live Demo

**[Access Live Application](https://disaster-impact-system-public.onrender.com/)**

**[View GitHub Repository](https://github.com/Veena2708/Disaster-Impact-System-public)**

## ✨ Features

- **Disaster Severity Prediction:** Predicts disaster severity as Low, Medium, or High.
- **Regional Impact Simulation:** Simulates disaster impact for selected regions.
- **Impact Estimation:** Displays estimated deaths, injuries, affected population, and property damage.
- **Weather Context:** Incorporates weather information into simulation results.
- **Emergency Guidance:** Provides basic safety recommendations using a rule-based expert system.
- **Telegram Alerts:** Supports optional notifications for Medium and High severity predictions.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Machine Learning | TensorFlow, Keras |
| Data Processing | Pandas, NumPy |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Render |
| Production Server | Gunicorn |

## 📂 Project Structure

```text
Disaster-Impact-System-public/
│
├── backend/
│   ├── app.py
│   ├── static/
│   │   └── weather_samples.json
│   └── templates/
│       └── index_floods.html
│
├── dataset/
│   ├── disasterIND.csv
│   ├── India_Floods_Inventory_cleaned.csv
│   └── regional_contacts.csv
│
├── expert_system/
│   └── rules.py
│
├── model/
│   ├── severity_model.h5
│   └── scaler.pkl
│
├── shared/
│   └── feature_enrichment.py
│
├── manual.txt
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/Veena2708/Disaster-Impact-System-public.git
```

### 2. Navigate to the project directory

```bash
cd Disaster-Impact-System-public
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
cd backend
python app.py
```

### 5. Open the application

Visit:

```text
http://localhost:5000
```

## ☁️ Deployment

The application is deployed on **Render** using Gunicorn as the production application server.

**Build Command:**

```bash
pip install -r requirements.txt
```

**Start Command:**

```bash
cd backend && gunicorn app:app
```

**Live URL:** https://disaster-impact-system-public.onrender.com/

## 🔔 Optional Telegram Integration

The project supports optional Telegram notifications for Medium and High severity predictions.

Telegram integration requires configuring your own bot credentials. Keep private credentials out of public repositories.

## 📖 Documentation

Refer to [`manual.txt`](manual.txt) for additional information about the project modules and workflow.

## 🎯 Project Objective

To demonstrate how machine learning and rule-based expert systems can be integrated to simulate disaster impacts, estimate potential losses, and provide basic emergency response guidance.

## 👩‍💻 Author

**Veena Sahithi Gummidelli**

- GitHub: [Veena2708](https://github.com/Veena2708)
- Project Repository: [Disaster Impact System](https://github.com/Veena2708/Disaster-Impact-System-public)
- Live Application: [Try the Project](https://disaster-impact-system-public.onrender.com/)
