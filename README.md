# EcoMind AI

> An end-to-end AI-powered energy forecasting and anomaly detection platform.

Built as the final capstone project for the **1M1B × Microsoft Green Skills & Applied AI Internship** (May–July 2026).

---

## Problem

University and institutional campuses consume massive amounts of electricity, yet facility managers operate **reactively** — noticing problems only after waste has already occurred. There is no proactive, data-driven system to:

1. **Forecast** future resource consumption based on historical patterns.
2. **Detect** anomalous consumption events indicating infrastructure faults.
3. **Explain** why an anomaly occurred in plain, actionable language.

---

## Solution

EcoMind AI is a generalized energy analytics framework, validated on the **PJM Interconnection benchmark dataset** (~145,000 hourly records from 2002–2018), demonstrating its applicability to campus-scale energy management.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data & Features | pandas, numpy, scikit-learn, holidays |
| ML Models | Linear Regression, Random Forest, XGBoost, LSTM (PyTorch) |
| Experiment Tracking | MLflow |
| Hyperparameter Tuning | Optuna |
| Explainability | SHAP |
| Anomaly Detection | Prediction-interval thresholding |
| LLM Integration | Gemini API (google-generativeai) |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit + Plotly |
| Containerization | Docker + docker-compose |

---

## Project Structure

````ecomind/
├── data/
│   ├── raw/                    # PJME_hourly.csv (download separately)
│   └── processed/              # Feature-engineered CSV
├── notebooks/
│   └── 01_eda.ipynb            # Exploratory Data Analysis
├── src/
│   ├── data_pipeline.py
│   ├── feature_engineering.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── random_forest.py
│   │   ├── xgboost_model.py
│   │   └── lstm_model.py
│   ├── training.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── anomaly_detection.py
│   └── llm_explainer.py
├── api/
│   └── main.py                 # FastAPI backend
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── models/                     # Serialized models (gitignored)
├── mlruns/                     # MLflow runs (gitignored)
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.dashboard
├── requirements.txt
└── .env                        # API keys (gitignored — copy from .env.example)
```

---

## Quick Start

### 1. Clone & Install
````bash
git clone <repo-url>
cd ecomind
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Configure Environment
````bash
copy .env.example .env
# Edit .env and paste your GEMINI_API_KEY
```

### 3. Add Data
Download `PJME_hourly.csv` from [Kaggle — PJM Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) and place it in `data/raw/`.

### 4. Run the Full Pipeline
````bash
# (To be filled in as pipeline is built)
python src/training.py
```

### 5. Launch the Dashboard
````bash
# API (terminal 1)
uvicorn api.main:app --reload

# Dashboard (terminal 2)
streamlit run dashboard/app.py
```

### 6. Or use Docker (one command)
````bash
docker-compose up --build
```

---

## Results

> *Metrics will be updated after experiments are complete.*

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Linear Regression | — | — | — | — |
| Random Forest | — | — | — | — |
| XGBoost (tuned) | — | — | — | — |
| LSTM | — | — | — | — |
| **🏆 Winner** | | | | |

---

## Dataset

Developed on the **PJM Interconnection hourly energy consumption** dataset (~145,000 records, 2002–2018). This is a publicly available US grid benchmark dataset used in time-series forecasting research, chosen to demonstrate a methodology transferable to campus-scale energy management.

---

## Future Work

- Real-time streaming ingestion from IoT sensors
- Integration of weather data (Open-Meteo) for improved accuracy
- Temporal Fusion Transformer (TFT) for multi-horizon forecasting
- Multi-campus / multi-meter support
- User authentication and role-based access

---

*Built by Aditya Prakash Gupta — IIT Kharagpur (Mechanical Engineering + Minor in CS&E)*

## How to Run the Project

### Option 1: Docker (Recommended)
Ensure you have Docker and Docker Compose installed.
1. Add your `GEMINI_API_KEY` to the `.env` file.
2. Run the following command in the root directory:
```bash
docker-compose up --build
``
3. Open the Streamlit dashboard at `http://localhost:8501`.

### Option 2: Local Execution
If you prefer not to use Docker, you can run the components directly:

1. **Start the FastAPI Backend:**
```bash
uvicorn api.main:app --reload
``
The API will be available at `http://localhost:8000`.

2. **Start the Streamlit Frontend (in a new terminal):**
```bash
streamlit run app.py
``
The dashboard will open automatically in your browser.
