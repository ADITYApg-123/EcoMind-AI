<p align="center">
  <h1 align="center">⚡ EcoMind AI</h1>
  <p align="center">
    <strong>Intelligent Energy Demand Forecasting & Anomaly Detection Platform</strong>
  </p>
  <p align="center">
    <em>An end-to-end ML system that forecasts grid-level energy consumption, detects infrastructure anomalies in real time, and generates actionable diagnostics using Google Gemini LLM.</em>
  </p>
  <p align="center">
    <a href="#-quick-start">Quick Start</a> •
    <a href="#-architecture">Architecture</a> •
    <a href="#-results">Results</a> •
    <a href="#-demo">Demo</a> •
    <a href="#-documentation">Documentation</a>
  </p>
</p>

---

## 📌 About

**EcoMind AI** is a production-grade energy analytics platform built as the capstone project for the **1M1B × Microsoft Green Skills & Applied AI Internship** (May–July 2026). It demonstrates how machine learning, explainable AI, and large language models can be combined into a single deployable system to transform reactive energy management into a proactive, data-driven operation.

The system is validated on the **PJM Interconnection benchmark dataset** (~145,000 hourly records spanning 2002–2018), demonstrating a methodology that is directly transferable to campus-scale and institutional energy management.

### Key Capabilities

| Capability | Description |
|---|---|
| 🔮 **Demand Forecasting** | Predicts hourly energy consumption with **0.90% MAPE** using a tuned XGBoost model |
| 🚨 **Anomaly Detection** | Flags infrastructure faults in real time using prediction-interval thresholding (±3σ) |
| 🤖 **LLM Diagnostics** | Generates plain-English root-cause analysis and recommended actions via Google Gemini |
| 📊 **Explainability** | Provides SHAP-based feature importance to explain *why* the model makes each prediction |
| 🌐 **REST API** | Production-ready FastAPI backend serving predictions, anomalies, and diagnostics |
| 🎨 **Live Dashboard** | Real-time Streamlit monitoring interface with dark-mode design |
| 🐳 **Containerized** | One-command deployment with Docker Compose |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        STREAMLIT DASHBOARD                       │
│           (app.py — Real-time monitoring & visualization)        │
└──────────────────────┬───────────────────────────────────────────┘
                       │ HTTP POST /predict
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│                         FASTAPI BACKEND                          │
│                        (api/main.py)                             │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────────┐  │
│  │  XGBoost    │  │   Anomaly    │  │   Gemini LLM           │  │
│  │  Predictor  │──│   Detector   │──│   Explainer            │  │
│  │  (Tuned)    │  │   (±3σ)      │  │   (Root Cause)         │  │
│  └─────────────┘  └──────────────┘  └────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
                       │
         ┌─────────────┴──────────────┐
         ▼                            ▼
┌─────────────────┐         ┌──────────────────┐
│  MLflow Tracking │         │  SHAP Explainer  │
│  (SQLite)        │         │  (TreeExplainer) │
└─────────────────┘         └──────────────────┘
```

### System Flow

1. **Data Ingestion** → Raw CSV is loaded, cleaned, and forward-filled for missing values.
2. **Feature Engineering** → 15+ features are extracted: temporal (hour, day, month), cyclical (sin/cos encodings), lag features (1h, 24h, 168h), and rolling statistics (24h/168h means & stds).
3. **Model Training** → Four models are trained with strict chronological splitting (no data leakage). All experiments are tracked in MLflow.
4. **Hyperparameter Tuning** → Optuna performs Bayesian optimization with TimeSeriesSplit cross-validation on the XGBoost model.
5. **Inference** → The tuned model predicts energy demand. If an actual reading is provided, the anomaly detector checks if it falls outside the ±3σ prediction interval.
6. **LLM Diagnostics** → When an anomaly is flagged, SHAP feature importances and temporal context are sent to Gemini, which returns a structured JSON diagnostic (root cause, confidence, recommended action).

---

## 📊 Results

### Model Leaderboard (Baseline — Before Tuning)

| Model | RMSE (MW) | MAE (MW) | MAPE (%) | R² |
|---|---|---|---|---|
| Random Forest | 2,664.19 | 1,968.12 | 6.35 | 0.925 |
| XGBoost | 3,105.15 | 2,379.88 | 7.81 | 0.898 |
| Linear Regression | 3,266.30 | 2,503.26 | 8.22 | 0.887 |
| LSTM (PyTorch) | 30,429.57 | 29,598.66 | 100.00 | -8.78 |

### Final Model (Optuna-Tuned XGBoost)

| Metric | Value |
|---|---|
| **Test RMSE** | **383.20 MW** |
| **Test MAE** | **280.97 MW** |
| **Test MAPE** | **0.90%** |
| **Test R²** | **0.9969** |

> The Optuna-tuned XGBoost achieved an **85.6% RMSE reduction** over the Linear Regression baseline and a **7× improvement** over the untuned XGBoost model.

### Tuned Hyperparameters (Best Trial)

| Parameter | Value |
|---|---|
| `n_estimators` | 270 |
| `max_depth` | 7 |
| `learning_rate` | 0.1768 |
| `subsample` | 0.9212 |
| `colsample_bytree` | 0.6945 |
| `reg_alpha` | 0.4340 |
| `reg_lambda` | 3.9734 |

### Segmented Error Analysis

| Segment | RMSE (MW) | MAE (MW) | MAPE (%) |
|---|---|---|---|
| **Peak Hours** (8AM–8PM) | 448.92 | 345.64 | 1.04 |
| **Off-Peak Hours** | 286.73 | 209.51 | 0.73 |
| **Weekdays** | 387.90 | 285.82 | 0.91 |
| **Weekends** | 371.20 | 276.82 | 0.94 |
| **Summer** | 426.71 | 316.57 | 0.88 |
| **Winter** | 383.63 | 285.59 | 0.88 |
| **Spring** | 356.56 | 262.19 | 0.92 |
| **Fall** | 355.47 | 264.76 | 0.90 |

> The model performs best during **off-peak hours** (RMSE 286 MW) and struggles most during **peak hours** (RMSE 448 MW) — consistent with the higher variability in daytime demand driven by occupancy and HVAC cycling patterns.

### SHAP Feature Importance (Top 5)

| Feature | Mean |SHAP| |
|---|---|
| `lag_1h` | 4,955.46 |
| `hour_cos` | 619.25 |
| `hour` | 346.50 |
| `hour_sin` | 214.04 |
| `lag_168h` | 143.72 |

> The 1-hour lag feature dominates predictions, confirming that short-term autocorrelation is the strongest signal. Cyclical hour encodings (`hour_cos`, `hour_sin`) rank 2nd and 4th, validating the feature engineering decision to encode time-of-day as continuous signals rather than one-hot categories.

### Anomaly Detection

| Metric | Value |
|---|---|
| Threshold | ±3σ (±713.85 MW) |
| Total Test Records | 29,039 |
| Anomalies Detected | 2,112 (7.27%) |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+ (tested on 3.12)
- Git
- (Optional) Docker & Docker Compose for containerized deployment
- (Optional) Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) for LLM diagnostics

### 1. Clone & Install

```bash
git clone https://github.com/ADITYApg-123/EcoMind-AI.git
cd EcoMind-AI
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY (optional — system works without it)
```

### 3. Download the Dataset

Download `PJME_hourly.csv` from [Kaggle — PJM Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) and place it in `data/raw/`.

### 4. Run the ML Pipeline

```bash
# Step 1: Feature Engineering
python -m src.feature_engineering

# Step 2: Train All Models (Baseline)
python -m src.training

# Step 3: Optuna Hyperparameter Tuning
python -m src.tuning

# Step 4: Evaluation & Error Analysis
python -m src.evaluation

# Step 5: SHAP Explainability
python -m src.explainability
```

### 5. Launch the Application

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Terminal 2 — Streamlit Dashboard:**
```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

### 6. Docker Deployment (One Command)

```bash
docker-compose up --build
```

- Dashboard: http://localhost:8501
- API: http://localhost:8000
- API Docs (Swagger): http://localhost:8000/docs

---

## 📁 Project Structure

```
ecomind/
├── api/
│   ├── __init__.py
│   └── main.py                     # FastAPI REST backend
├── artifacts/
│   ├── evaluation/                 # Residual plots (interactive HTML)
│   └── shap/                       # SHAP summary & dependence plots
├── data/
│   ├── raw/                        # PJME_hourly.csv (not tracked in Git)
│   └── processed/                  # Feature-engineered dataset
├── models/                         # Serialized models & scaler (not tracked in Git)
├── notebooks/
│   └── 01_eda.ipynb                # Exploratory Data Analysis (Plotly)
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py            # Data loading, splitting, scaling
│   ├── feature_engineering.py      # Temporal, cyclical, lag, rolling features
│   ├── training.py                 # Multi-model training orchestrator + MLflow
│   ├── tuning.py                   # Optuna hyperparameter tuning (XGBoost)
│   ├── evaluation.py               # Segmented error analysis + residual plots
│   ├── explainability.py           # SHAP TreeExplainer analysis
│   ├── anomaly_detection.py        # Prediction-interval anomaly detector
│   ├── llm_explainer.py            # Gemini LLM root-cause diagnostics
│   └── models/
│       ├── __init__.py
│       ├── baseline.py             # Linear Regression wrapper
│       ├── random_forest.py        # Random Forest wrapper
│       ├── xgboost_model.py        # XGBoost wrapper (supports Optuna kwargs)
│       └── lstm_model.py           # PyTorch LSTM with sliding window
├── app.py                          # Streamlit dashboard
├── docker-compose.yml              # Multi-container orchestration
├── Dockerfile.api                  # FastAPI container
├── Dockerfile.streamlit            # Streamlit container
├── requirements.txt                # Pinned dependencies
├── .env.example                    # Environment template
├── .gitignore
└── README.md
```

---

## 🧠 Technical Deep Dive

### Feature Engineering Strategy

The raw dataset contains only two columns: `Datetime` and `PJME_MW`. All predictive power comes from engineered features:

| Category | Features | Rationale |
|---|---|---|
| **Temporal** | `hour`, `day_of_week`, `month`, `day_of_year`, `week_of_year` | Captures seasonal and weekly demand cycles |
| **Cyclical** | `hour_sin`, `hour_cos`, `month_sin`, `month_cos` | Encodes periodicity as continuous signals (midnight ≈ 11 PM, December ≈ January) |
| **Lag** | `lag_1h`, `lag_24h`, `lag_168h` | Exploits autocorrelation — what happened 1 hour, 1 day, and 1 week ago |
| **Rolling** | `rolling_mean_24h`, `rolling_std_24h`, `rolling_mean_168h`, `rolling_std_168h` | Captures local trend and volatility |

### Data Leakage Prevention

- **Chronological split only** — no random shuffling. The last 20% of the timeline is the test set.
- **Scaler fitted on train set only** — `StandardScaler` is fit on training data and applied to test data without refitting.
- **Lag features computed before splitting** — prevents information from future timestamps bleeding into past rows.

### Anomaly Detection Methodology

The detector uses a **prediction-interval thresholding** approach:

1. Train the tuned XGBoost on the training set.
2. Compute residuals on the training set: `residual = actual - predicted`.
3. Calculate `σ` (standard deviation of residuals) = **237.95 MW**.
4. For any new reading, flag as anomaly if: `actual ∉ [predicted - 3σ, predicted + 3σ]`.

This is more robust than static thresholds because the interval adapts to the model's own uncertainty and adjusts for time-of-day patterns.

### LLM Integration Design

When an anomaly is detected, the system constructs a structured prompt containing:
- Anomaly metadata (actual vs predicted, deviation %, bounds)
- Temporal context (hour, day, season)
- SHAP feature importances (what drove the prediction)

Gemini responds in **structured JSON** with three fields:
```json
{
  "root_cause": "HVAC cooling system failure during peak afternoon demand...",
  "confidence": "High — deviation exceeds 5% during known high-load period",
  "recommended_action": "Dispatch maintenance team to inspect Building B cooling units..."
}
```

The system gracefully degrades — if the API key is missing or quota is exceeded, it returns ML-only diagnostics instead of failing.

---

## 🛠️ Tech Stack

| Layer | Technology | Version |
|---|---|---|
| **Language** | Python | 3.12 |
| **Data Processing** | pandas, NumPy | 2.x |
| **ML Models** | scikit-learn, XGBoost, PyTorch | Latest |
| **Experiment Tracking** | MLflow (SQLite backend) | 2.x |
| **Hyperparameter Tuning** | Optuna | 4.x |
| **Explainability** | SHAP | 0.46+ |
| **LLM** | Google Gemini API (`google-genai`) | 2.14+ |
| **API Framework** | FastAPI + Uvicorn | 0.115+ |
| **Dashboard** | Streamlit + Plotly | 1.45+ |
| **Containerization** | Docker + Docker Compose | Latest |

---

## 📈 Dataset

| Property | Value |
|---|---|
| **Source** | [PJM Interconnection LLC via Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) |
| **File** | `PJME_hourly.csv` |
| **Records** | ~145,000 hourly observations |
| **Time Range** | 2002–2018 |
| **Target Variable** | `PJME_MW` (megawatts consumed per hour) |
| **Geography** | PJM East region (Eastern US grid) |

This is a widely-used benchmark in time-series forecasting research, chosen to demonstrate a methodology transferable to campus-scale energy management systems.

---

## 🔮 Future Work

- [ ] Real-time streaming ingestion from IoT sensors (MQTT / Kafka)
- [ ] Weather data integration (Open-Meteo API) for improved accuracy
- [ ] Temporal Fusion Transformer (TFT) for multi-horizon forecasting
- [ ] Multi-campus / multi-meter support with tenant isolation
- [ ] User authentication and role-based access control
- [ ] CI/CD pipeline with GitHub Actions
- [ ] Cloud deployment (GCP Cloud Run / Azure Container Apps)

---

## 📄 License

This project is developed as an academic capstone and is available for educational purposes.

---

## 👤 Author

**Aditya Prakash Gupta**
- 🎓 IIT Kharagpur — Mechanical Engineering + Minor in Computer Science & Engineering
- 🏢 1M1B × Microsoft Green Skills & Applied AI Internship (May–July 2026)
- 🔗 [GitHub](https://github.com/ADITYApg-123)

---

<p align="center">
  <em>Built with ❤️ for sustainable campus operations</em>
</p>
