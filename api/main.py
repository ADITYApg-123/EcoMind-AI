import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional

from src.models.xgboost_model import XGBoostModel
from src.anomaly_detection import AnomalyDetector
from src.llm_explainer import GeminiExplainer
from src.explainability import run_shap_analysis

# Initialize FastAPI
app = FastAPI(title="EcoMind Energy Forecasting API", version="1.0.0")

# Globals for models
model = None
scaler = None
detector = None
explainer = None

class PredictionRequest(BaseModel):
    timestamp: str
    features: Dict[str, float]
    actual_mw: Optional[float] = None

@app.on_event("startup")
def load_models():
    global model, scaler, detector, explainer
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, 'models', 'tuned_xgboost.pkl')
    scaler_path = os.path.join(base_dir, 'models', 'scaler.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise RuntimeError("Models not found. Please run training pipeline first.")
        
    model = XGBoostModel()
    model.load(model_path)
    scaler = joblib.load(scaler_path)
    
    detector = AnomalyDetector(n_std=3.0)
    # Hardcode the historical residual std from training for speed (it was 237.95 MW)
    detector.residual_std = 237.95 
    
    explainer = GeminiExplainer()
    print("All models loaded successfully.")

@app.post("/predict")
def predict(req: PredictionRequest):
    try:
        # 1. Convert features to DataFrame
        df_features = pd.DataFrame([req.features])
        
        # 2. Scale features
        scaled_features = pd.DataFrame(scaler.transform(df_features), columns=df_features.columns)
        
        # 3. Predict
        preds = model.predict(scaled_features)
        predicted_mw = float(preds.iloc[0])
        
        response = {
            "timestamp": req.timestamp,
            "predicted_mw": predicted_mw
        }
        
        # 4. Anomaly Detection & Explanation if actual MW is provided
        if req.actual_mw is not None:
            response["actual_mw"] = req.actual_mw
            anomaly_info = detector.detect_single(req.actual_mw, predicted_mw)
            response["anomaly_analysis"] = anomaly_info
            
            if anomaly_info["is_anomaly"]:
                # Get SHAP context (pass None for save_dir to skip plotting)
                top_features, _, _ = run_shap_analysis(scaled_features, model, save_dir=None)
                
                # Build context for LLM
                dt = pd.to_datetime(req.timestamp)
                context = {
                    "timestamp": req.timestamp,
                    "actual_mw": req.actual_mw,
                    "predicted_mw": predicted_mw,
                    "deviation_pct": anomaly_info["deviation_pct"],
                    "lower_bound": anomaly_info["lower_bound"],
                    "upper_bound": anomaly_info["upper_bound"],
                    "hour": dt.hour,
                    "day_of_week": dt.day_name(),
                    "is_weekend": "Yes" if dt.dayofweek >= 5 else "No",
                    "is_holiday": "Unknown" 
                }
                
                # Get LLM Diagnostic
                diagnostic = explainer.explain_anomaly(context, top_features)
                response["llm_diagnostic"] = diagnostic
                
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}
