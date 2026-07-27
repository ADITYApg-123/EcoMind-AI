import os
import shap
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from src.data_pipeline import load_processed_data, chronological_train_test_split, apply_scaler
from src.models.xgboost_model import XGBoostModel

def run_shap_analysis(X_test_scaled: pd.DataFrame, model: XGBoostModel, save_dir: str = None):
    """
    Runs SHAP TreeExplainer on the tuned XGBoost model.
    Generates plots and returns the top feature importance list for LLM context.
    """
    # Sample down to 1000 for reasonable computation time
    X_sample = X_test_scaled.sample(n=min(1000, len(X_test_scaled)), random_state=42)
    
    print("Computing SHAP values (this may take a moment)...")
    explainer = shap.TreeExplainer(model.model)
    shap_values = explainer.shap_values(X_sample)
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.style.use('dark_background')
        
        # 1. Summary Plot (Global Importance)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.savefig(os.path.join(save_dir, 'shap_summary.png'), bbox_inches='tight')
        plt.close()
        
        # 2. Dependence Plot for top feature
        # Calculate mean absolute SHAP values to find the top feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_feature_idx = np.argmax(mean_abs_shap)
        top_feature_name = X_sample.columns[top_feature_idx]
        
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(top_feature_name, shap_values, X_sample, show=False)
        plt.savefig(os.path.join(save_dir, f'shap_dependence_{top_feature_name}.png'), bbox_inches='tight')
        plt.close()
        
    # Extract top 5 features by absolute mean SHAP value
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = pd.DataFrame({
        'Feature': X_sample.columns,
        'Importance': mean_abs_shap
    }).sort_values('Importance', ascending=False)
    
    top_features = feature_importance.head(5).to_dict('records')
    return top_features, explainer, shap_values

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'features.csv')
    df = load_processed_data(data_path)
    _, X_test, _, _ = chronological_train_test_split(df)
    
    scaler = joblib.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl'))
    X_test_s = apply_scaler(scaler, X_test)
    
    model = XGBoostModel()
    model.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'tuned_xgboost.pkl'))
    
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'artifacts', 'shap')
    top_features, _, _ = run_shap_analysis(X_test_s, model, save_dir)
    
    print("\n--- SHAP Top 5 Important Features ---")
    for f in top_features:
        print(f"{f['Feature']}: {f['Importance']:.2f}")
    
    print(f"\nSaved SHAP plots to {save_dir}")
