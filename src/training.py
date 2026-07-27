import os
import mlflow
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.data_pipeline import load_processed_data, chronological_train_test_split, fit_scaler, apply_scaler
from src.models.baseline import LinearRegressionModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.models.lstm_model import LSTMTrainer

def compute_metrics(y_true, y_pred):
    # Align indices and drop NaNs (LSTM produces NaNs for first window)
    mask = ~y_pred.isna()
    yt = y_true[mask]
    yp = y_pred[mask]
    
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    mape = np.mean(np.abs((yt - yp) / yt)) * 100
    r2 = r2_score(yt, yp)
    return {'rmse': rmse, 'mae': mae, 'mape': mape, 'r2': r2}

def train_all_models():
    # 1. Setup MLflow
    mlruns_path = os.path.join(os.path.dirname(__file__), '..', 'mlruns.db')
    mlflow.set_tracking_uri(f"sqlite:///{mlruns_path.replace(os.sep, '/')}")
    mlflow.set_experiment("ecomind-energy-forecasting")
    
    # 2. Load and split data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'features.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Processed data not found at {data_path}. Run src/feature_engineering.py first.")
        
    df = load_processed_data(data_path)
    X_train, X_test, y_train, y_test = chronological_train_test_split(df, test_ratio=0.2)
    
    # 3. Scale data
    scaler_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl')
    scaler = fit_scaler(X_train, save_path=scaler_path)
    X_train_s = apply_scaler(scaler, X_train)
    X_test_s = apply_scaler(scaler, X_test)
    
    models = {
        'LinearRegression': LinearRegressionModel(),
        'RandomForest': RandomForestModel(n_estimators=50, max_depth=10, n_jobs=-1), # smaller for speed
        'XGBoost': XGBoostModel(n_estimators=100, max_depth=6),
        'LSTM': LSTMTrainer(epochs=5, window_size=24, batch_size=256) # fewer epochs for fast baseline
    }
    
    results = []
    
    # 4. Train and track
    for model_name, model in models.items():
        with mlflow.start_run(run_name=f"{model_name}_baseline"):
            print(f"\n--- Training {model_name} ---")
            model.train(X_train_s, y_train)
            preds = model.predict(X_test_s)
            
            metrics = compute_metrics(y_test, preds)
            
            mlflow.log_param("model_type", model_name)
            for k, v in metrics.items():
                mlflow.log_metric(k, v)
                
            # Log model conditionally based on type (PyTorch vs Scikit-learn vs XGBoost)
            if model_name == 'LSTM':
                # Model artifact logging for pytorch is slightly more involved, skip for baseline script
                pass
            else:
                mlflow.sklearn.log_model(model.model, "model")
                
            metrics['model'] = model_name
            results.append(metrics)
            print(f"{model_name} - RMSE: {metrics['rmse']:.2f}")

    # 5. Model Comparison
    results_df = pd.DataFrame(results).sort_values('rmse')
    print("\nModel Leaderboard:")
    print(results_df[['model', 'rmse', 'mae', 'mape', 'r2']].to_string(index=False))
    
    best_model_name = results_df.iloc[0]['model']
    print(f"\nBest model: {best_model_name}")
    
    # Save the winner
    best_model_path = os.path.join(os.path.dirname(__file__), '..', 'models', f"best_model.{'pt' if best_model_name == 'LSTM' else 'pkl'}")
    models[best_model_name].save(best_model_path)
    print(f"Saved best model to {best_model_path}")

if __name__ == "__main__":
    train_all_models()
