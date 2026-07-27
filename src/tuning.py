import os
import optuna
import mlflow
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb

from src.data_pipeline import load_processed_data, chronological_train_test_split, fit_scaler, apply_scaler
from src.models.xgboost_model import XGBoostModel

def tune_xgboost(n_trials=10):
    # 1. Setup MLflow
    mlruns_path = os.path.join(os.path.dirname(__file__), '..', 'mlruns.db')
    mlflow.set_tracking_uri(f"sqlite:///{mlruns_path.replace(os.sep, '/')}")
    mlflow.set_experiment("ecomind-energy-forecasting")
    
    # 2. Load and Scale Data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'features.csv')
    df = load_processed_data(data_path)
    
    # We only tune on the training set to prevent test leakage
    X_train, X_test, y_train, y_test = chronological_train_test_split(df, test_ratio=0.2)
    
    scaler_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl')
    scaler = fit_scaler(X_train, save_path=scaler_path)
    X_train_s = apply_scaler(scaler, X_train)
    X_test_s = apply_scaler(scaler, X_test)
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 9),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 5.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 5.0),
            'n_jobs': -1,
            'random_state': 42
        }
        
        tscv = TimeSeriesSplit(n_splits=3) # 3 splits for tuning speed
        scores = []
        
        # Convert to numpy arrays for TimeSeriesSplit index slicing
        X_arr = X_train_s.values
        y_arr = y_train.values
        
        for train_idx, val_idx in tscv.split(X_arr):
            X_tr, y_tr = X_arr[train_idx], y_arr[train_idx]
            X_val, y_val = X_arr[val_idx], y_arr[val_idx]
            
            model = xgb.XGBRegressor(**params)
            model.fit(X_tr, y_tr)
            
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            scores.append(rmse)
            
        return np.mean(scores)
        
    print(f"\n--- Starting Optuna Tuning for XGBoost ({n_trials} trials) ---")
    study = optuna.create_study(direction='minimize', study_name='xgboost_tuning')
    
    # Run trials
    study.optimize(objective, n_trials=n_trials)
    
    print("\n--- Best Trial ---")
    print(f"Validation RMSE: {study.best_value:.2f}")
    print("Best Params:", study.best_params)
    
    # Retrain on full train set with best params
    print("\n--- Retraining Best Model on Full Train Set ---")
    best_params = study.best_params
    best_params['n_jobs'] = -1
    best_params['random_state'] = 42
    
    final_wrapper = XGBoostModel(**best_params)
    final_wrapper.train(X_train_s, y_train)
    
    final_preds = final_wrapper.predict(X_test_s)
    
    final_test_rmse = np.sqrt(mean_squared_error(y_test, final_preds))
    final_test_mae = mean_absolute_error(y_test, final_preds)
    final_test_r2 = r2_score(y_test, final_preds)
    final_test_mape = np.mean(np.abs((y_test - final_preds) / y_test)) * 100
    
    print(f"Final Test RMSE: {final_test_rmse:.2f}")
    
    # Log to MLflow
    with mlflow.start_run(run_name="XGBoost_Optuna_Tuned"):
        mlflow.log_params(study.best_params)
        mlflow.log_metric("rmse", final_test_rmse)
        mlflow.log_metric("mae", final_test_mae)
        mlflow.log_metric("r2", final_test_r2)
        mlflow.log_metric("mape", final_test_mape)
        mlflow.xgboost.log_model(final_wrapper.model, "model")
        print("Logged tuned model to MLflow.")
        
    tuned_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'tuned_xgboost.pkl')
    final_wrapper.save(tuned_path)
    print(f"Saved tuned XGBoost to {tuned_path}")

if __name__ == "__main__":
    # In a real scenario we'd do n_trials=50 or 100. Doing 10 here for reasonable execution time.
    tune_xgboost(n_trials=10)
