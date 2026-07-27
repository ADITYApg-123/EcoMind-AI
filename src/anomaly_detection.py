import pandas as pd
import numpy as np

class AnomalyDetector:
    def __init__(self, n_std: float = 3.0):
        self.n_std = n_std
        self.residual_std = None

    def fit(self, residuals: pd.Series):
        """
        Fits the anomaly detector by calculating the historical residual standard deviation.
        """
        self.residual_std = residuals.std()
        print(f"Anomaly Detector fitted. Residual Std: {self.residual_std:.2f} MW")

    def detect_single(self, actual_mw: float, predicted_mw: float) -> dict:
        """
        Detects if a single reading is an anomaly based on prediction-interval thresholding.
        """
        if self.residual_std is None:
            raise ValueError("Detector must be fitted with residuals first.")

        lower_bound = predicted_mw - (self.n_std * self.residual_std)
        upper_bound = predicted_mw + (self.n_std * self.residual_std)

        is_anomaly = actual_mw < lower_bound or actual_mw > upper_bound
        deviation_mw = actual_mw - predicted_mw
        deviation_pct = (deviation_mw / predicted_mw) * 100

        return {
            "is_anomaly": bool(is_anomaly),
            "actual_mw": float(actual_mw),
            "predicted_mw": float(predicted_mw),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "deviation_mw": float(deviation_mw),
            "deviation_pct": float(deviation_pct)
        }

    def flag_dataset(self, y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
        """
        Flags anomalies across an entire dataset.
        Returns a DataFrame with the actual, predicted, bounds, and anomaly flags.
        """
        if self.residual_std is None:
            raise ValueError("Detector must be fitted with residuals first.")

        df = pd.DataFrame({'Actual': y_true, 'Predicted': y_pred})
        df['Lower_Bound'] = df['Predicted'] - (self.n_std * self.residual_std)
        df['Upper_Bound'] = df['Predicted'] + (self.n_std * self.residual_std)
        
        df['Is_Anomaly'] = (df['Actual'] < df['Lower_Bound']) | (df['Actual'] > df['Upper_Bound'])
        df['Deviation_Pct'] = ((df['Actual'] - df['Predicted']) / df['Predicted']) * 100
        
        return df

if __name__ == "__main__":
    import os
    import joblib
    from src.data_pipeline import load_processed_data, chronological_train_test_split, apply_scaler
    from src.models.xgboost_model import XGBoostModel
    
    # Quick test
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'features.csv')
    df = load_processed_data(data_path)
    X_train, X_test, y_train, y_test = chronological_train_test_split(df)
    
    scaler = joblib.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl'))
    X_train_s = apply_scaler(scaler, X_train)
    X_test_s = apply_scaler(scaler, X_test)
    
    model = XGBoostModel()
    model.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'tuned_xgboost.pkl'))
    
    # We fit the anomaly detector on the TRAIN set residuals so it learns normal error bounds
    train_preds = model.predict(X_train_s)
    train_residuals = y_train - train_preds
    
    detector = AnomalyDetector(n_std=3.0)
    detector.fit(train_residuals)
    
    test_preds = model.predict(X_test_s)
    anomaly_df = detector.flag_dataset(y_test, test_preds)
    
    total = len(anomaly_df)
    anomalies = anomaly_df['Is_Anomaly'].sum()
    print(f"\nTested on {total} records.")
    print(f"Detected {anomalies} anomalies ({(anomalies/total)*100:.2f}% of test set).")
    
    # Show top 5 largest anomalies
    print("\nTop 5 Largest Anomalies:")
    print(anomaly_df[anomaly_df['Is_Anomaly']].sort_values(by='Deviation_Pct', key=abs, ascending=False).head(5))
