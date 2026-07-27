import joblib
from xgboost import XGBRegressor
import pandas as pd

class XGBoostModel:
    def __init__(self, **kwargs):
        # Default parameters that can be overridden by kwargs during Optuna tuning
        params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1
        }
        params.update(kwargs)
        self.model = XGBRegressor(**params)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        preds = self.model.predict(X_test)
        return pd.Series(preds, index=X_test.index, name='PJME_MW_pred')

    def save(self, path: str):
        joblib.dump(self.model, path)
    
    def load(self, path: str):
        self.model = joblib.load(path)
