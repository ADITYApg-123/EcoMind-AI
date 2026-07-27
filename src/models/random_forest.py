import joblib
from sklearn.ensemble import RandomForestRegressor
import pandas as pd

class RandomForestModel:
    def __init__(self, n_estimators=200, max_depth=15, n_jobs=-1, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=n_jobs,
            random_state=random_state
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        preds = self.model.predict(X_test)
        return pd.Series(preds, index=X_test.index, name='PJME_MW_pred')

    def save(self, path: str):
        joblib.dump(self.model, path)
    
    def load(self, path: str):
        self.model = joblib.load(path)
