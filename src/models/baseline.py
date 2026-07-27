import joblib
from sklearn.linear_model import LinearRegression
import pandas as pd

class LinearRegressionModel:
    def __init__(self):
        self.model = LinearRegression()

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        preds = self.model.predict(X_test)
        return pd.Series(preds, index=X_test.index, name='PJME_MW_pred')
    
    def save(self, path: str):
        joblib.dump(self.model, path)
    
    def load(self, path: str):
        self.model = joblib.load(path)
