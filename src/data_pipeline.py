import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

def load_raw_data(path: str) -> pd.DataFrame:
    """
    Loads raw CSV, sets Datetime index, removes duplicates, and handles missing values.
    """
    df = pd.read_csv(path, parse_dates=['Datetime'], index_col='Datetime')
    
    # Sort chronologically
    df = df.sort_index()
    
    # Remove duplicate indices (keep first)
    df = df[~df.index.duplicated(keep='first')]
    
    # Handle missing values (forward fill)
    df = df.ffill()
    
    return df

def load_processed_data(path: str) -> pd.DataFrame:
    """
    Loads the feature-engineered CSV.
    """
    df = pd.read_csv(path, parse_dates=['Datetime'], index_col='Datetime')
    return df

def chronological_train_test_split(df: pd.DataFrame, test_ratio: float = 0.2, target_col: str = 'PJME_MW'):
    """
    Strict temporal split with zero future leakage.
    Returns X_train, X_test, y_train, y_test
    """
    df = df.sort_index()
    
    split_idx = int(len(df) * (1 - test_ratio))
    
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    return X_train, X_test, y_train, y_test

def fit_scaler(X_train: pd.DataFrame, save_path: str = None) -> StandardScaler:
    """
    Fits scaler on training data ONLY to prevent data leakage.
    Optionally saves the fitted scaler.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(scaler, save_path)
        
    return scaler

def apply_scaler(scaler: StandardScaler, X: pd.DataFrame) -> pd.DataFrame:
    """
    Applies the pre-fitted scaler and returns a DataFrame with original index/columns.
    """
    X_scaled = scaler.transform(X)
    return pd.DataFrame(X_scaled, index=X.index, columns=X.columns)
