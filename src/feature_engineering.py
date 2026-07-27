import pandas as pd
import numpy as np
import holidays

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a raw dataframe with a Datetime index and 'PJME_MW' column, 
    returns a feature-rich dataframe with temporal, cyclical, lag, and rolling features.
    """
    df = df.copy()
    
    # Ensure index is DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'Datetime' in df.columns:
            df['Datetime'] = pd.to_datetime(df['Datetime'])
            df.set_index('Datetime', inplace=True)
        else:
            raise ValueError("Dataframe must have a Datetime index or 'Datetime' column.")

    # Sort index to ensure chronological order for lags and rolling windows
    df = df.sort_index()

    # 1. Temporal Features
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month
    df['day_of_year'] = df.index.dayofyear
    df['quarter'] = df.index.quarter
    
    # is_weekend
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # is_holiday (US holidays)
    us_holidays = holidays.US(years=df.index.year.unique().tolist())
    df['is_holiday'] = df.index.map(lambda x: 1 if x in us_holidays else 0)

    # 2. Cyclical Features (sin/cos encoding)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

    # 3. Lag Features
    df['lag_1h'] = df['PJME_MW'].shift(1)
    df['lag_24h'] = df['PJME_MW'].shift(24)
    df['lag_168h'] = df['PJME_MW'].shift(168)

    # 4. Rolling Statistics
    df['rolling_mean_24h'] = df['PJME_MW'].shift(1).rolling(window=24).mean()
    df['rolling_std_24h'] = df['PJME_MW'].shift(1).rolling(window=24).std()
    df['rolling_mean_168h'] = df['PJME_MW'].shift(1).rolling(window=168).mean()
    
    # Drop rows with NaNs introduced by lag/rolling operations (first 168 hours)
    df = df.dropna()

    return df

if __name__ == "__main__":
    import os
    
    # Quick test if run directly
    raw_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'PJME_hourly.csv')
    processed_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'features.csv')
    
    if os.path.exists(raw_path):
        print(f"Loading raw data from {raw_path}...")
        df_raw = pd.read_csv(raw_path, parse_dates=['Datetime'], index_col='Datetime')
        print(f"Raw data shape: {df_raw.shape}")
        
        # Remove duplicates
        df_raw = df_raw[~df_raw.index.duplicated(keep='first')]
        
        # Engineer features
        print("Engineering features...")
        df_features = engineer_features(df_raw)
        print(f"Feature-engineered data shape: {df_features.shape}")
        
        # Save
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        df_features.to_csv(processed_path)
        print(f"Saved processed features to {processed_path}")
    else:
        print(f"Raw data not found at {raw_path}")
