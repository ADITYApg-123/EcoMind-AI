import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def compute_metrics(y_true, y_pred):
    """Computes standard regression metrics."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return {'rmse': rmse, 'mae': mae, 'mape': mape, 'r2': r2}

def segmented_error_analysis(X_test: pd.DataFrame, y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    """
    Performs segmented error analysis based on test set features.
    X_test must contain the raw/original features (not scaled) to interpret segments correctly, 
    or we can recreate the segments from the DatetimeIndex.
    """
    df = pd.DataFrame({'Actual': y_true, 'Predicted': y_pred}, index=y_true.index)
    df['Error'] = df['Predicted'] - df['Actual']
    df['AbsError'] = df['Error'].abs()
    
    # Re-extract temporal info from index for segmentation
    df['Hour'] = df.index.hour
    df['Month'] = df.index.month
    df['DayOfWeek'] = df.index.dayofweek
    
    # 1. Peak vs Off-Peak (Peak = 8AM to 8PM)
    df['Is_Peak'] = df['Hour'].apply(lambda x: 'Peak' if 8 <= x <= 20 else 'Off-Peak')
    
    # 2. Weekday vs Weekend
    df['Is_Weekend'] = df['DayOfWeek'].apply(lambda x: 'Weekend' if x >= 5 else 'Weekday')
    
    # 3. Seasons
    def get_season(m):
        if m in [12, 1, 2]: return 'Winter'
        if m in [3, 4, 5]: return 'Spring'
        if m in [6, 7, 8]: return 'Summer'
        return 'Fall'
    df['Season'] = df['Month'].apply(get_season)
    
    segments = []
    
    # Compute metrics for each segment category
    for category in ['Is_Peak', 'Is_Weekend', 'Season']:
        grouped = df.groupby(category).apply(
            lambda x: pd.Series({
                'Count': len(x),
                'RMSE': np.sqrt(mean_squared_error(x['Actual'], x['Predicted'])),
                'MAE': mean_absolute_error(x['Actual'], x['Predicted']),
                'MAPE': np.mean(np.abs((x['Actual'] - x['Predicted']) / x['Actual'])) * 100
            })
        ).reset_index()
        grouped.rename(columns={category: 'Segment_Value'}, inplace=True)
        grouped.insert(0, 'Segment_Type', category)
        segments.append(grouped)
        
    result_df = pd.concat(segments, ignore_index=True)
    return result_df, df

def plot_residuals(df_errors: pd.DataFrame, save_dir: str = None):
    """
    Generates residual distribution and scatter plots using Plotly.
    """
    # 1. Residual Distribution
    fig_hist = px.histogram(df_errors, x='Error', nbins=100, 
                            title='Residual Distribution (Predicted - Actual)',
                            marginal='box')
    fig_hist.update_layout(template='plotly_dark')
    
    # 2. Residual vs Predicted
    # Sample down if too large for browser rendering
    sample_df = df_errors.sample(n=min(10000, len(df_errors)), random_state=42)
    fig_scatter = px.scatter(sample_df, x='Predicted', y='Error', 
                             title='Residuals vs. Predicted Values',
                             opacity=0.3)
    fig_scatter.add_hline(y=0, line_dash="dash", line_color="red")
    fig_scatter.update_layout(template='plotly_dark')
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig_hist.write_html(os.path.join(save_dir, 'residual_histogram.html'))
        fig_scatter.write_html(os.path.join(save_dir, 'residual_scatter.html'))
        
    return fig_hist, fig_scatter

if __name__ == "__main__":
    from src.data_pipeline import load_processed_data, chronological_train_test_split, apply_scaler
    from src.models.xgboost_model import XGBoostModel
    import joblib
    
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'features.csv')
    df = load_processed_data(data_path)
    X_train, X_test, y_train, y_test = chronological_train_test_split(df)
    
    scaler = joblib.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl'))
    X_test_s = apply_scaler(scaler, X_test)
    
    model = XGBoostModel()
    model.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'tuned_xgboost.pkl'))
    
    preds = model.predict(X_test_s)
    
    print("--- Global Metrics ---")
    metrics = compute_metrics(y_test, preds)
    for k, v in metrics.items():
        print(f"{k.upper()}: {v:.2f}")
        
    print("\n--- Segmented Error Analysis ---")
    seg_df, df_errors = segmented_error_analysis(X_test, y_test, preds)
    print(seg_df.to_string(index=False))
    
    print("\nGenerating residual plots...")
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'artifacts', 'evaluation')
    plot_residuals(df_errors, save_dir)
    print(f"Saved interactive plots to {save_dir}")
