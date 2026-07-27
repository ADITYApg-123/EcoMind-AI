import streamlit as st
import pandas as pd
import requests
import os

st.set_page_config(page_title="EcoMind Energy", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

# --- Custom CSS for Premium Dark Mode Look ---
st.markdown("""
<style>
    .reportview-container {
        background: #0E1117;
    }
    .main .block-container {
        padding-top: 2rem;
    }
    h1, h2, h3 {
        color: #00FFAA;
    }
    .metric-card {
        background-color: #1E2127;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #00FFAA;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .anomaly-card {
        background-color: #2A1616;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #FF4B4B;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.title("⚡ EcoMind AI: Energy Demand & Anomaly Forecasting")
st.markdown("Real-time monitoring dashboard powered by XGBoost, Optuna, and Google Gemini.")

# --- Sidebar ---
st.sidebar.header("API Configuration")
default_api_url = os.getenv("API_URL", "http://127.0.0.1:8000/predict")
api_url = st.sidebar.text_input("FastAPI Endpoint", default_api_url)

st.sidebar.header("Simulate Data Stream")
st.sidebar.markdown("Select a historical timestamp to simulate a live data feed from the grid.")

# Load a snippet of test data for simulation
@st.cache_data
def load_sample_data():
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'processed', 'features.csv')
    if not os.path.exists(data_path):
        return None
    
    # Just load the last 2000 rows (mostly 2018 data)
    df = pd.read_csv(data_path, index_col='Datetime', parse_dates=True)
    return df.tail(2000)

df_sample = load_sample_data()

if df_sample is not None:
    available_dates = df_sample.index.strftime('%Y-%m-%d %H:%M:%S').tolist()
    # Pick a default index that we know is an anomaly for a cool demo (2018-02-17 14:00:00)
    default_idx = 0
    demo_anomaly = "2018-02-17 14:00:00"
    if demo_anomaly in available_dates:
        default_idx = available_dates.index(demo_anomaly)
        
    selected_date_str = st.sidebar.selectbox("Select Timestamp", available_dates, index=default_idx)
    
    if st.sidebar.button("Send Data to API", type="primary"):
        with st.spinner("Connecting to EcoMind API..."):
            
            # Extract features for the selected timestamp
            row = df_sample.loc[selected_date_str]
            actual_mw = float(row['PJME_MW'])
            
            features_dict = row.drop('PJME_MW').to_dict()
            
            payload = {
                "timestamp": selected_date_str,
                "features": features_dict,
                "actual_mw": actual_mw
            }
            
            try:
                response = requests.post(api_url, json=payload, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # --- Layout ---
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4 style="margin:0; color:#ccc;">Actual Demand</h4>
                            <h2 style="margin:0;">{actual_mw:,.1f} MW</h2>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    with col2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4 style="margin:0; color:#ccc;">Predicted Demand</h4>
                            <h2 style="margin:0; color:#00FFAA;">{data['predicted_mw']:,.1f} MW</h2>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    with col3:
                        dev = data.get('anomaly_analysis', {}).get('deviation_pct', 0)
                        color = "#FF4B4B" if abs(dev) > 5 else "#00FFAA"
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4 style="margin:0; color:#ccc;">Deviation</h4>
                            <h2 style="margin:0; color:{color};">{dev:+.1f}%</h2>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    st.write("---")
                    
                    # --- Anomaly Section ---
                    is_anomaly = data.get('anomaly_analysis', {}).get('is_anomaly', False)
                    
                    if is_anomaly:
                        st.error("🚨 CRITICAL ANOMALY DETECTED IN GRID")
                        
                        lower = data['anomaly_analysis']['lower_bound']
                        upper = data['anomaly_analysis']['upper_bound']
                        
                        st.markdown(f"""
                        <div class="anomaly-card">
                            <h3 style="margin-top:0; color:#FF4B4B;">System Diagnostic Report</h3>
                            <p>Reading of <b>{actual_mw:,.1f} MW</b> breached the safe prediction interval of [{lower:,.1f}, {upper:,.1f}] MW.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        llm = data.get('llm_diagnostic', {})
                        if llm:
                            st.subheader("🤖 Gemini AI Root Cause Analysis")
                            st.write(f"**Likely Root Cause:** {llm.get('root_cause', 'N/A')}")
                            st.write(f"**AI Confidence Level:** {llm.get('confidence', 'N/A')}")
                            st.info(f"**Recommended Action:** {llm.get('recommended_action', 'N/A')}")
                            
                    else:
                        st.success("✅ Grid operations normal. No anomalies detected in current window.")
                        
                else:
                    st.error(f"API Error {response.status_code}: {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Could not connect to FastAPI backend. Please ensure you are running `uvicorn api.main:app --reload` in a separate terminal.")
else:
    st.warning("Data not found. Please run the feature engineering pipeline first.")
