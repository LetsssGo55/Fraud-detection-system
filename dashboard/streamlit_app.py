# dashboard/streamlit_app.py
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Fraud Detection Live Monitor", layout="wide")
st.title("🛡️ Credit Card Fraud Detection – Live Dashboard")

# Sidebar
risk_threshold = st.sidebar.slider("Backlog Risk Threshold", 0, 100, 40)
st.sidebar.metric("Current Threshold", risk_threshold)

st.header("⏳ Pending Backlog Queue (Held Transactions)")

@st.cache_data(ttl=5)   # cache for 5 seconds
def fetch_queue():
    try:
        resp = requests.get(f"{API_URL}/queue", timeout=3)
        if resp.status_code == 200:
            return resp.json()
        else:
            return None
    except Exception:
        return None

data = fetch_queue()

if data is None:
    st.error("❌ Cannot connect to the API. Make sure it's running on http://127.0.0.1:8000")
elif not data:
    st.success("✅ No transactions currently held.")
else:
    # Convert to DataFrame for display
    df = pd.DataFrame.from_dict(data, orient='index')
    # Select important columns
    display_cols = ['cardholder_id', 'Amount', 'category', 'merchant_lat', 'merchant_lon']
    available = [c for c in display_cols if c in df.columns]
    st.table(df[available])

if st.button("🔄 Refresh Queue"):
    st.cache_data.clear()
    st.rerun()