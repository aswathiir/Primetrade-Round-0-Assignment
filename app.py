import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Trader Sentiment Analysis", layout="wide")

st.title("Trader Performance vs Market Sentiment")
st.markdown("Explore how Fear/Greed market sentiment affects trader behavior on Hyperliquid.")

@st.cache_data
def load_data():
    base_dir = Path("outputs/tables")
    if not base_dir.exists():
        return None
    
    perf = pd.read_csv(base_dir / "sentiment_performance_summary.csv")
    beha = pd.read_csv(base_dir / "sentiment_behavior_summary.csv")
    seg = pd.read_csv(base_dir / "segment_sentiment_summary.csv")
    
    return perf, beha, seg

data = load_data()

if data is None:
    st.error("Outputs not found. Please run `python scripts/run_pipeline.py` first.")
else:
    perf, beha, seg = data
    
    st.header("1. Overall Performance by Sentiment")
    st.dataframe(perf, use_container_width=True)
    
    st.header("2. Trading Behavior by Sentiment")
    st.dataframe(beha, use_container_width=True)
    
    st.header("3. Segment Analysis")
    segment_type = st.selectbox("Select Segment Type", seg["segment_type"].unique())
    st.dataframe(seg[seg["segment_type"] == segment_type], use_container_width=True)
    
    st.header("Visualizations")
    col1, col2 = st.columns(2)
    with col1:
        img_path = Path("outputs/charts/daily_pnl_by_sentiment.png")
        if img_path.exists():
            st.image(str(img_path), caption="Daily PnL by Sentiment")
    with col2:
        img_path = Path("outputs/charts/behavior_by_sentiment.png")
        if img_path.exists():
            st.image(str(img_path), caption="Behavior by Sentiment")
    
    img_path = Path("outputs/charts/segment_comparison_by_sentiment.png")
    if img_path.exists():
        st.image(str(img_path), caption="Segment Comparison by Sentiment")
