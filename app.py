import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="HFMD Outbreak Risk Dashboard", layout="wide")
st.title("HFMD Outbreak Prediction & Early Warning (Malaysia)")

df = pd.read_csv("hfmd_master_unscaled.csv")
df["week_start"] = pd.to_datetime(df["week_start"])

regions = sorted(df["region"].unique())
selected_region = st.sidebar.selectbox("Select Region", regions)

min_date = df["week_start"].min().date()
max_date = df["week_start"].max().date()
date_range = st.sidebar.date_input(
    "Select Week Start Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_dt, end_dt = pd.to_datetime(min_date), pd.to_datetime(max_date)

filtered = df[
    (df["region"] == selected_region)
    & (df["week_start"] >= start_dt)
    & (df["week_start"] <= end_dt)
].sort_values("week_start")

baseline_cases = filtered["hfmd_cases"].mean() if not filtered.empty else 0.0
warning_threshold = baseline_cases * 1.5
latest_cases = int(filtered["hfmd_cases"].iloc[-1]) if not filtered.empty else 0
risk_pct = min(100.0, (latest_cases / warning_threshold) * 100) if warning_threshold > 0 else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Region", selected_region.replace("_", " ").title())
c2.metric("Latest Weekly Cases", f"{latest_cases:,}")
c3.metric("Period Baseline (Mean)", f"{baseline_cases:.1f}")
c4.metric("Estimated Risk Score", f"{risk_pct:.1f}%")

left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("Longitudinal HFMD Cases vs. Warning Threshold")
    fig = px.line(
        filtered,
        x="week_start",
        y="hfmd_cases",
        labels={"week_start": "Week Start", "hfmd_cases": "Weekly HFMD Cases"},
    )
    fig.add_hline(
        y=warning_threshold,
        line_dash="dash",
        line_color="red",
        annotation_text="Warning Threshold",
    )
    st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.subheader("Early Warning Risk Gauge")
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_pct,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "steps": [
                    {"range": [0, 40], "color": "#2ecc71"},
                    {"range": [40, 75], "color": "#f39c12"},
                    {"range": [75, 100], "color": "#e74c3c"},
                ],
            },
        )
    )
    st.plotly_chart(gauge, use_container_width=True)

    st.subheader("Prescriptive Alert")
    if risk_pct >= 75:
        st.error("Critical Alert: Increase surveillance, notify preschools/clinics, and prepare surge response.")
    elif risk_pct >= 40:
        st.warning("Moderate Alert: Monitor upcoming climate lags and reinforce hygiene advisories.")
    else:
        st.success("Normal: Routine weekly monitoring in place.")
