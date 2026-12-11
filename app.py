import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="HFMD Outbreak Intelligence | Malaysia",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark theme & card styling inspired by the reference dashboard
st.markdown(
    """
    <style>
        .stApp {
            background-color: #121417;
            color: #f1f5f9;
        }
        div[data-testid="stMetric"] {
            background-color: #1c2026;
            border: 1px solid #2d333b;
            padding: 12px 16px;
            border-radius: 8px;
        }
        .panel-card {
            background-color: #1c2026;
            border: 1px solid #2d333b;
            border-radius: 8px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .alert-crit {
            background-color: #3b1619;
            border-left: 5px solid #ef4444;
            padding: 12px;
            border-radius: 6px;
            color: #fecaca;
        }
        .alert-mod {
            background-color: #3a2910;
            border-left: 5px solid #f59e0b;
            padding: 12px;
            border-radius: 6px;
            color: #fde68a;
        }
        .alert-low {
            background-color: #112d21;
            border-left: 5px solid #10b981;
            padding: 12px;
            border-radius: 6px;
            color: #a7f3d0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_TEMPLATE = "plotly_dark"


@st.cache_data
def load_data():
    master = pd.read_csv("hfmd_master_unscaled.csv")
    master["week_start"] = pd.to_datetime(master["week_start"])
    try:
        locs = pd.read_csv("weather_location_reference.csv")
    except FileNotFoundError:
        locs = pd.DataFrame()
    return master, locs


df, locs_df = load_data()

# Session state for quick region buttons
if "selected_region" not in st.session_state:
    st.session_state.selected_region = "southern"

st.markdown("## HFMD Outbreak Prediction & Early Warning Dashboard (Malaysia)")
st.caption("SDG 3 — Good Health & Well-Being | Weekly Regional Surveillance & Climate Context (2009–2019)")

# Top row: Quick region selector buttons + Date range filter
region_order = ["southern", "central", "northern", "east_coast", "borneo", "all_malaysia"]
btn_cols = st.columns(len(region_order))
for idx, reg in enumerate(region_order):
    label = "All Malaysia" if reg == "all_malaysia" else reg.replace("_", " ").title()
    is_active = st.session_state.selected_region == reg
    if btn_cols[idx].button(
        label,
        key=f"btn_{reg}",
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        st.session_state.selected_region = reg
        st.rerun()

min_d, max_d = df["week_start"].min().date(), df["week_start"].max().date()
f_col1, f_col2, f_col3 = st.columns([2, 1, 1])
with f_col1:
    date_range = st.slider(
        "Week Start Date Window",
        min_value=min_d,
        max_value=max_d,
        value=(min_d, max_d),
    )
with f_col2:
    threshold_mult = st.slider("Alert Threshold Multiplier (× Baseline)", 1.1, 2.5, 1.5, 0.1)
with f_col3:
    chart_mode = st.selectbox("Trend View", ["Bars + Threshold Line", "Cases vs. Rolling Avg"])

start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
window_df = df[(df["week_start"] >= start_dt) & (df["week_start"] <= end_dt)].copy()

active_reg = st.session_state.selected_region
if active_reg == "all_malaysia":
    reg_df = (
        window_df.groupby("week_start", as_index=False)
        .agg(
            hfmd_cases=("hfmd_cases", "sum"),
            temperature_mean_c=("temperature_mean_c", "mean"),
            rainfall_mm=("rainfall_mm", "mean"),
            humidity_mean_pct=("humidity_mean_pct", "mean"),
        )
        .sort_values("week_start")
    )
    reg_title = "All Malaysia (5 Regions)"
else:
    reg_df = window_df[window_df["region"] == active_reg].sort_values("week_start")
    reg_title = active_reg.replace("_", " ").title()

baseline_val = float(reg_df["hfmd_cases"].median()) if not reg_df.empty else 0.0
warning_line = baseline_val * threshold_mult
latest_cases = int(reg_df["hfmd_cases"].iloc[-1]) if not reg_df.empty else 0
latest_week = reg_df["week_start"].iloc[-1].strftime("%Y-%m-%d") if not reg_df.empty else "-"
risk_pct = float(np.clip((latest_cases / warning_line) * 100.0, 0.0, 100.0)) if warning_line > 0 else 0.0

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Selected Region", reg_title)
k2.metric("Latest Weekly Cases", f"{latest_cases:,}", f"Week: {latest_week}")
k3.metric("Baseline (Median)", f"{baseline_val:.1f}")
k4.metric("Warning Limit", f"{warning_line:.1f}")
k5.metric("Outbreak Risk Index", f"{risk_pct:.1f}%")

# Upper Row: Spatial Station Map + Risk Gauge & Prescriptive Alert
up_left, up_mid, up_right = st.columns([1.4, 1.0, 1.2])

with up_left:
    st.markdown('<div class="panel-card"><strong>Regional Surveillance & Weather Stations</strong></div>', unsafe_allow_html=True)
    if not locs_df.empty:
        latest_by_reg = (
            window_df.sort_values("week_start")
            .groupby("region", as_index=False)
            .last()[["region", "hfmd_cases", "temperature_mean_c", "rainfall_mm"]]
        )
        map_df = locs_df.merge(latest_by_reg, on="region", how="left")
        map_df["is_selected"] = np.where(map_df["region"] == active_reg, "Selected", "Other")
        fig_map = px.scatter_geo(
            map_df,
            lat="latitude",
            lon="longitude",
            color="hfmd_cases",
            size="hfmd_cases",
            hover_name="region",
            hover_data=["location_id", "temperature_mean_c", "rainfall_mm"],
            color_continuous_scale="YlOrRd",
            size_max=22,
            template=PLOTLY_TEMPLATE,
            height=300,
        )
        fig_map.update_geos(
            scope="asia",
            center={"lat": 4.2, "lon": 108.5},
            projection_scale=4.2,
            showland=True,
            landcolor="#252b33",
            showocean=True,
            oceancolor="#13171d",
            showcountries=True,
            countrycolor="#475569",
        )
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("Add weather_location_reference.csv to display station coordinates.")

with up_mid:
    st.markdown('<div class="panel-card"><strong>Early Warning Risk Gauge</strong></div>', unsafe_allow_html=True)
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_pct,
            number={"suffix": "%", "font": {"size": 28}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#38bdf8"},
                "bgcolor": "#121417",
                "steps": [
                    {"range": [0, 40], "color": "#14532d"},
                    {"range": [40, 75], "color": "#78350f"},
                    {"range": [75, 100], "color": "#7f1d1d"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 3},
                    "thickness": 0.8,
                    "value": 75,
                },
            },
        )
    )
    fig_gauge.update_layout(
        template=PLOTLY_TEMPLATE,
        height=230,
        margin=dict(l=15, r=15, t=20, b=10),
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with up_right:
    st.markdown('<div class="panel-card"><strong>Prescriptive Decision Support</strong></div>', unsafe_allow_html=True)
    if risk_pct >= 75:
        st.markdown(
            """
            <div class="alert-crit">
                <strong>CRITICAL ALERT — High Outbreak Risk</strong><br>
                • Issue immediate advisory to preschools, nurseries, and clinics.<br>
                • Conduct symptom screening & hand-hygiene audits.<br>
                • Prepare pediatric/outpatient surge capacity.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif risk_pct >= 40:
        st.markdown(
            """
            <div class="alert-mod">
                <strong>MODERATE ALERT — Elevated Watch</strong><br>
                • Monitor 2-week rainfall, temperature & humidity shifts.<br>
                • Remind parents and childcare centers on isolation rules.<br>
                • Increase weekly reporting checks across high-density areas.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="alert-low">
                <strong>NORMAL — Routine Surveillance</strong><br>
                • Weekly HFMD counts are within baseline range.<br>
                • Maintain standard hygiene awareness and routine tracking.
            </div>
            """,
            unsafe_allow_html=True,
        )

# Lower Row: Longitudinal Fever/Case Chart + Regional Donut Share Chart
low_left, low_right = st.columns([2.0, 1.0])

with low_left:
    st.markdown(f'<div class="panel-card"><strong>Weekly HFMD Cases & Threshold — {reg_title}</strong></div>', unsafe_allow_html=True)
    fig_trend = go.Figure()
    if chart_mode == "Bars + Threshold Line":
        fig_trend.add_trace(
            go.Bar(
                x=reg_df["week_start"],
                y=reg_df["hfmd_cases"],
                name="Weekly HFMD Cases",
                marker_color="#3b82f6",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=reg_df["week_start"],
                y=[warning_line] * len(reg_df),
                name="Warning Threshold",
                mode="lines",
                line=dict(color="#f59e0b", width=2.5, dash="dash"),
            )
        )
    else:
        rolling_avg = reg_df["hfmd_cases"].rolling(4, min_periods=1).mean()
        fig_trend.add_trace(
            go.Scatter(
                x=reg_df["week_start"],
                y=reg_df["hfmd_cases"],
                name="Weekly HFMD Cases",
                mode="lines",
                line=dict(color="#38bdf8", width=2),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=reg_df["week_start"],
                y=rolling_avg,
                name="4-Week Rolling Avg",
                mode="lines",
                line=dict(color="#fbbf24", width=2.5),
            )
        )
    fig_trend.update_layout(
        template=PLOTLY_TEMPLATE,
        height=310,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title="Week Start",
        yaxis_title="HFMD Cases",
    )
    st.plotly_chart(fig_trend, use_container_width=True)

with low_right:
    st.markdown('<div class="panel-card"><strong>Case Share by Region (Selected Window)</strong></div>', unsafe_allow_html=True)
    donut_df = window_df.groupby("region", as_index=False)["hfmd_cases"].sum()
    donut_df["region_label"] = donut_df["region"].str.replace("_", " ").str.title()
    fig_donut = px.pie(
        donut_df,
        names="region_label",
        values="hfmd_cases",
        hole=0.55,
        template=PLOTLY_TEMPLATE,
        height=310,
        color_discrete_sequence=["#3b82f6", "#f59e0b", "#10b981", "#ef4444", "#a855f7"],
    )
    fig_donut.update_traces(textposition="outside", textinfo="percent+label")
    fig_donut.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_donut, use_container_width=True)
