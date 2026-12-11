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

# Dark theme & card styling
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
            padding: 12px 16px;
            margin-bottom: 10px;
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

# Official Member 3 (EDA) Regional Stats & 1.5*IQR Upper Outbreak Thresholds
EDA_THRESHOLDS = {
    "borneo": {"q1": 74, "q3": 287, "iqr": 213, "upper": 607},
    "central": {"q1": 68, "q3": 348, "iqr": 280, "upper": 768},
    "east_coast": {"q1": 9, "q3": 45, "iqr": 36, "upper": 99},
    "northern": {"q1": 26, "q3": 84, "iqr": 58, "upper": 171},
    "southern": {"q1": 27, "q3": 108, "iqr": 81, "upper": 230},
}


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

if "selected_region" not in st.session_state:
    st.session_state.selected_region = "southern"

st.markdown("## HFMD Outbreak Prediction & Early Warning Dashboard (Malaysia)")
st.caption("BIT34503 Data Science | UN SDG 3: Good Health & Well-Being | Group 4")

# Quick Region Buttons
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

# Filters Row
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
    sensitivity = st.slider("Alert Sensitivity Adjustment", 0.7, 1.3, 1.0, 0.05)
with f_col3:
    chart_mode = st.selectbox("Fever Chart View", ["Bars + Threshold Line", "Line + 4-Week Rolling Avg"])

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
    base_upper = sum(v["upper"] for v in EDA_THRESHOLDS.values())
else:
    reg_df = window_df[window_df["region"] == active_reg].sort_values("week_start")
    reg_title = active_reg.replace("_", " ").title()
    base_upper = EDA_THRESHOLDS[active_reg]["upper"]

warning_line = base_upper * sensitivity
baseline_val = float(reg_df["hfmd_cases"].median()) if not reg_df.empty else 0.0
latest_cases = int(reg_df["hfmd_cases"].iloc[-1]) if not reg_df.empty else 0
latest_week = reg_df["week_start"].iloc[-1].strftime("%Y-%m-%d") if not reg_df.empty else "-"
risk_pct = float(np.clip((latest_cases / warning_line) * 100.0, 0.0, 100.0)) if warning_line > 0 else 0.0

# Executive KPI Summary Cards
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active Region", reg_title)
k2.metric("Latest Weekly Cases", f"{latest_cases:,}", f"Week: {latest_week}")
k3.metric("Historical Median", f"{baseline_val:.1f}")
k4.metric("1.5×IQR Threshold", f"{warning_line:.0f}")
k5.metric("Outbreak Risk Score", f"{risk_pct:.1f}%")

tab1, tab2 = st.tabs(["1. Early Warning & Surveillance", "2. Diagnostic & ML Analytics"])

with tab1:
    up_left, up_mid, up_right = st.columns([1.4, 1.0, 1.2])

    with up_left:
        st.markdown('<div class="panel-card"><strong>Regional Weather & Surveillance Map</strong></div>', unsafe_allow_html=True)
        if not locs_df.empty:
            latest_by_reg = (
                window_df.sort_values("week_start")
                .groupby("region", as_index=False)
                .last()[["region", "hfmd_cases", "temperature_mean_c", "rainfall_mm"]]
            )
            map_df = locs_df.merge(latest_by_reg, on="region", how="left")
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
                height=290,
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
            st.info("Upload weather_location_reference.csv to enable the station map.")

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
                    <strong>CRITICAL ALERT — Outbreak Threshold Breached</strong><br>
                    • Issue immediate warning to preschools, nurseries & clinics.<br>
                    • Enforce daily symptom screening & surface disinfection.<br>
                    • Activate pediatric outpatient surge & MOH reporting.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif risk_pct >= 40:
            st.markdown(
                """
                <div class="alert-mod">
                    <strong>MODERATE ALERT — Elevated Surveillance</strong><br>
                    • Track 1–2 week case momentum & temperature/humidity shifts.<br>
                    • Send hygiene & home-isolation reminders to childcare centers.<br>
                    • Audit weekly clinic case submissions in affected districts.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="alert-low">
                    <strong>NORMAL — Within Historical Baseline</strong><br>
                    • Weekly HFMD cases remain safely below 1.5×IQR limit.<br>
                    • Continue routine surveillance & public hygiene awareness.
                </div>
                """,
                unsafe_allow_html=True,
            )

    low_left, low_right = st.columns([2.0, 1.0])
    with low_left:
        st.markdown(f'<div class="panel-card"><strong>Longitudinal Fever Chart — {reg_title}</strong></div>', unsafe_allow_html=True)
        fig_trend = go.Figure()
        if chart_mode == "Bars + Threshold Line":
            fig_trend.add_trace(
                go.Bar(
                    x=reg_df["week_start"],
                    y=reg_df["hfmd_cases"],
                    name="Weekly Cases",
                    marker_color="#3b82f6",
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=reg_df["week_start"],
                    y=[warning_line] * len(reg_df),
                    name=f"Outbreak Threshold ({warning_line:.0f})",
                    mode="lines",
                    line=dict(color="#ef4444", width=2.5, dash="dash"),
                )
            )
        else:
            rolling_avg = reg_df["hfmd_cases"].rolling(4, min_periods=1).mean()
            fig_trend.add_trace(
                go.Scatter(
                    x=reg_df["week_start"],
                    y=reg_df["hfmd_cases"],
                    name="Weekly Cases",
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
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Week Start",
            yaxis_title="HFMD Cases",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with low_right:
        st.markdown('<div class="panel-card"><strong>Regional Case Share (Selected Window)</strong></div>', unsafe_allow_html=True)
        donut_df = window_df.groupby("region", as_index=False)["hfmd_cases"].sum()
        donut_df["region_label"] = donut_df["region"].str.replace("_", " ").str.title()
        fig_donut = px.pie(
            donut_df,
            names="region_label",
            values="hfmd_cases",
            hole=0.55,
            template=PLOTLY_TEMPLATE,
            height=300,
            color_discrete_sequence=["#3b82f6", "#f59e0b", "#10b981", "#ef4444", "#a855f7"],
        )
        fig_donut.update_traces(textposition="outside", textinfo="percent+label")
        fig_donut.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

with tab2:
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown('<div class="panel-card"><strong>Correlation Matrix (Filtered Window)</strong></div>', unsafe_allow_html=True)
        corr_cols = ["hfmd_cases", "temperature_mean_c", "rainfall_mm", "humidity_mean_pct"]
        corr_mat = reg_df[corr_cols].corr().round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            template=PLOTLY_TEMPLATE,
            height=320,
        )
        fig_corr.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_corr, use_container_width=True)

    with d2:
        st.markdown('<div class="panel-card"><strong>Diagnostic OLS Scatter Plot</strong></div>', unsafe_allow_html=True)
        weather_choice = st.selectbox(
            "Select Weather Predictor",
            ["temperature_mean_c", "rainfall_mm", "humidity_mean_pct"],
            key="ols_var",
        )
        fig_ols = px.scatter(
            reg_df,
            x=weather_choice,
            y="hfmd_cases",
            opacity=0.5,
            template=PLOTLY_TEMPLATE,
            height=265,
        )
        if len(reg_df) > 1:
            slope, intercept = np.polyfit(reg_df[weather_choice], reg_df["hfmd_cases"], 1)
            x_vals = np.linspace(reg_df[weather_choice].min(), reg_df[weather_choice].max(), 50)
            fig_ols.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=slope * x_vals + intercept,
                    mode="lines",
                    name="OLS Trend",
                    line=dict(color="#ef4444", width=2.5),
                )
            )
        fig_ols.update_layout(margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig_ols, use_container_width=True)

    with d3:
        st.markdown('<div class="panel-card"><strong>Top Engineered Features (Member 3) & ML Metrics</strong></div>', unsafe_allow_html=True)
        lag_df = pd.DataFrame({
            "Feature": ["cases_lag1", "cases_roll4", "cases_lag2", "cases_lag4", "temp_roll4", "temp_lag1"],
            "Correlation_r": [0.963, 0.956, 0.907, 0.777, 0.104, 0.095],
        }).sort_values("Correlation_r")
        fig_lag = px.bar(
            lag_df,
            x="Correlation_r",
            y="Feature",
            orientation="h",
            text="Correlation_r",
            template=PLOTLY_TEMPLATE,
            height=220,
            color_discrete_sequence=["#38bdf8"],
        )
        fig_lag.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_lag, use_container_width=True)
        st.info("Awaiting Member 4 ML outputs: plug in ROC-AUC, Precision, Recall & Confusion Matrix here.")
