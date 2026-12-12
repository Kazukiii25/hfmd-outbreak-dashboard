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

# Member 3 (EDA) 1.5*IQR Upper Thresholds
EDA_THRESHOLDS = {
    "borneo": {"q1": 74, "q3": 287, "iqr": 213, "upper": 607},
    "central": {"q1": 68, "q3": 348, "iqr": 280, "upper": 768},
    "east_coast": {"q1": 9, "q3": 45, "iqr": 36, "upper": 99},
    "northern": {"q1": 26, "q3": 84, "iqr": 58, "upper": 171},
    "southern": {"q1": 27, "q3": 108, "iqr": 81, "upper": 230},
}

# Member 4 (Predictive ML) Summary Table (2018-2019 Holdout Set, n=520)
ML_METRICS = pd.DataFrame(
    [
        {
            "Model": "Gradient Boosting (Recommended)",
            "5-Fold CV AUC": 0.9081,
            "Test ROC-AUC": 0.9444,
            "Precision": 0.9520,
            "Recall": 0.9061,
            "F1-Score": 0.9285,
            "Accuracy": 0.8942,
        },
        {
            "Model": "Logistic Regression",
            "5-Fold CV AUC": 0.9062,
            "Test ROC-AUC": 0.9539,
            "Precision": 0.9587,
            "Recall": 0.8832,
            "F1-Score": 0.9194,
            "Accuracy": 0.8827,
        },
        {
            "Model": "Random Forest",
            "5-Fold CV AUC": 0.8836,
            "Test ROC-AUC": 0.9305,
            "Precision": 0.9520,
            "Recall": 0.9061,
            "F1-Score": 0.9285,
            "Accuracy": 0.8942,
        },
    ]
)

# Gradient Boosting Confusion Matrix (TN=108, FP=18, FN=37, TP=357)
GB_CM = np.array([[108, 18], [37, 357]])

# Member 4 Prescriptive Tier Calibration (2018-2019 Test)
PRESCRIPTIVE_TIERS = pd.DataFrame(
    [
        {"Tier": "Normal (P < 0.40)", "Test Weeks": 136, "Share %": 26.2, "Empirical Outbreak %": 22.1, "Avg Cases": 140.3},
        {"Tier": "Advisory (0.40 <= P < 0.70)", "Test Weeks": 24, "Share %": 4.6, "Empirical Outbreak %": 70.8, "Avg Cases": 142.2},
        {"Tier": "Outbreak Alert (P >= 0.70)", "Test Weeks": 360, "Share %": 69.2, "Empirical Outbreak %": 96.4, "Avg Cases": 294.5},
    ]
)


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

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active Region", reg_title)
k2.metric("Latest Weekly Cases", f"{latest_cases:,}", f"Week: {latest_week}")
k3.metric("Historical Median", f"{baseline_val:.1f}")
k4.metric("1.5xIQR Threshold", f"{warning_line:.0f}")
k5.metric("Outbreak Risk Index", f"{risk_pct:.1f}%")

tab1, tab2 = st.tabs(["1. Early Warning & Surveillance", "2. Diagnostic & ML Evaluation"])

with tab1:
    up_left, up_mid, up_right = st.columns([1.4, 1.0, 1.2])

    with up_left:
        st.markdown('<div class="panel-card"><strong>Regional Outbreak Surveillance Heat Map</strong></div>', unsafe_allow_html=True)
        
        # Map controls
        map_col1, map_col2 = st.columns([1, 1])
        with map_col1:
            map_type = st.radio("Map Display Mode", ["Satellite Heatmap", "Station Points"], horizontal=True, label_visibility="collapsed")
        with map_col2:
            heat_radius = st.slider("Heat Intensity Radius", 20, 70, 45, 5)

        if not locs_df.empty:
            # Merge latest cases with station coordinates
            latest_by_reg = (
                window_df.sort_values("week_start")
                .groupby("region", as_index=False)
                .last()[["region", "hfmd_cases", "temperature_mean_c", "rainfall_mm"]]
            )
            map_df = locs_df.merge(latest_by_reg, on="region", how="left")
            map_df["Cases"] = map_df["hfmd_cases"].fillna(0)
            map_df["Location Label"] = map_df["region"].str.replace("_", " ").str.title()
            
            # Map center and zoom settings based on selected region
            region_centers = {
                "southern": {"lat": 2.2, "lon": 102.5, "zoom": 7.5},      # Centers around Negeri Sembilan, Melaka, Johor
                "central": {"lat": 3.15, "lon": 101.65, "zoom": 8.5},     # Centers around KL / Selangor
                "northern": {"lat": 5.5, "lon": 100.8, "zoom": 7.5},      # Northern Peninsular
                "east_coast": {"lat": 4.8, "lon": 102.8, "zoom": 7.0},    # East Coast Peninsular
                "borneo": {"lat": 3.8, "lon": 113.8, "zoom": 6.2},        # Sarawak & Sabah
                "all_malaysia": {"lat": 4.3, "lon": 108.8, "zoom": 5.2},  # Full Malaysia view
            }
            c_info = region_centers.get(active_reg, region_centers["all_malaysia"])

            if map_type == "Satellite Heatmap":
                # Glowing density heat map using Esri Satellite imagery
                fig_map = px.density_mapbox(
                    map_df,
                    lat="latitude",
                    lon="longitude",
                    z="Cases",
                    radius=heat_radius,
                    center=dict(lat=c_info["lat"], lon=c_info["lon"]),
                    zoom=c_info["zoom"],
                    color_continuous_scale="YlOrRd",
                    hover_name="Location Label",
                    hover_data=["temperature_mean_c", "rainfall_mm", "Cases"],
                    template=PLOTLY_TEMPLATE,
                    height=280,
                )
            else:
                # Bubble map
                fig_map = px.scatter_mapbox(
                    map_df,
                    lat="latitude",
                    lon="longitude",
                    color="Cases",
                    size="Cases",
                    hover_name="Location Label",
                    hover_data=["temperature_mean_c", "rainfall_mm", "Cases"],
                    color_continuous_scale="YlOrRd",
                    size_max=22,
                    center=dict(lat=c_info["lat"], lon=c_info["lon"]),
                    zoom=c_info["zoom"],
                    template=PLOTLY_TEMPLATE,
                    height=280,
                )

            # Load Satellite Imagery via Esri World Imagery
            fig_map.update_layout(
                mapbox_style="white-bg",
                mapbox_layers=[
                    {
                        "below": "traces",
                        "sourcetype": "raster",
                        "source": [
                            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                        ],
                    }
                ],
                coloraxis_colorbar=dict(
                    title="Cases",
                    thickness=12,
                    len=0.7,
                    yanchor="middle",
                    y=0.5,
                ),
                margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info("Upload weather_location_reference.csv to enable the station satellite heat map.")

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
                        {"range": [40, 70], "color": "#78350f"},
                        {"range": [70, 100], "color": "#7f1d1d"},
                    ],
                    "threshold": {
                        "line": {"color": "#f8fafc", "width": 3},
                        "thickness": 0.8,
                        "value": 70,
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
        st.markdown('<div class="panel-card"><strong>Prescriptive Decision Support (Member 4 Rules)</strong></div>', unsafe_allow_html=True)
        if risk_pct >= 70:
            st.markdown(
                """
                <div class="alert-crit">
                    <strong>TIER 3: OUTBREAK ALERT (Risk >= 70%)</strong><br>
                    • Escalate red alert to state epidemiologists & MOH dashboard.<br>
                    • Deploy mobile health inspection teams.<br>
                    • Enforce 10-day quarantine/closure of affected preschools (Act 342).
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif risk_pct >= 40:
            st.markdown(
                """
                <div class="alert-mod">
                    <strong>TIER 2: ADVISORY (40% <= Risk < 70%)</strong><br>
                    • Trigger SMS/email advisory to childcare (TASKA/TADIKA) operators.<br>
                    • Mandate daily morning temperature & hand/mouth screening.<br>
                    • Audit chlorine disinfectant stock.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="alert-low">
                    <strong>TIER 1: NORMAL (Risk < 40%)</strong><br>
                    • Automated weekly notification to District Health Offices.<br>
                    • Maintain baseline hygiene reminders at nurseries & preschools.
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
                    name=f"Threshold ({warning_line:.0f})",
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
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Model", "Gradient Boosting", "CV AUC: 0.9081")
    m2.metric("Test ROC-AUC", "0.9444", "LogReg AUC: 0.9539")
    m3.metric("Precision / Recall", "95.20% / 90.61%", "F1-Score: 0.9285")
    m4.metric("Holdout Accuracy", "89.42%", "357 TP / 37 FN")

    st.markdown('<div class="panel-card"><strong>Supervised Model Comparison (2018–2019 Holdout, n=520)</strong></div>', unsafe_allow_html=True)
    st.dataframe(ML_METRICS, use_container_width=True, hide_index=True)

    c_left, c_right = st.columns([1.0, 1.4])
    with c_left:
        st.markdown('<div class="panel-card"><strong>Gradient Boosting Confusion Matrix</strong></div>', unsafe_allow_html=True)
        fig_cm = px.imshow(
            GB_CM,
            x=["Pred: Normal", "Pred: Outbreak"],
            y=["Actual: Normal", "Actual: Outbreak"],
            text_auto=True,
            color_continuous_scale="Blues",
            template=PLOTLY_TEMPLATE,
            height=290,
        )
        fig_cm.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_cm, use_container_width=True)

    with c_right:
        st.markdown('<div class="panel-card"><strong>Prescriptive Tier Calibration (2018–2019 Test)</strong></div>', unsafe_allow_html=True)
        st.dataframe(PRESCRIPTIVE_TIERS, use_container_width=True, hide_index=True)
        fig_tier = px.bar(
            PRESCRIPTIVE_TIERS,
            x="Tier",
            y="Empirical Outbreak %",
            text="Empirical Outbreak %",
            color="Tier",
            color_discrete_sequence=["#10b981", "#f59e0b", "#ef4444"],
            template=PLOTLY_TEMPLATE,
            height=205,
        )
        fig_tier.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_tier.update_layout(showlegend=False, yaxis_range=[0, 115], margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_tier, use_container_width=True)
