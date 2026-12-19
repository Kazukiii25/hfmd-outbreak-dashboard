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

REGION_LABELS = {
    "borneo": "Borneo",
    "central": "Central",
    "east_coast": "East Coast",
    "northern": "Northern",
    "southern": "Southern",
}

EDA_THRESHOLDS = {
    "borneo": {"q1": 74, "q3": 287, "iqr": 213, "upper": 607},
    "central": {"q1": 68, "q3": 348, "iqr": 280, "upper": 768},
    "east_coast": {"q1": 9, "q3": 45, "iqr": 36, "upper": 99},
    "northern": {"q1": 26, "q3": 84, "iqr": 58, "upper": 171},
    "southern": {"q1": 27, "q3": 108, "iqr": 81, "upper": 230},
}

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

GB_CM = np.array([[108, 18], [37, 357]])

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
    master["year"] = master["week_start"].dt.year
    master["region_label"] = master["region"].map(REGION_LABELS).fillna(master["region"])
    try:
        locs = pd.read_csv("weather_location_reference.csv")
        locs["region_label"] = locs["region"].map(REGION_LABELS).fillna(locs["region"])
    except FileNotFoundError:
        locs = pd.DataFrame()
    return master, locs


df, locs_df = load_data()

if "selected_region" not in st.session_state:
    st.session_state.selected_region = "all_malaysia"

min_d, max_d = df["week_start"].min().date(), df["week_start"].max().date()
available_years = sorted(df["year"].unique().tolist())

if "date_window" not in st.session_state:
    st.session_state.date_window = (min_d, max_d)
if "last_year_choice" not in st.session_state:
    st.session_state.last_year_choice = "All Years"

st.markdown("## HFMD Outbreak Prediction & Early Warning Dashboard (Malaysia)")
st.caption("BIT34503 Data Science | UN SDG 3: Good Health & Well-Being | Group 4 (Regional Surveillance)")

# Quick Region Buttons
region_order = ["all_malaysia", "central", "borneo", "southern", "northern", "east_coast"]
btn_cols = st.columns(len(region_order))
for idx, reg in enumerate(region_order):
    label = "All Regions" if reg == "all_malaysia" else REGION_LABELS[reg]
    is_active = st.session_state.selected_region == reg
    if btn_cols[idx].button(
        label,
        key=f"btn_{reg}",
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        st.session_state.selected_region = reg
        st.rerun()

# Year Filter + Calendar Picker + Sensitivity + Line View
f_year, f_cal, f_sens, f_mode = st.columns([1.0, 2.0, 1.0, 1.2])

with f_year:
    year_options = ["All Years"] + [str(y) for y in reversed(available_years)]
    year_choice = st.selectbox("Year Filter", year_options, index=0)
    if year_choice != st.session_state.last_year_choice:
        st.session_state.last_year_choice = year_choice
        if year_choice == "All Years":
            st.session_state.date_window = (min_d, max_d)
        else:
            yr = int(year_choice)
            yr_rows = df[df["year"] == yr]["week_start"]
            st.session_state.date_window = (yr_rows.min().date(), yr_rows.max().date())
        st.rerun()

with f_cal:
    picked_dates = st.date_input(
        "Week Start Date Window (Calendar)",
        value=st.session_state.date_window,
        min_value=min_d,
        max_value=max_d,
    )

with f_sens:
    sensitivity = st.slider("Sensitivity", 0.7, 1.3, 1.0, 0.05)

with f_mode:
    chart_mode = st.selectbox("Line Chart Mode", ["Trend + Threshold", "Trend + 4-Wk Avg"])

if isinstance(picked_dates, tuple) and len(picked_dates) == 2:
    start_dt, end_dt = pd.to_datetime(picked_dates[0]), pd.to_datetime(picked_dates[1])
elif isinstance(picked_dates, tuple) and len(picked_dates) == 1:
    start_dt = end_dt = pd.to_datetime(picked_dates[0])
else:
    start_dt = end_dt = pd.to_datetime(picked_dates)

if start_dt > end_dt:
    start_dt, end_dt = end_dt, start_dt

window_df = df[(df["week_start"] >= start_dt) & (df["week_start"] <= end_dt)].copy()

# Descriptive totals across all regions for the selected Year/Window
region_totals = (
    window_df.groupby(["region", "region_label"], as_index=False)["hfmd_cases"]
    .sum()
    .sort_values("hfmd_cases", ascending=False)
)
total_window_cases = int(window_df["hfmd_cases"].sum()) if not window_df.empty else 0
top_region_label = region_totals.iloc[0]["region_label"] if not region_totals.empty else "-"
top_region_cases = int(region_totals.iloc[0]["hfmd_cases"]) if not region_totals.empty else 0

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
    full_hist_df = (
        df.groupby("week_start", as_index=False)["hfmd_cases"]
        .sum()
        .sort_values("week_start")
    )
    reg_title = "All Regions (Malaysia)"
    base_upper = sum(v["upper"] for v in EDA_THRESHOLDS.values())
else:
    reg_df = window_df[window_df["region"] == active_reg].sort_values("week_start")
    full_hist_df = df[df["region"] == active_reg][["week_start", "hfmd_cases"]].sort_values("week_start")
    reg_title = REGION_LABELS[active_reg]
    base_upper = EDA_THRESHOLDS[active_reg]["upper"]

warning_line = base_upper * sensitivity
latest_cases = int(reg_df["hfmd_cases"].iloc[-1]) if not reg_df.empty else 0
latest_week = reg_df["week_start"].iloc[-1].strftime("%Y-%m-%d") if not reg_df.empty else "-"
risk_pct = float(np.clip((latest_cases / warning_line) * 100.0, 0.0, 100.0)) if warning_line > 0 else 0.0

# Provisional forward projection (4 weeks ~ 1 month, 52 weeks ~ 1 year)
avg_weekly_recent = float(reg_df["hfmd_cases"].tail(4).mean()) if not reg_df.empty else 0.0
avg_weekly_window = float(reg_df["hfmd_cases"].mean()) if not reg_df.empty else 0.0
pred_next_month = int(round(avg_weekly_recent * 4))
pred_next_year = int(round(((avg_weekly_recent * 0.6) + (avg_weekly_window * 0.4)) * 52))

# Top KPI Cards
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Cases (Window)", f"{total_window_cases:,}", f"Filter: {year_choice}")
k2.metric("Highest Region", top_region_label, f"{top_region_cases:,} cases")
k3.metric("Active View", reg_title, f"Latest: {latest_cases:,}")
k4.metric("Est. Next Month (4 Wks)", f"{pred_next_month:,}", "Provisional trend")
k5.metric("Est. Next Year (52 Wks)", f"{pred_next_year:,}", f"Risk: {risk_pct:.1f}%")

# Descriptive & Predictive Summary Cards
s_left, s_right = st.columns(2)
with s_left:
    st.markdown(
        f"""
        <div class="panel-card">
            <strong>Descriptive Summary ({year_choice})</strong><br>
            • Total HFMD cases across all 5 regions: <strong>{total_window_cases:,}</strong><br>
            • Highest region: <strong>{top_region_label}</strong> ({top_region_cases:,} cases)<br>
            • Active 1.5×IQR threshold ({reg_title}): <strong>{warning_line:.0f}</strong> weekly cases
        </div>
        """,
        unsafe_allow_html=True,
    )
with s_right:
    st.markdown(
        f"""
        <div class="panel-card">
            <strong>Predictive Outlook (Provisional Projection)</strong><br>
            • Next-month (4-week) estimate: <strong>{pred_next_month:,}</strong> cases<br>
            • Next-year (52-week) estimate: <strong>{pred_next_year:,}</strong> cases<br>
            • Current outbreak risk score: <strong>{risk_pct:.1f}%</strong> (ref: GB 2018–19 ROC-AUC 0.9444)
        </div>
        """,
        unsafe_allow_html=True,
    )

tab1, tab2 = st.tabs(["1. Overview & Early Warning", "2. Diagnostic & ML Evaluation"])

with tab1:
    # Row 1: Bar Chart (All Regions) + Donut Chart (Region Share %) + Risk Gauge & Alert
    r1_bar, r1_donut, r1_alert = st.columns([1.3, 1.0, 1.1])

    with r1_bar:
        st.markdown('<div class="panel-card"><strong>Total Cases by Region (Bar Chart)</strong></div>', unsafe_allow_html=True)
        fig_bar = px.bar(
            region_totals,
            x="region_label",
            y="hfmd_cases",
            text="hfmd_cases",
            color="region_label",
            labels={"region_label": "Region", "hfmd_cases": "Total Cases"},
            color_discrete_sequence=["#3b82f6", "#f59e0b", "#10b981", "#a855f7", "#ef4444"],
            template=PLOTLY_TEMPLATE,
            height=300,
        )
        fig_bar.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_bar.update_layout(showlegend=False, margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig_bar, use_container_width=True)

    with r1_donut:
        st.markdown('<div class="panel-card"><strong>Case Share by Region (Donut Chart)</strong></div>', unsafe_allow_html=True)
        fig_donut = px.pie(
            region_totals,
            names="region_label",
            values="hfmd_cases",
            hole=0.55,
            template=PLOTLY_TEMPLATE,
            height=300,
            color_discrete_sequence=["#3b82f6", "#f59e0b", "#10b981", "#a855f7", "#ef4444"],
        )
        fig_donut.update_traces(textposition="outside", textinfo="percent+label")
        fig_donut.update_layout(showlegend=False, margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    with r1_alert:
        st.markdown('<div class="panel-card"><strong>Risk Gauge & Prescriptive Alert</strong></div>', unsafe_allow_html=True)
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=risk_pct,
                number={"suffix": "%", "font": {"size": 24}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#38bdf8"},
                    "bgcolor": "#121417",
                    "steps": [
                        {"range": [0, 40], "color": "#14532d"},
                        {"range": [40, 70], "color": "#78350f"},
                        {"range": [70, 100], "color": "#7f1d1d"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(template=PLOTLY_TEMPLATE, height=165, margin=dict(l=10, r=10, t=10, b=0))
        st.plotly_chart(fig_gauge, use_container_width=True)

        if risk_pct >= 70:
            st.markdown(
                '<div class="alert-crit"><strong>OUTBREAK ALERT:</strong> Escalate to state health & preschool containment.</div>',
                unsafe_allow_html=True,
            )
        elif risk_pct >= 40:
            st.markdown(
                '<div class="alert-mod"><strong>ADVISORY:</strong> Daily screening & hygiene audit at TASKA/TADIKA.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="alert-low"><strong>NORMAL:</strong> Routine weekly surveillance in place.</div>',
                unsafe_allow_html=True,
            )

    # Row 2: Line Chart (Trend Naik Turun sampai 2027) + Regional Station Map
    r2_line, r2_map = st.columns([2.0, 1.0])

    with r2_line:
        st.markdown(
            f'<div class="panel-card"><strong>Weekly Case Trend & Projection to 2027 — {reg_title}</strong></div>',
            unsafe_allow_html=True,
        )
        fig_line = go.Figure()

        fig_line.add_trace(
            go.Scatter(
                x=reg_df["week_start"],
                y=reg_df["hfmd_cases"],
                name="Actual Cases (Selected Window)",
                mode="lines",
                line=dict(color="#38bdf8", width=2.2),
            )
        )

        if chart_mode == "Trend + Threshold":
            fig_line.add_trace(
                go.Scatter(
                    x=reg_df["week_start"],
                    y=[warning_line] * len(reg_df),
                    name=f"Threshold ({warning_line:.0f})",
                    mode="lines",
                    line=dict(color="#ef4444", width=2, dash="dash"),
                )
            )
        else:
            roll4 = reg_df["hfmd_cases"].rolling(4, min_periods=1).mean()
            fig_line.add_trace(
                go.Scatter(
                    x=reg_df["week_start"],
                    y=roll4,
                    name="4-Week Rolling Avg",
                    mode="lines",
                    line=dict(color="#fbbf24", width=2.5),
                )
            )

        if not full_hist_df.empty:
            last_date = full_hist_df["week_start"].max()
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=7),
                end="2027-12-31",
                freq="W-MON",
            )
            tmp = full_hist_df.copy()
            tmp["woy"] = tmp["week_start"].dt.isocalendar().week.astype(int)
            seasonal_avg = tmp.groupby("woy")["hfmd_cases"].mean()
            overall_avg = float(full_hist_df["hfmd_cases"].mean())

            future_woy = future_dates.isocalendar().week.astype(int)
            future_cases = [round(float(seasonal_avg.get(w, overall_avg)), 1) for w in future_woy]

            proj_x = [last_date] + list(future_dates)
            proj_y = [float(full_hist_df["hfmd_cases"].iloc[-1])] + future_cases

            fig_line.add_trace(
                go.Scatter(
                    x=proj_x,
                    y=proj_y,
                    name="Projected (Seasonal Avg, 2020–2027)",
                    mode="lines",
                    line=dict(color="#a855f7", width=2, dash="dot"),
                )
            )

            if chart_mode == "Trend + Threshold":
                fig_line.add_trace(
                    go.Scatter(
                        x=[last_date, pd.Timestamp("2027-12-31")],
                        y=[warning_line, warning_line],
                        name="Threshold (Projected)",
                        mode="lines",
                        showlegend=False,
                        line=dict(color="#ef4444", width=1.5, dash="dash"),
                    )
                )

        fig_line.update_layout(
            template=PLOTLY_TEMPLATE,
            height=320,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Week Start",
            yaxis_title="HFMD Cases",
            xaxis_range=["2009-01-01", "2027-12-31"],
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with r2_map:
        st.markdown('<div class="panel-card"><strong>Regional Weather Stations</strong></div>', unsafe_allow_html=True)
        if not locs_df.empty and not window_df.empty:
            latest_by_reg = (
                window_df.sort_values("week_start")
                .groupby(["region", "region_label"], as_index=False)["hfmd_cases"]
                .sum()
            )
            map_df = locs_df.merge(latest_by_reg, on=["region", "region_label"], how="left")
            fig_map = px.scatter_geo(
                map_df,
                lat="latitude",
                lon="longitude",
                color="hfmd_cases",
                size="hfmd_cases",
                hover_name="region_label",
                hover_data=["location_id", "elevation"],
                color_continuous_scale="YlOrRd",
                size_max=20,
                template=PLOTLY_TEMPLATE,
                height=320,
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
            st.info("Upload weather_location_reference.csv to show stations.")

with tab2:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recommended Model", "Gradient Boosting", "CV AUC: 0.9081")
    m2.metric("Test ROC-AUC", "0.9444", "LogReg: 0.9539")
    m3.metric("Precision / Recall", "95.20% / 90.61%", "F1: 0.9285")
    m4.metric("Holdout Accuracy", "89.42%", "357 TP / 37 FN")

    st.dataframe(ML_METRICS, use_container_width=True, hide_index=True)

    c_left, c_right = st.columns([1.0, 1.4])
    with c_left:
        fig_cm = px.imshow(
            GB_CM,
            x=["Pred: Normal", "Pred: Outbreak"],
            y=["Actual: Normal", "Actual: Outbreak"],
            text_auto=True,
            color_continuous_scale="Blues",
            template=PLOTLY_TEMPLATE,
            height=290,
        )
        fig_cm.update_layout(margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig_cm, use_container_width=True)

    with c_right:
        fig_tier = px.bar(
            PRESCRIPTIVE_TIERS,
            x="Tier",
            y="Empirical Outbreak %",
            text="Empirical Outbreak %",
            color="Tier",
            color_discrete_sequence=["#10b981", "#f59e0b", "#ef4444"],
            template=PLOTLY_TEMPLATE,
            height=290,
        )
        fig_tier.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_tier.update_layout(showlegend=False, yaxis_range=[0, 115], margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig_tier, use_container_width=True)
