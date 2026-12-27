"""
RACE
====
An explainable Formula 1 Telemetry & Machine Learning dashboard
powered by FastF1, Scikit-Learn, Streamlit, Pandas, and Plotly.
"""

import html
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_engine import (
    DEFAULT_DATASET_CSV,
    GRAND_PRIX_MAPPING,
    compare_all_models_on_input,
    fit_fastf1_tyre_regression,
    generate_grid_sensitivity_curves,
    load_fastf1_session,
    predict_fastf1_podium_probabilities,
    train_podium_models,
)

# Configure page layout
st.set_page_config(
    page_title="RACE — F1 Telemetry & ML",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean Dark Theme Styling
st.markdown("""
<style>
    .stApp {
        background-color: #0b0d13;
        color: #f3f4f6;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .brand-title {
        font-size: 2.6rem;
        font-weight: 900;
        letter-spacing: -0.04em;
        margin-bottom: 0px;
        color: #ffffff;
    }
    .brand-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: -6px;
        margin-bottom: 14px;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 10px 14px;
        text-align: center;
    }
    .metric-card-label {
        font-size: 0.72rem;
        color: #94a3b8;
        text-transform: uppercase;
        font-weight: 700;
    }
    .metric-card-val {
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff;
        margin-top: 2px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 4px;
        margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 8px 8px 0 0;
        color: #94a3b8;
        padding: 10px 16px;
        font-weight: 700;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(225, 6, 0, 0.14) !important;
        border-color: rgba(225, 6, 0, 0.5) !important;
        color: #ffffff !important;
    }
    .podium-box {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        padding: 16px 14px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        text-align: center;
    }
    .driver-avatar {
        width: 84px;
        height: 84px;
        border-radius: 50%;
        object-fit: cover;
        object-position: top;
        background: rgba(255, 255, 255, 0.06);
        border: 2px solid rgba(255, 255, 255, 0.18);
        margin: 6px auto 8px auto;
        display: block;
    }
    .driver-initials {
        width: 84px;
        height: 84px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.08);
        border: 2px solid rgba(255, 255, 255, 0.18);
        color: #e2e8f0;
        font-size: 1.5rem;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 6px auto 8px auto;
    }
    .diff-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 8px;
        padding: 12px;
    }
</style>
""", unsafe_allow_html=True)


def render_podium_card(row: pd.Series, rank_label: str, medal: str, border_color: str, bg_style: str = "", top_margin: str = "0px"):
    """Renders a podium finisher card with FastF1 driver headshot (or initials fallback)."""
    driver_name = html.escape(str(row.get("Driver", "Unknown")))
    driver_code = html.escape(str(row.get("DriverCode", str(driver_name)[:3]).upper()))
    team_name = html.escape(str(row.get("Team", "Unknown")))
    grid_pos = row.get("GridPosition", "-")
    prob = row.get("PodiumProbability", 0.0)
    headshot_url = str(row.get("HeadshotUrl", "") or "").strip()

    if headshot_url.startswith("http"):
        avatar_html = f'<img src="{html.escape(headshot_url)}" alt="{driver_name}" class="driver-avatar" />'
    else:
        avatar_html = f'<div class="driver-initials">{driver_code}</div>'

    st.markdown(f"""
    <div class="podium-box" style="border-top:4px solid {border_color}; {bg_style} margin-top:{top_margin};">
        <div style="font-size:1.4rem;">{medal} <span style="font-size:0.75rem; color:{border_color}; font-weight:800; vertical-align:middle;">{rank_label}</span></div>
        {avatar_html}
        <div style="font-size:1.15rem; font-weight:800; color:#ffffff; margin-top:2px;">{driver_name}</div>
        <div style="font-size:0.8rem; color:#94a3b8;">{team_name} · Started P{grid_pos}</div>
        <div style="margin-top:6px; font-size:1.05rem; font-weight:800; color:#2ecc71;">{prob:.1f}% Podium Prob.</div>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Header & Race Selector
# -----------------------------------------------------------------------------

col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.markdown('<div class="brand-title">RACE</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-subtitle">Formula 1 Telemetry & Machine Learning Platform powered by <b>FastF1</b></div>', unsafe_allow_html=True)

with col_head2:
    st.markdown("""
    <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:8px 12px; font-size:0.75rem; text-align:right; margin-top:6px;">
        <span style="color:#94a3b8;">BUNDLED DATA:</span> <b style="color:#e10600;">FastF1 2024 (8 Races)</b><br>
        <span style="color:#94a3b8;">VALIDATION:</span> <b style="color:#2ecc71;">StratifiedGroupKFold</b>
    </div>
    """, unsafe_allow_html=True)

col_opt1, col_opt2, col_opt3 = st.columns([1.2, 2.5, 1.3])
with col_opt1:
    YEARS_LIST = [2026, 2025, 2024, 2023, 2022, 2021, 2020]
    selected_year = st.selectbox("Season", YEARS_LIST, index=2)

GRAND_PRIX_LIST = list(GRAND_PRIX_MAPPING.keys())
with col_opt2:
    selected_gp = st.selectbox("Grand Prix", GRAND_PRIX_LIST, index=0)

with col_opt3:
    st.selectbox("Session", ["Race (R)"], index=0)
    session_code = "R"


@st.cache_resource(show_spinner=False)
def get_trained_models():
    """Loads the bundled dataset and trains all 3 classifiers once per app session."""
    train_df = pd.read_csv(DEFAULT_DATASET_CSV)
    ml_results = train_podium_models(train_df)
    return train_df, ml_results


@st.cache_data(ttl=3600, show_spinner=False)
def get_session_and_tyres(year: int, gp: str, s_code: str):
    """Caches FastF1 session telemetry and fitted tyre degradation per race."""
    session_data = load_fastf1_session(year, gp, s_code)
    tyre_models = fit_fastf1_tyre_regression(session_data["laps_df"])
    return session_data, tyre_models


# Load cached ML models once (no retraining on race/year change)
if os.path.exists(DEFAULT_DATASET_CSV):
    dataset_df, ml_results = get_trained_models()
else:
    dataset_df, ml_results = pd.DataFrame(), None

with st.spinner(f"Loading FastF1 telemetry for {selected_year} {selected_gp} Grand Prix..."):
    session_info, tyre_models = get_session_and_tyres(selected_year, selected_gp, session_code)

if ml_results is None:
    dataset_df = session_info["drivers_df"]
    ml_results = train_podium_models(dataset_df)

if session_info.get("is_fallback"):
    if session_info.get("is_exact_bundled"):
        st.info(session_info.get("fallback_reason"))
    else:
        st.warning(
            f"{session_info.get('fallback_reason', 'Live FastF1 data unavailable.')} "
            f"Showing bundled fallback session: **{session_info['year']} {session_info['event_name']}**."
        )

drivers_df = session_info["drivers_df"]
weather = session_info.get("weather")

air_temp = f"{weather['AirTemp'].mean():.1f}°C" if weather is not None and not weather.empty and "AirTemp" in weather else "N/A"
track_temp = f"{weather['TrackTemp'].mean():.1f}°C" if weather is not None and not weather.empty and "TrackTemp" in weather else "N/A"

st.markdown(f"""
<div style="display:flex; gap:10px; margin-bottom:14px; flex-wrap:wrap;">
    <div class="metric-card" style="flex:1;"><div class="metric-card-label">Loaded Race</div><div class="metric-card-val">{session_info['year']} {session_info['event_name']}</div></div>
    <div class="metric-card" style="flex:1;"><div class="metric-card-label">Air / Track Temp</div><div class="metric-card-val">{air_temp} / {track_temp}</div></div>
    <div class="metric-card" style="flex:1;"><div class="metric-card-label">Drivers</div><div class="metric-card-val">{len(drivers_df)}</div></div>
    <div class="metric-card" style="flex:1;"><div class="metric-card-label">Best CV Model</div><div class="metric-card-val" style="color:#2ecc71;">{ml_results['best_model_name']}</div></div>
    <div class="metric-card" style="flex:1;"><div class="metric-card-label">Training Rows</div><div class="metric-card-val" style="color:#38bdf8;">{len(dataset_df)}</div></div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 4 Focused Tabs
# -----------------------------------------------------------------------------

tab_predict, tab_race, tab_benchmark, tab_tyres = st.tabs([
    "🔮 Podium Predictor",
    "📊 Race Results & Drivers",
    "🏆 Model Benchmarks",
    "🛞 Tyre Degradation",
])

# =============================================================================
# TAB 1: PODIUM PREDICTOR (GRID FIRST + OPTIONAL CUSTOM SCENARIO)
# =============================================================================
with tab_predict:
    col_p_head, col_p_model = st.columns([2.2, 1])
    with col_p_head:
        st.subheader("Predicted Podium & Grid Probabilities")
        st.caption(
            "Retrospective analysis using session telemetry (`FastestLapTimeSec`, `Consistency_Std`, `TopSpeed_ST`). "
            "Pick an ML model on the right to compare its predicted podium."
        )
    with col_p_model:
        model_names = list(ml_results["models"].keys())
        default_idx = model_names.index(ml_results["best_model_name"]) if ml_results["best_model_name"] in model_names else 0
        model_choice = st.selectbox("Active ML Model", model_names, index=default_idx)

    selected_pipeline = ml_results["models"][model_choice]
    pred_res = predict_fastf1_podium_probabilities(drivers_df, selected_pipeline)

    if len(pred_res) >= 3:
        pod_col2, pod_col1, pod_col3 = st.columns([1, 1.15, 1])
        with pod_col1:
            render_podium_card(pred_res.iloc[0], "P1 PREDICTED", "🥇", "#f59e0b", "background:rgba(245,158,11,0.06);", "0px")
        with pod_col2:
            render_podium_card(pred_res.iloc[1], "P2 PREDICTED", "🥈", "#cbd5e1", "", "18px")
        with pod_col3:
            render_podium_card(pred_res.iloc[2], "P3 PREDICTED", "🥉", "#b45309", "", "26px")

        st.markdown("")
        # Actual vs. Predicted podium strip
        actual_podium = drivers_df[drivers_df["FinalPosition"] <= 3].sort_values("FinalPosition")
        if len(actual_podium) >= 3:
            pred_codes = set(pred_res.head(3)["Driver"].astype(str))
            actual_names = actual_podium["Driver"].astype(str).head(3).tolist()
            matched_count = sum(1 for d in actual_names if d in pred_codes)
            badges = "  ·  ".join(
                f"**P{i + 1}:** {name} {'✅' if name in pred_codes else '❌'}"
                for i, name in enumerate(actual_names)
            )
            st.info(f"**Actual Podium ({matched_count}/3 matched):** {badges}")

        # Custom scenario tuner placed above the probability bar chart
        with st.expander("🎯 Test a Custom Driver Scenario (Compare All 3 Models)"):
            st.markdown("Adjust starting position and pace inputs to see how **Logistic Regression**, **Random Forest**, and **Gradient Boosting** respond.")
            st.caption("Note: If a race session has no Lap 1 tyre compound recorded (`UNKNOWN`), `OneHotEncoder(handle_unknown='ignore')` encodes it cleanly as all zeros.")
            col_param1, col_param2, col_param3 = st.columns(3)

            with col_param1:
                driver_presets = {
                    "Front-runner (P1)": {"grid": 1, "fastest": 91.4, "consistency": 0.45, "speed": 329.5, "compound": "MEDIUM"},
                    "Top-3 contender (P3)": {"grid": 3, "fastest": 91.7, "consistency": 0.50, "speed": 327.5, "compound": "MEDIUM"},
                    "Midfield starter (P10)": {"grid": 10, "fastest": 92.5, "consistency": 0.80, "speed": 322.0, "compound": "HARD"},
                    "Backmarker recovery (P16)": {"grid": 16, "fastest": 93.1, "consistency": 1.10, "speed": 318.0, "compound": "SOFT"},
                }
                chosen_preset = st.selectbox("Quick Preset", list(driver_presets.keys()), index=0)
                preset = driver_presets[chosen_preset]
                custom_grid = st.slider("Starting Grid Position", 1, 20, preset["grid"])
                custom_compound = st.selectbox("Starting Tyre", ["SOFT", "MEDIUM", "HARD"], index=["SOFT", "MEDIUM", "HARD"].index(preset["compound"]))

            with col_param2:
                custom_fastest = st.slider("Fastest Lap Pace (s)", 85.0, 105.0, float(preset["fastest"]), 0.1)
                custom_consistency = st.slider("Consistency σ (s)", 0.1, 2.5, float(preset["consistency"]), 0.05)

            with col_param3:
                custom_speed = st.slider("Top Speed (km/h)", 300.0, 350.0, float(preset["speed"]), 0.5)

            custom_input_df = pd.DataFrame([{
                "GridPosition": custom_grid,
                "FastestLapTimeSec": custom_fastest,
                "Consistency_Std": custom_consistency,
                "TopSpeed_ST": custom_speed,
                "StartingCompound": custom_compound,
            }])
            model_probs = compare_all_models_on_input(custom_input_df, ml_results["models"])

            cm1, cm2, cm3 = st.columns(3)
            card_specs = [
                (cm1, "Logistic Regression", "#38bdf8", "Linear log-odds boundary"),
                (cm2, "Random Forest", "#2ecc71", "Bagged ensemble of 100 trees"),
                (cm3, "Gradient Boosting", "#f59e0b", "Sequential boosted trees"),
            ]
            for col, name, color, desc in card_specs:
                with col:
                    st.markdown(f"""
                    <div class="diff-card" style="border-top:3px solid {color};">
                        <div style="font-size:0.78rem; color:{color}; font-weight:800;">{name.upper()}</div>
                        <div style="font-size:1.85rem; font-weight:900; color:#ffffff; margin:2px 0;">{model_probs[name]:.1f}%</div>
                        <div style="font-size:0.78rem; color:#94a3b8;">{desc}</div>
                    </div>
                    """, unsafe_allow_html=True)

        fig_prob = px.bar(
            pred_res,
            x="Driver",
            y="PodiumProbability",
            color="PodiumProbability",
            color_continuous_scale="Reds",
            title=f"All Drivers — Podium Probability ({model_choice})",
            labels={"PodiumProbability": "Podium Probability (%)", "Driver": "Driver"},
            text="PodiumProbability",
            template=go.layout.Template(),
        )
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prob.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_prob, width="stretch")
    else:
        st.warning("Not enough valid driver entries to simulate a podium for this session.")

# =============================================================================
# TAB 2: RACE RESULTS & DRIVERS (WITH HEADSHOT PHOTOS)
# =============================================================================
with tab_race:
    st.subheader(f"Race Classification — {session_info['year']} {session_info['event_name']}")

    col_eda1, col_eda2 = st.columns(2)
    with col_eda1:
        fig_grid = px.scatter(
            drivers_df,
            x="GridPosition",
            y="FinalPosition",
            color="Team",
            title="Starting Grid vs. Final Finish",
            labels={"GridPosition": "Starting Grid", "FinalPosition": "Final Position"},
            template=go.layout.Template(),
        )
        fig_grid.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_grid, width="stretch")

    with col_eda2:
        pace_df = drivers_df.dropna(subset=["AvgLapTimeSec", "Consistency_Std", "TopSpeed_ST"]).copy()
        if pace_df.empty:
            st.info("Not enough valid telemetry rows to plot pace vs. consistency for this session.")
        else:
            fig_pace = px.scatter(
                pace_df,
                x="AvgLapTimeSec",
                y="Consistency_Std",
                color="Driver",
                size="TopSpeed_ST",
                title="Average Pace (s) vs. Consistency (σ)",
                labels={"AvgLapTimeSec": "Average Lap Time (s)", "Consistency_Std": "Consistency (σ)"},
                template=go.layout.Template(),
            )
            fig_pace.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_pace, width="stretch")

    st.markdown("---")
    leaderboard_cols = [
        "FinalPosition", "GridPosition", "Driver", "Team", "Points",
        "FastestLapTimeSec", "AvgLapTimeSec", "Consistency_Std", "TopSpeed_ST",
        "StartingCompound", "Status",
    ]
    if "HeadshotUrl" in drivers_df.columns and drivers_df["HeadshotUrl"].astype(str).str.startswith("http").any():
        leaderboard_cols.insert(2, "HeadshotUrl")

    display_df = drivers_df[leaderboard_cols].copy().rename(
        columns={
            "FinalPosition": "Pos",
            "GridPosition": "Grid",
            "HeadshotUrl": "Photo",
            "FastestLapTimeSec": "Best Lap (s)",
            "AvgLapTimeSec": "Avg Lap (s)",
            "Consistency_Std": "Pace σ (s)",
            "TopSpeed_ST": "Speed (km/h)",
            "StartingCompound": "Start Tyre",
        }
    )

    col_config = {}
    if "Photo" in display_df.columns:
        col_config["Photo"] = st.column_config.ImageColumn("Photo", width="small")

    st.dataframe(display_df, width="stretch", hide_index=True, column_config=col_config)

# =============================================================================
# TAB 3: MODEL BENCHMARKS (DECLUTTERED WITH PROGRESSIVE DISCLOSURE)
# =============================================================================
with tab_benchmark:
    st.subheader("Model Comparison & Validation")
    st.caption(
        f"Validation: **{ml_results.get('split_strategy', 'N/A')}**"
        + (f" · Holdout event(s): **{', '.join(ml_results['test_events'])}**" if ml_results.get("test_events") else "")
    )

    metrics_df = pd.DataFrame(ml_results["metrics"]).T
    pct_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "CV ROC-AUC", "CV PR-AUC"] if c in metrics_df.columns]
    loss_cols = [c for c in ["Log Loss", "CV Log Loss"] if c in metrics_df.columns]
    int_cols = [c for c in ["TrainingSamples", "TestSamples"] if c in metrics_df.columns]
    fmt = {c: "{:.2%}" for c in pct_cols}
    fmt.update({c: "{:.3f}" for c in loss_cols})
    fmt.update({c: "{:.0f}" for c in int_cols})

    st.dataframe(
        metrics_df.style.highlight_max(subset=pct_cols, axis=0, color="#1e3a8a").format(fmt),
        width="stretch",
    )

    with st.expander("🎯 View Confusion Matrices (Holdout Fold)"):
        col_cm1, col_cm2, col_cm3 = st.columns(3)
        for m_name, col_cm in zip(["Logistic Regression", "Random Forest", "Gradient Boosting"], [col_cm1, col_cm2, col_cm3]):
            with col_cm:
                cm = ml_results["confusion_matrices"][m_name]
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=["Non-Podium", "Podium"],
                    y=["Non-Podium", "Podium"],
                    title=m_name,
                )
                fig_cm.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=260,
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_cm, width="stretch")

    with st.expander("📈 View Grid Position Sensitivity Curve (P1 → P20)"):
        base_scenario = {
            "FastestLapTimeSec": 91.5,
            "Consistency_Std": 0.50,
            "TopSpeed_ST": 328.0,
            "StartingCompound": "MEDIUM",
        }
        curve_df = generate_grid_sensitivity_curves(ml_results["models"], base_scenario)
        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(x=curve_df["GridPosition"], y=curve_df["Logistic Regression"], mode="lines+markers", name="Logistic Regression", line=dict(color="#38bdf8", width=2.5)))
        fig_curve.add_trace(go.Scatter(x=curve_df["GridPosition"], y=curve_df["Random Forest"], mode="lines+markers", name="Random Forest", line=dict(color="#2ecc71", width=2.5)))
        fig_curve.add_trace(go.Scatter(x=curve_df["GridPosition"], y=curve_df["Gradient Boosting"], mode="lines+markers", name="Gradient Boosting", line=dict(color="#f59e0b", width=2.5)))
        fig_curve.update_layout(
            title="Predicted Podium Probability vs. Starting Grid (Fixed Pace Inputs)",
            xaxis_title="Starting Grid Position",
            yaxis_title="Podium Probability (%)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=30, r=20, t=40, b=30),
        )
        st.plotly_chart(fig_curve, width="stretch")

    col_bm1, col_bm2 = st.columns(2)
    with col_bm1:
        fig_roc = go.Figure()
        colors = {"Logistic Regression": "#38bdf8", "Random Forest": "#2ecc71", "Gradient Boosting": "#f59e0b"}
        for m_name, roc_data in ml_results["roc_curves"].items():
            fig_roc.add_trace(go.Scatter(
                x=roc_data["fpr"],
                y=roc_data["tpr"],
                mode="lines",
                name=f"{m_name} (AUC={roc_data['auc']:.2f})",
                line=dict(color=colors.get(m_name, "#fff"), width=2),
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(color="#64748b", dash="dash")))
        fig_roc.update_layout(
            title="ROC-AUC Curves (Holdout Fold)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=30, r=20, t=40, b=30),
            legend=dict(x=0.42, y=0.12),
        )
        st.plotly_chart(fig_roc, width="stretch")

    with col_bm2:
        rf_feat = ml_results["feature_importances"]["Random Forest"]
        fig_feat = px.bar(
            rf_feat,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest Feature Importances",
            color="Importance",
            color_continuous_scale="Viridis",
            template=go.layout.Template(),
        )
        fig_feat.update_layout(
            template="plotly_dark",
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=30, r=20, t=40, b=30),
        )
        st.plotly_chart(fig_feat, width="stretch")

# =============================================================================
# TAB 4: TYRE DEGRADATION (DEDICATED & CLEAN)
# =============================================================================
with tab_tyres:
    st.subheader(f"Tyre Degradation — {session_info['year']} {session_info['event_name']}")
    st.markdown(
        "Fits a fuel-corrected linear regression per compound using FastF1 quick laps (`<= 107%` of session best). "
        "Positive slopes indicate lap times slowing as tyres age."
    )

    t_cols = st.columns(3)
    c_colors = {"SOFT": "#ef4444", "MEDIUM": "#f59e0b", "HARD": "#e2e8f0"}
    for idx, (compound, info) in enumerate(tyre_models.items()):
        with t_cols[idx]:
            if info.get("insufficient_data"):
                st.markdown(f"""
                <div class="metric-card" style="border-top:3px solid {c_colors[compound]}; text-align:left;">
                    <div style="font-weight:800; font-size:1.05rem; color:{c_colors[compound]};">{compound}</div>
                    <div style="margin-top:6px; color:#94a3b8; font-size:0.85rem;">Insufficient valid laps (n={info.get('sample_count', 0)}, min 10 required).</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                slope_color = "#ef4444" if info["slope"] > 0 else "#38bdf8"
                st.markdown(f"""
                <div class="metric-card" style="border-top:3px solid {c_colors[compound]}; text-align:left;">
                    <div style="font-weight:800; font-size:1.05rem; color:{c_colors[compound]};">{compound}</div>
                    <div style="margin-top:4px;"><span class="metric-card-label">Slope:</span> <b style="color:{slope_color};">{info['slope']:+.4f} s/lap</b></div>
                    <div><span class="metric-card-label">Base Pace:</span> <b>{info['intercept']:.3f} s</b></div>
                    <div><span class="metric-card-label">R²:</span> <b style="color:#2ecc71;">{info['r2']:.3f}</b> <span style="color:#94a3b8; font-size:0.75rem;">(n={info['sample_count']})</span></div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("")
    fig_tyre = go.Figure()
    for compound, info in tyre_models.items():
        if info.get("insufficient_data"):
            continue
        color = c_colors[compound]
        fig_tyre.add_trace(go.Scatter(
            x=info["laps"],
            y=info["lap_times"],
            mode="markers",
            name=f"{compound} Laps",
            marker=dict(color=color, size=5, opacity=0.55),
        ))
        if "fitted_x" in info:
            fig_tyre.add_trace(go.Scatter(
                x=info["fitted_x"],
                y=info["fitted_line"],
                mode="lines",
                name=f"{compound} Fit (R²={info['r2']:.2f})",
                line=dict(color=color, width=2.5, dash="dash"),
            ))
    fig_tyre.update_layout(
        title="Fuel-Corrected Lap Time vs. Tyre Life",
        xaxis_title="Tyre Life (Laps on Set)",
        yaxis_title="Fuel-Corrected Lap Time (s)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=20, t=40, b=30),
    )
    st.plotly_chart(fig_tyre, width="stretch")

    st.info(
        "Tip: A low R² means lap time depends on more than tyre age alone (e.g., traffic, fuel estimate, track evolution, or multiple circuits mixed together)."
    )
