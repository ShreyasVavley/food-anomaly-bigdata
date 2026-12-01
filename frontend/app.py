"""
Streamlit Real-Time Food Quality & Cold-Chain Monitor + Analytics Dashboard.

Author: Shreyas S V
Designed for both non-technical coordinators (live real-time monitoring,
plain-English SAFE/HOLD verdicts, and simple batch testing) and technical
reviewers (1M+ Spark MLlib metrics, Confusion Matrix, and batch file scoring).
"""

from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_API_URL = os.environ.get("FOOD_ANOMALY_API_URL", "http://127.0.0.1:8000")
LOCAL_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "evaluation_metrics.json"
LOCAL_PARAMS_PATH = PROJECT_ROOT / "artifacts" / "models" / "nb_serving_params.json"

FACILITIES = ["PLANT_A", "PLANT_B", "PLANT_C", "PLANT_D", "PLANT_E"]
SUPPLIERS = [f"SUP_{i:02d}" for i in range(1, 11)]


st.set_page_config(
    page_title="Cold-Chain Food Safety Monitor",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def fetch_metrics(api_url: str) -> tuple[dict[str, Any] | None, str]:
    """Fetch evaluation metrics from FastAPI backend, falling back to local JSON if offline."""
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/api/metrics", timeout=3.0)
        if resp.status_code == 200:
            return resp.json(), f"Live FastAPI ({api_url})"
    except requests.RequestException:
        pass

    if LOCAL_METRICS_PATH.exists():
        return json.loads(LOCAL_METRICS_PATH.read_text(encoding="utf-8")), "Local Artifacts Fallback"
    return None, "Unavailable"


def call_single_predict(api_url: str, payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Predict single batch via FastAPI /api/predict with local fallback."""
    try:
        resp = requests.post(f"{api_url.rstrip('/')}/api/predict", json=payload, timeout=5.0)
        if resp.status_code == 200:
            return resp.json(), "FastAPI"
        raise RuntimeError(f"API error {resp.status_code}: {resp.text}")
    except requests.RequestException:
        from backend.main import GaussianNBEngine

        local_engine = GaussianNBEngine(LOCAL_PARAMS_PATH)
        res = local_engine.predict_batch_dicts([payload])[0]
        res["inference_ms"] = 0.0
        return res, "Local Engine Fallback"


def generate_live_sensor_reading(force_breach: bool = False) -> dict[str, Any]:
    """Create a realistic incoming cold-chain truck/warehouse sensor reading."""
    st.session_state["live_seq"] = st.session_state.get("live_seq", 1000) + 1
    seq = st.session_state["live_seq"]
    is_breach = force_breach or (random.random() < 0.18)

    facility = random.choice(FACILITIES)
    supplier = random.choices(
        SUPPLIERS,
        weights=[1, 1, 3, 1, 1, 1, 3, 1, 2, 1] if is_breach else [1] * 10,
        k=1,
    )[0]

    if is_breach:
        temp_c = round(random.uniform(8.4, 13.8), 1)
        humidity_pct = round(random.uniform(86.0, 96.5), 1)
        ph_level = round(random.uniform(3.4, 4.4), 2)
        co2_ppm = round(random.uniform(720.0, 1250.0), 0)
        transit_hours = round(random.uniform(15.0, 24.0), 1)
    else:
        temp_c = round(random.uniform(1.6, 4.6), 1)
        humidity_pct = round(random.uniform(72.0, 83.5), 1)
        ph_level = round(random.uniform(5.6, 6.6), 2)
        co2_ppm = round(random.uniform(340.0, 560.0), 0)
        transit_hours = round(random.uniform(2.0, 16.0), 1)

    return {
        "batch_id": f"LIVE_{seq}",
        "facility_id": facility,
        "supplier_id": supplier,
        "temp_c": temp_c,
        "humidity_pct": humidity_pct,
        "ph_level": ph_level,
        "co2_ppm": co2_ppm,
        "transit_hours": transit_hours,
    }


def plain_reason(alerts: list[str], prediction: int) -> str:
    """Summarize technical sensor alerts in plain English for coordinators."""
    if prediction == 0 and not alerts:
        return "All readings normal (cool & fresh)"
    if not alerts:
        return "Sensor drift pattern flagged by AI"
    short = []
    for a in alerts:
        if "thermal" in a.lower() or "temperature" in a.lower():
            short.append("Too warm")
        elif "ph" in a.lower() or "spoilage" in a.lower():
            short.append("Spoilage / low pH")
        elif "co2" in a.lower():
            short.append("High CO2 gas")
        elif "humidity" in a.lower():
            short.append("High humidity")
        elif "transit" in a.lower():
            short.append("Long transit")
    return ", ".join(dict.fromkeys(short)) if short else alerts[0]


def push_live_reading(api_url: str, force_breach: bool = False) -> None:
    """Score one live reading via FastAPI and store it in session history."""
    reading = generate_live_sensor_reading(force_breach=force_breach)
    res, _ = call_single_predict(api_url, reading)
    entry = {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Batch": res["batch_id"],
        "Plant": res["facility_id"],
        "Supplier": res["supplier_id"],
        "Temp (°C)": reading["temp_c"],
        "pH": reading["ph_level"],
        "CO2 (ppm)": int(reading["co2_ppm"]),
        "Status": "🚨 HOLD BATCH" if res["prediction"] == 1 else "✅ SAFE",
        "Risk": res["risk_level"],
        "Confidence": f"{max(res['anomaly_probability'], res['normal_probability']) * 100:.1f}%",
        "Reason": plain_reason(res["triggered_alerts"], res["prediction"]),
        "Speed (ms)": res.get("inference_ms", 0.0),
        "_is_anomaly": res["prediction"],
        "_alerts": res["triggered_alerts"],
    }
    feed: list[dict[str, Any]] = st.session_state.setdefault("live_feed", [])
    feed.insert(0, entry)
    st.session_state["live_feed"] = feed[:30]


def render_confusion_matrix(cm: dict[str, Any]) -> go.Figure:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    text = [
        [f"TN: {cm['tn']:,}", f"FP: {cm['fp']:,}"],
        [f"FN: {cm['fn']:,}", f"TP: {cm['tp']:,}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: Normal (0)", "Predicted: Anomaly (1)"],
            y=["Actual: Normal (0)", "Actual: Anomaly (1)"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title="Confusion Matrix (20% Holdout Test Set)",
        yaxis_autorange="reversed",
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def render_live_stream_section(api_url: str) -> None:
    """Render the auto-updating live cold-chain monitor for non-technical viewers."""
    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 1.6])
    auto_stream = ctrl1.toggle("🟢 Live Auto-Stream (every 2s)", value=True)
    if ctrl2.button("⚡ Simulate Spoiled Delivery Now", width="stretch"):
        push_live_reading(api_url, force_breach=True)
    if ctrl3.button("🔄 Check Next Safe Batch Now", width="stretch"):
        push_live_reading(api_url, force_breach=False)

    @st.fragment(run_every=2 if auto_stream else None)
    def _live_feed_fragment() -> None:
        if auto_stream or not st.session_state.get("live_feed"):
            push_live_reading(api_url, force_breach=False)

        feed = st.session_state.get("live_feed", [])
        if not feed:
            return

        latest = feed[0]
        total_live = len(feed)
        alerts_live = sum(1 for item in feed if item["_is_anomaly"] == 1)
        safe_live = total_live - alerts_live
        avg_ms = sum(item["Speed (ms)"] for item in feed) / max(total_live, 1)

        # Big plain-English live status banner
        if latest["_is_anomaly"] == 1:
            st.error(
                f"### 🚨 LIVE ALERT: HOLD `{latest['Batch']}` ({latest['Supplier']} → {latest['Plant']})\n"
                f"**Why:** {latest['Reason']} · **Temp:** `{latest['Temp (°C)']}°C` · **pH:** `{latest['pH']}` · "
                f"**AI Confidence:** `{latest['Confidence']}` (`{latest['Speed (ms)']} ms`)"
            )
        else:
            st.success(
                f"### ✅ LATEST BATCH SAFE: `{latest['Batch']}` ({latest['Supplier']} → {latest['Plant']})\n"
                f"**Status:** {latest['Reason']} · **Temp:** `{latest['Temp (°C)']}°C` · **pH:** `{latest['pH']}` · "
                f"**AI Confidence:** `{latest['Confidence']}` (`{latest['Speed (ms)']} ms`)"
            )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Live Batches Checked", f"{total_live}")
        k2.metric("Safe to Ship", f"{safe_live}")
        k3.metric("Spoilage Alerts Caught", f"{alerts_live}", delta="Held for QA" if alerts_live else "All Clear", delta_color="inverse" if alerts_live else "normal")
        k4.metric("Real-Time AI Speed", f"{avg_ms:.2f} ms")

        feed_df = pd.DataFrame(feed)
        chart_df = feed_df.iloc[::-1].copy()  # oldest -> newest for chart

        c_chart, c_table = st.columns([1.05, 1.35])
        with c_chart:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=chart_df["Time"],
                    y=chart_df["Temp (°C)"],
                    mode="lines+markers",
                    name="Temp (°C)",
                    marker=dict(
                        size=9,
                        color=["#e74c3c" if v == 1 else "#2ecc71" for v in chart_df["_is_anomaly"]],
                    ),
                    line=dict(color="#3498db", width=2),
                )
            )
            fig.add_hline(y=8.0, line_dash="dash", line_color="#e74c3c", annotation_text="Danger > 8°C")
            fig.add_hline(y=5.0, line_dash="dot", line_color="#f39c12", annotation_text="Normal Max 5°C")
            fig.update_layout(
                title="Live Cold-Storage Temperature Stream",
                yaxis_title="Temperature (°C)",
                height=340,
                margin=dict(l=10, r=10, t=45, b=20),
            )
            st.plotly_chart(fig, width="stretch")

        with c_table:
            st.markdown("#### Incoming Sensor Feed (Newest First)")
            display_cols = ["Time", "Batch", "Plant", "Supplier", "Temp (°C)", "pH", "Status", "Reason"]
            st.dataframe(feed_df[display_cols], width="stretch", hide_index=True, height=300)

    _live_feed_fragment()


def main() -> None:
    st.title("❄️ Cold-Chain Food Safety Monitor")
    st.markdown(
        "**What this does:** Watches food storage & truck sensors *(temperature, humidity, pH, CO₂)* "
        "in real time and immediately warns QA teams when a batch is spoiling or too warm to ship."
    )

    with st.sidebar:
        st.header("Settings")
        api_url = st.text_input("Backend API URL", value=DEFAULT_API_URL)
        metrics_data, source_label = fetch_metrics(api_url)
        st.info(f"Connected: **{source_label}**")
        if st.button("Refresh Saved Metrics"):
            st.rerun()

    if not metrics_data:
        st.error(
            "Pipeline metrics not found yet. Run `python data/generate_data.py` "
            "and `python spark_jobs/spark_nb_pipeline.py` first."
        )
        return

    kpis = metrics_data["kpis"]
    ev = metrics_data["evaluation"]
    timing = metrics_data["pipeline_timing"]
    bal = metrics_data["data_summary"]["class_balancing"]

    # Simple top summary strip understandable by anyone
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Historical Batches Analyzed", f"{kpis['total_batches']:,}")
    s2.metric("Spoiled / Unsafe Rate", f"{kpis['anomaly_percentage']:.2f}%", delta=f"{kpis['anomaly_batches']:,} flagged", delta_color="inverse")
    s3.metric("Spoilage Detection Accuracy (Recall)", f"{ev['recall'] * 100:.2f}%", delta="Target >= 85%")
    s4.metric("Big Data Processing Speed", f"{timing['total_elapsed_sec']:.1f}s", delta="1M+ rows (< 60s)")

    tab_live, tab_tester, tab_suppliers, tab_tech = st.tabs(
        [
            "📡 Live Real-Time Monitor",
            "🧪 Test a Batch Yourself",
            "🏭 Supplier Risk Report",
            "⚙️ Technical Details & Batch Upload",
        ]
    )

    # --- Tab 1: Simple Real-Time Monitor ---
    with tab_live:
        render_live_stream_section(api_url)

    # --- Tab 2: Simple Interactive Single-Batch Tester ---
    with tab_tester:
        st.markdown("#### Check Any Food Batch in Real Time")
        st.caption("Pick a sample scenario or adjust the sensor numbers below to see if the AI flags it as safe or spoiled.")

        p1, p2, p3 = st.columns(3)
        if p1.button("✅ Load Safe Cold Batch"):
            st.session_state.update(
                {
                    "t_batch": "BATCH_TEST_SAFE",
                    "t_fac": "PLANT_A",
                    "t_sup": "SUP_01",
                    "t_temp": 3.1,
                    "t_hum": 77.5,
                    "t_ph": 6.2,
                    "t_co2": 440.0,
                    "t_transit": 8.5,
                }
            )
        if p2.button("🚨 Load Overheated / Spoiling Batch"):
            st.session_state.update(
                {
                    "t_batch": "BATCH_TEST_HEAT",
                    "t_fac": "PLANT_C",
                    "t_sup": "SUP_03",
                    "t_temp": 11.4,
                    "t_hum": 91.0,
                    "t_ph": 4.1,
                    "t_co2": 940.0,
                    "t_transit": 20.5,
                }
            )
        if p3.button("⚠️ Load Borderline Drift Batch"):
            st.session_state.update(
                {
                    "t_batch": "BATCH_TEST_DRIFT",
                    "t_fac": "PLANT_B",
                    "t_sup": "SUP_07",
                    "t_temp": 6.8,
                    "t_hum": 86.2,
                    "t_ph": 4.9,
                    "t_co2": 690.0,
                    "t_transit": 18.0,
                }
            )

        with st.form("single_batch_form"):
            fc1, fc2, fc3 = st.columns(3)
            batch_id = fc1.text_input("Batch ID", value=st.session_state.get("t_batch", "BATCH_LIVE_001"))
            facility_id = fc2.selectbox(
                "Plant / Storage Location",
                FACILITIES,
                index=FACILITIES.index(st.session_state.get("t_fac", "PLANT_A")),
            )
            supplier_id = fc3.selectbox(
                "Ingredient Supplier",
                SUPPLIERS,
                index=SUPPLIERS.index(st.session_state.get("t_sup", "SUP_01")),
            )

            sc1, sc2, sc3, sc4, sc5 = st.columns(5)
            temp_c = sc1.number_input("Temperature (°C) [Safe: 1–5]", min_value=-25.0, max_value=50.0, value=float(st.session_state.get("t_temp", 3.2)), step=0.1)
            humidity_pct = sc2.number_input("Humidity (%) [Safe: 70–85]", min_value=0.0, max_value=100.0, value=float(st.session_state.get("t_hum", 78.0)), step=0.5)
            ph_level = sc3.number_input("Acidity pH [Safe: 5.5–6.8]", min_value=0.0, max_value=14.0, value=float(st.session_state.get("t_ph", 6.1)), step=0.1)
            co2_ppm = sc4.number_input("CO2 Gas (ppm) [Safe: 300–600]", min_value=0.0, max_value=5000.0, value=float(st.session_state.get("t_co2", 450.0)), step=10.0)
            transit_hours = sc5.number_input("Transit Time (hrs)", min_value=0.5, max_value=168.0, value=float(st.session_state.get("t_transit", 10.0)), step=0.5)

            submitted = st.form_submit_button("Check Batch Safety Now", type="primary")

        if submitted:
            payload = {
                "batch_id": batch_id,
                "facility_id": facility_id,
                "supplier_id": supplier_id,
                "temp_c": temp_c,
                "humidity_pct": humidity_pct,
                "ph_level": ph_level,
                "co2_ppm": co2_ppm,
                "transit_hours": transit_hours,
            }
            result, used_backend = call_single_predict(api_url, payload)

            r_left, r_right = st.columns([1.1, 1.3])
            with r_left:
                if result["prediction"] == 1:
                    st.error(
                        f"### 🚨 DO NOT SHIP — SPOILAGE RISK ({result['risk_level']})\n"
                        f"**Batch:** `{result['batch_id']}` · **Risk Confidence:** `{result['anomaly_probability']*100:.2f}%`"
                    )
                else:
                    st.success(
                        f"### ✅ SAFE TO SHIP ({result['risk_level']} RISK)\n"
                        f"**Batch:** `{result['batch_id']}` · **Safety Confidence:** `{result['normal_probability']*100:.2f}%`"
                    )
                st.caption(f"Checked in `{result.get('inference_ms', 0.0)} ms` via `{used_backend}`")

            with r_right:
                prob_df = pd.DataFrame(
                    {
                        "Verdict": ["Safe (Normal)", "Spoilage Risk (Anomaly)"],
                        "Probability": [result["normal_probability"], result["anomaly_probability"]],
                    }
                )
                fig_prob = px.bar(
                    prob_df,
                    x="Verdict",
                    y="Probability",
                    color="Verdict",
                    color_discrete_map={"Safe (Normal)": "#2ecc71", "Spoilage Risk (Anomaly)": "#e74c3c"},
                    range_y=[0, 1],
                    title="AI Confidence",
                )
                fig_prob.update_layout(height=230, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_prob, width="stretch")

            if result["triggered_alerts"]:
                st.warning("**Issues Found:**\n" + "\n".join(f"- {a}" for a in result["triggered_alerts"]))
            else:
                st.info("All sensors are within safe cold-chain limits.")

    # --- Tab 3: Supplier & Plant Risk Breakdown ---
    with tab_suppliers:
        st.markdown("#### Which Suppliers & Plants Have the Most Quality Issues?")
        sup_df = pd.DataFrame(metrics_data["supplier_breakdown"])
        fac_df = pd.DataFrame(metrics_data["facility_breakdown"])

        c_sup, c_fac = st.columns([1.3, 1.0])
        with c_sup:
            fig_sup = px.bar(
                sup_df,
                x="supplier_id",
                y="anomaly_rate_pct",
                color="anomaly_rate_pct",
                color_continuous_scale="RdYlGn_r",
                text="anomaly_rate_pct",
                title="Spoilage / Anomaly Rate by Supplier (%)",
                labels={"supplier_id": "Supplier", "anomaly_rate_pct": "Anomaly Rate (%)"},
            )
            fig_sup.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_sup.update_layout(height=380, coloraxis_showscale=False)
            st.plotly_chart(fig_sup, width="stretch")

        with c_fac:
            fig_fac = px.bar(
                fac_df,
                x="facility_id",
                y="anomaly_rate_pct",
                color="facility_id",
                text="anomaly_rate_pct",
                title="Spoilage / Anomaly Rate by Plant (%)",
                labels={"facility_id": "Plant", "anomaly_rate_pct": "Anomaly Rate (%)"},
            )
            fig_fac.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_fac.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig_fac, width="stretch")

        st.dataframe(sup_df, width="stretch", hide_index=True)

    # --- Tab 4: Technical Details & Batch File Upload ---
    with tab_tech:
        m_left, m_right = st.columns([1.1, 1.0])
        with m_left:
            st.markdown("#### Apache Spark MLlib Gaussian Naive Bayes Metrics")
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Recall (TPR)", f"{ev['recall'] * 100:.2f}%")
            mc2.metric("Precision", f"{ev['precision'] * 100:.2f}%")
            mc3.metric("F1-Score", f"{ev['f1_score']:.4f}")
            mc4.metric("AUC-PR", f"{ev['auc_pr']:.4f}")

            mc5, mc6, mc7, mc8 = st.columns(4)
            mc5.metric("AUC-ROC", f"{ev['auc_roc']:.4f}")
            mc6.metric("Accuracy", f"{ev['accuracy'] * 100:.2f}%")
            mc7.metric("Specificity", f"{ev['specificity'] * 100:.2f}%")
            mc8.metric("Test Rows", f"{ev['test_rows']:,}")

            bal_df = pd.DataFrame(
                [
                    {"Stage": "Before Undersampling (80% Train)", "Normal (0)": bal["train_before_normal"], "Anomaly (1)": bal["train_before_anomaly"]},
                    {"Stage": "After Undersampling (Balanced)", "Normal (0)": bal["train_after_normal"], "Anomaly (1)": bal["train_after_anomaly"]},
                ]
            )
            st.dataframe(bal_df, width="stretch", hide_index=True)

            timing_df = pd.DataFrame(
                [
                    {"Stage": "Parquet Ingest & ETL Cleaning", "Seconds": timing["ingest_etl_sec"]},
                    {"Stage": "Distributed KPI Aggregations", "Seconds": timing["aggregations_sec"]},
                    {"Stage": "Split, Undersample & GaussianNB Fit", "Seconds": timing["split_undersample_train_sec"]},
                    {"Stage": "Test Evaluation (Precision/Recall/AUC-PR)", "Seconds": timing["evaluation_sec"]},
                    {"Stage": "Model & Metrics Export", "Seconds": timing["save_sec"]},
                ]
            )
            st.dataframe(timing_df, width="stretch", hide_index=True)

        with m_right:
            st.plotly_chart(render_confusion_matrix(ev["confusion_matrix"]), width="stretch")

        st.markdown("---")
        st.markdown("#### Batch File Scoring (Upload `.csv` or `.parquet`)")
        uploaded = st.file_uploader("Upload sensor batch file", type=["csv", "parquet"])
        scorer_mode = st.radio(
            "Scoring Engine",
            options=["fast", "spark"],
            horizontal=True,
            help="'fast' uses vectorized GaussianNB params (<5ms); 'spark' invokes the saved Spark PipelineModel.",
        )
        if uploaded is not None and st.button("Run Batch File Inference", type="primary"):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), "application/octet-stream")}
                resp = requests.post(
                    f"{api_url.rstrip('/')}/api/predict/file",
                    params={"scorer": scorer_mode},
                    files=files,
                    timeout=120.0,
                )
                if resp.status_code != 200:
                    st.error(f"Batch inference failed ({resp.status_code}): {resp.text}")
                else:
                    out = resp.json()
                    s = out["summary"]
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Records Scored", f"{s['total_records']:,}")
                    b2.metric("Anomalies Detected", f"{s['anomaly_count']:,}")
                    b3.metric("Anomaly Rate", f"{s['anomaly_rate_pct']:.2f}%")
                    b4.metric("Latency", f"{s['inference_ms']:.1f} ms")
                    st.dataframe(pd.DataFrame(out["predictions"]), width="stretch", hide_index=True)
            except requests.RequestException as exc:
                st.error(f"Could not reach FastAPI backend at `{api_url}`: {exc}")


if __name__ == "__main__":
    main()
