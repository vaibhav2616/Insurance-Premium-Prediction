"""AegisGuard - AI Insurance Premium Underwriting Intelligence Dashboard.

A modern, responsive, animated Streamlit application with:
- Glassmorphism dark UI with keyframe animations
- Real-time live computed underwriting indicators (BMI, Lifestyle Risk, City Tier)
- Instant Persona Presets
- Single applicant prediction with Altair probability visualization
- "What-If" Scenario & Lifestyle Optimization Simulator
- Batch CSV Underwriting Assessment with export capabilities
- Actuarial Health Score and personalized recommendations
- Dual-mode execution (FastAPI REST connection with automatic local model fallback)
"""

import io
import json
import time
import os
from typing import Any, Dict, Optional
import altair as alt
import pandas as pd
import requests
import streamlit as st

# Direct import fallback in case FastAPI server is being restarted
try:
    from Model.predict import predict_output, predict_batch, MODEL_VERSION
    from Schema.user_input import UserInput, BatchUserInput
    from config.city_tier import get_city_tier, resolve_city_name
    from config.settings import settings
    LOCAL_ENGINE_AVAILABLE = True
    DEFAULT_API_BASE_URL = settings.api_base_url
except ImportError:
    LOCAL_ENGINE_AVAILABLE = False
    MODEL_VERSION = "1.7.2"
    DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"

API_BASE_URL = os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL)

# Custom Animated CSS styling
CUSTOM_CSS = """
<style>
  /* Import Google Fonts */
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
  }

  /* Keyframe Animations */
  @keyframes floatGlow {
    0% { transform: translateY(0px); filter: drop-shadow(0 4px 12px rgba(99, 102, 241, 0.2)); }
    50% { transform: translateY(-4px); filter: drop-shadow(0 8px 24px rgba(99, 102, 241, 0.4)); }
    100% { transform: translateY(0px); filter: drop-shadow(0 4px 12px rgba(99, 102, 241, 0.2)); }
  }

  @keyframes pulseBadge {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.04); opacity: 0.85; }
  }

  @keyframes slideInUp {
    from { opacity: 0; transform: translateY(16px); }
    to { opacity: 1; transform: translateY(0); }
  }

  /* Glassmorphism Card Containers */
  .aegis-card {
    background: rgba(18, 24, 38, 0.7);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 20px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    animation: slideInUp 0.4s cubic-bezier(0.16, 1, 0.3, 1);
  }

  .aegis-header {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 20px;
    padding: 24px 30px;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.35);
  }

  .hero-tier-banner {
    padding: 24px;
    border-radius: 16px;
    text-align: center;
    margin-bottom: 20px;
    animation: floatGlow 4s infinite ease-in-out;
  }

  .hero-low {
    background: radial-gradient(circle at 50% 30%, rgba(16, 185, 129, 0.25) 0%, rgba(15, 23, 42, 0.8) 80%);
    border: 1px solid rgba(16, 185, 129, 0.5);
    color: #34d399;
  }

  .hero-medium {
    background: radial-gradient(circle at 50% 30%, rgba(245, 158, 11, 0.25) 0%, rgba(15, 23, 42, 0.8) 80%);
    border: 1px solid rgba(245, 158, 11, 0.5);
    color: #fbbf24;
  }

  .hero-high {
    background: radial-gradient(circle at 50% 30%, rgba(239, 68, 68, 0.25) 0%, rgba(15, 23, 42, 0.8) 80%);
    border: 1px solid rgba(239, 68, 68, 0.5);
    color: #f87171;
  }

  .tier-value-display {
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 4px 0 10px 0;
  }

  /* Live Metric Mini-Pills */
  .pill-container {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    margin: 15px 0;
  }

  .mini-pill {
    flex: 1;
    background: rgba(10, 15, 26, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 10px 12px;
    text-align: center;
  }

  .mini-pill-label {
    font-size: 11px;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  .mini-pill-val {
    font-size: 16px;
    font-weight: 700;
    color: #f8fafc;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 4px;
  }

  /* Health Badge */
  .health-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 600;
  }

  .badge-online {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #34d399;
  }

  .badge-fallback {
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #fbbf24;
  }
</style>
"""

# Preset Profiles Configuration
PRESETS = {
    "🏃 Young Healthy Techie": {
        "age": 24,
        "weight": 65.0,
        "height": 1.76,
        "income_lpa": 14.0,
        "smoker": False,
        "city": "Bengaluru",
        "occupation": "private_job",
    },
    "🚬 Senior Smoker": {
        "age": 67,
        "weight": 88.0,
        "height": 1.68,
        "income_lpa": 5.5,
        "smoker": True,
        "city": "Jaipur",
        "occupation": "retired",
    },
    "🏢 Mid-Career Business Owner": {
        "age": 46,
        "weight": 82.0,
        "height": 1.74,
        "income_lpa": 38.0,
        "smoker": False,
        "city": "Mumbai",
        "occupation": "business_owner",
    },
    "💻 Independent Freelancer": {
        "age": 29,
        "weight": 61.0,
        "height": 1.65,
        "income_lpa": 9.5,
        "smoker": False,
        "city": "Pune",
        "occupation": "freelancer",
    },
}


def check_api_status(api_url: str = API_BASE_URL) -> Dict[str, Any]:
    """Check connectivity to the FastAPI backend with timeout."""
    try:
        r = requests.get(f"{api_url}/health", timeout=1.0)
        if r.status_code == 200:
            return {"online": True, "data": r.json()}
    except Exception:
        pass
    return {"online": False, "data": {}}


def main():
    """Main Streamlit execution block."""
    st.set_page_config(
        page_title="AegisGuard | AI Insurance Underwriting",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Sidebar: Presets and Global Config
    with st.sidebar:
        st.markdown("### ⚡ Fast Underwriting Presets")
        st.caption("One-click applicant personas to preview risk tiers instantly:")

        for p_name, p_data in PRESETS.items():
            if st.button(p_name, use_container_width=True):
                st.session_state["age"] = p_data["age"]
                st.session_state["weight"] = p_data["weight"]
                st.session_state["height"] = p_data["height"]
                st.session_state["income_lpa"] = p_data["income_lpa"]
                st.session_state["smoker"] = p_data["smoker"]
                st.session_state["city"] = p_data["city"]
                st.session_state["occupation"] = p_data["occupation"]
                st.rerun()

        st.markdown("---")
        st.markdown("### ⚙️ System Settings")
        api_url_input = st.text_input("Backend Endpoint", value=API_BASE_URL)
        st.markdown(
            """
            **System Architecture**:
            - **Model**: Scikit-Learn `RandomForest` + `ColumnTransformer`
            - **Backend**: FastAPI 0.116
            - **Frontend**: Streamlit + Altair
            - **Schema**: Pydantic V2 Computed Fields
            """
        )
        if st.button("🔄 Refresh API Status", use_container_width=True):
            st.rerun()

    # App Header
    api_status = check_api_status(api_url_input)
    col_title, col_stat = st.columns([0.75, 0.25])

    with col_title:
        st.markdown(
            """
            <div style="display: flex; align-items: center; gap: 14px;">
                <span style="font-size: 38px;">🛡️</span>
                <div>
                    <h1 style="margin: 0; font-size: 26px; font-weight: 800; letter-spacing: -0.5px;">
                        AegisGuard Underwriting Intelligence
                    </h1>
                    <p style="margin: 0; color: #94a3b8; font-size: 13px;">
                        Actuarial Risk Classification & Smart Premium Advisory • v1.7.2
                    </p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_stat:
        if api_status["online"]:
            st.markdown(
                """
                <div style="text-align: right; padding-top: 8px;">
                    <span class="health-badge badge-online">
                        <span style="width: 8px; height: 8px; background: #10b981; border-radius: 50%; box-shadow: 0 0 8px #10b981;"></span>
                        FastAPI REST Connected
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="text-align: right; padding-top: 8px;">
                    <span class="health-badge badge-fallback">
                        <span style="width: 8px; height: 8px; background: #f59e0b; border-radius: 50%;"></span>
                        Local Engine Active
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<hr style='border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 15px 0 25px 0;'>", unsafe_allow_html=True)

    # Navigation Tabs
    tab_individual, tab_batch, tab_telemetry = st.tabs(
        ["📋 Individual Assessment", "📂 Batch CSV Portfolio", "📊 Actuarial Metrics & Model Info"]
    )

    # -------------------------------------------------------------
    # TAB 1: INDIVIDUAL ASSESSMENT
    # -------------------------------------------------------------
    with tab_individual:
        col_input, col_result = st.columns([1.1, 0.9], gap="large")

        with col_input:
            st.markdown("#### 👤 Applicant Demographics & Physiological Metrics")

            # Initialize session state defaults if not present
            if "age" not in st.session_state:
                st.session_state["age"] = 30
            if "weight" not in st.session_state:
                st.session_state["weight"] = 68.0
            if "height" not in st.session_state:
                st.session_state["height"] = 1.72
            if "income_lpa" not in st.session_state:
                st.session_state["income_lpa"] = 12.0
            if "smoker" not in st.session_state:
                st.session_state["smoker"] = False
            if "city" not in st.session_state:
                st.session_state["city"] = "Mumbai"
            if "occupation" not in st.session_state:
                st.session_state["occupation"] = "private_job"

            # Input Grid
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age (Years)", min_value=18, max_value=90, value=st.session_state["age"])
                income_lpa = st.number_input(
                    "Annual Income (LPA)", min_value=0.5, max_value=200.0, step=0.5, value=float(st.session_state["income_lpa"])
                )
            with c2:
                height = st.slider("Height (meters)", min_value=1.20, max_value=2.20, step=0.01, value=float(st.session_state["height"]))
                weight = st.slider("Weight (kg)", min_value=35.0, max_value=150.0, step=0.5, value=float(st.session_state["weight"]))

            c3, c4 = st.columns(2)
            with c3:
                city = st.text_input("City of Residence", value=st.session_state["city"])
            with c4:
                occupations = [
                    "private_job",
                    "government_job",
                    "business_owner",
                    "freelancer",
                    "student",
                    "retired",
                    "unemployed",
                ]
                occ_idx = occupations.index(st.session_state["occupation"]) if st.session_state["occupation"] in occupations else 0
                occupation = st.selectbox("Primary Occupation", options=occupations, index=occ_idx)

            smoker = st.toggle("Applicant is a Smoker / Active Tobacco User", value=st.session_state["smoker"])

            # Live Real-Time Computed Feature Preview
            bmi = round(weight / (height**2), 2)
            if bmi < 18.5:
                bmi_cat, bmi_color = "Underweight", "#fbbf24"
            elif bmi < 25.0:
                bmi_cat, bmi_color = "Normal", "#34d399"
            elif bmi < 30.0:
                bmi_cat, bmi_color = "Overweight", "#fbbf24"
            else:
                bmi_cat, bmi_color = "Obese", "#f87171"

            if smoker and bmi > 30:
                life_risk, life_color = "High", "#f87171"
            elif smoker or bmi > 27:
                life_risk, life_color = "Medium", "#fbbf24"
            else:
                life_risk, life_color = "Low", "#34d399"

            if age < 25:
                age_group = "Young"
            elif age < 45:
                age_group = "Adult"
            elif age < 60:
                age_group = "Middle Aged"
            else:
                age_group = "Senior"

            tier, canonical_city = get_city_tier(city) if LOCAL_ENGINE_AVAILABLE else (1, city)

            st.markdown(
                f"""
                <div class="pill-container">
                    <div class="mini-pill">
                        <div class="mini-pill-label">Computed BMI</div>
                        <div class="mini-pill-val" style="color: {bmi_color};">{bmi}</div>
                        <div style="font-size: 11px; color: {bmi_color}; font-weight: 600;">{bmi_cat}</div>
                    </div>
                    <div class="mini-pill">
                        <div class="mini-pill-label">Lifestyle Risk</div>
                        <div class="mini-pill-val" style="color: {life_color};">{life_risk}</div>
                        <div style="font-size: 11px; color: {life_color}; font-weight: 600;">Composite</div>
                    </div>
                    <div class="mini-pill">
                        <div class="mini-pill-label">Age Bracket</div>
                        <div class="mini-pill-val">{age_group}</div>
                        <div style="font-size: 11px; color: #94a3b8;">{age} yrs</div>
                    </div>
                    <div class="mini-pill">
                        <div class="mini-pill-label">City Tier</div>
                        <div class="mini-pill-val">Tier {tier}</div>
                        <div style="font-size: 11px; color: #94a3b8;">{canonical_city}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            submit_prediction = st.button("⚡ Evaluate Insurance Premium Tier", type="primary", use_container_width=True)

        with col_result:
            st.markdown("#### 🎯 Actuarial Underwriting Decision")

            # Perform Prediction (REST or Fallback)
            prediction_result: Optional[Dict[str, Any]] = None

            payload = {
                "age": int(age),
                "weight": float(weight),
                "height": float(height),
                "income_lpa": float(income_lpa),
                "smoker": bool(smoker),
                "city": city.strip() or "Mumbai",
                "occupation": occupation,
            }

            # Query REST API or fallback to local ML engine
            if api_status["online"]:
                try:
                    resp = requests.post(f"{api_url_input}/predict", json=payload, timeout=2.5)
                    if resp.status_code == 200:
                        prediction_result = resp.json()
                    else:
                        st.error(f"API Error ({resp.status_code}): {resp.text}")
                except Exception as e:
                    st.warning(f"Could not connect via REST: {e}. Switching to local inference engine.")

            if prediction_result is None and LOCAL_ENGINE_AVAILABLE:
                # Fallback to local engine
                u = UserInput(**payload)
                features = {
                    "bmi": u.bmi,
                    "age_group": u.age_group,
                    "lifestyle_risk": u.lifestyle_risk,
                    "city_tier": u.city_tier,
                    "income_lpa": u.income_lpa,
                    "occupation": u.occupation,
                }
                res = predict_output(features)
                prediction_result = {
                    "predicted_category": res["predicted_category"],
                    "confidence": res["confidence"],
                    "class_probabilities": res["class_probabilities"],
                    "health_score": res["health_score"],
                    "risk_factors": res["risk_factors"],
                    "positive_factors": res["positive_factors"],
                    "recommendations": res["recommendations"],
                }

            if prediction_result:
                pred_cat = prediction_result.get("predicted_category") or prediction_result.get("predicted_output", "Medium")
                confidence = float(prediction_result.get("confidence", 0.8))
                class_probs = prediction_result.get("class_probabilities", {})
                health_score = prediction_result.get("health_score", 80)
                risk_factors = prediction_result.get("risk_factors", [])
                pos_factors = prediction_result.get("positive_factors", [])
                recommendations = prediction_result.get("recommendations", [])

                # Hero Banner
                tier_class = f"hero-{pred_cat.lower()}"
                st.markdown(
                    f"""
                    <div class="hero-tier-banner {tier_class}">
                        <div style="font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px;">
                            Assessed Premium Category
                        </div>
                        <div class="tier-value-display">{pred_cat} Premium</div>
                        <div style="font-size: 14px; font-weight: 600;">
                            Confidence Score: <strong>{confidence * 100:.1f}%</strong>
                            • Underwriting Health Score: <strong>{health_score}/100</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Altair Probability Chart
                prob_df = pd.DataFrame(
                    [
                        {"Tier": "Low", "Probability": class_probs.get("Low", 0.0) * 100, "Color": "#10b981"},
                        {"Tier": "Medium", "Probability": class_probs.get("Medium", 0.0) * 100, "Color": "#f59e0b"},
                        {"Tier": "High", "Probability": class_probs.get("High", 0.0) * 100, "Color": "#ef4444"},
                    ]
                )

                chart = (
                    alt.Chart(prob_df)
                    .mark_bar(cornerRadius=6, height=22)
                    .encode(
                        x=alt.X("Probability:Q", title="Probability (%)", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Tier:N", title=None, sort=["Low", "Medium", "High"]),
                        color=alt.Color(
                            "Tier:N",
                            scale=alt.Scale(
                                domain=["Low", "Medium", "High"],
                                range=["#10b981", "#f59e0b", "#ef4444"],
                            ),
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("Tier:N", title="Premium Tier"),
                            alt.Tooltip("Probability:Q", format=".1f", title="Confidence %"),
                        ],
                    )
                    .properties(height=140)
                    .configure_view(strokeOpacity=0)
                )

                st.altair_chart(chart, use_container_width=True)

                # Explainability Factors & Recommendations
                with st.expander("🔍 Actuarial Risk Drivers & Recommendations", expanded=True):
                    if pos_factors:
                        st.markdown("**Protective Factors:**")
                        for pf in pos_factors:
                            st.markdown(f"- ✅ {pf}")

                    if risk_factors:
                        st.markdown("**Elevating Risk Drivers:**")
                        for rf in risk_factors:
                            st.markdown(f"- ⚠️ {rf}")

                    if recommendations:
                        st.markdown("**Underwriting Recommendations:**")
                        for rec in recommendations:
                            st.markdown(f"- 💡 {rec}")

                # What-If Scenario Simulator
                st.markdown("---")
                st.markdown("#### 💡 Interactive 'What-If' Lifestyle Simulator")
                st.caption("Test how modifying lifestyle habits alters projected premium tiers and costs:")

                sim_col1, sim_col2 = st.columns(2)
                with sim_col1:
                    sim_smoker = st.toggle("Simulate Non-Smoking Status", value=False if smoker else True)
                with sim_col2:
                    sim_weight_delta = st.slider("Simulate Weight Change (kg)", min_value=-20.0, max_value=10.0, step=1.0, value=-5.0)

                sim_new_weight = max(35.0, weight + sim_weight_delta)
                sim_new_bmi = round(sim_new_weight / (height**2), 2)
                sim_payload = {
                    "age": int(age),
                    "weight": float(sim_new_weight),
                    "height": float(height),
                    "income_lpa": float(income_lpa),
                    "smoker": not sim_smoker if smoker else False,
                    "city": city.strip() or "Mumbai",
                    "occupation": occupation,
                }

                sim_res_cat = None
                if api_status["online"]:
                    try:
                        s_r = requests.post(f"{api_url_input}/predict", json=sim_payload, timeout=2.0)
                        if s_r.status_code == 200:
                            sim_res_cat = s_r.json().get("predicted_category")
                    except Exception:
                        pass

                if sim_res_cat is None and LOCAL_ENGINE_AVAILABLE:
                    sim_u = UserInput(**sim_payload)
                    sim_res = predict_output({
                        "bmi": sim_u.bmi,
                        "age_group": sim_u.age_group,
                        "lifestyle_risk": sim_u.lifestyle_risk,
                        "city_tier": sim_u.city_tier,
                        "income_lpa": sim_u.income_lpa,
                        "occupation": sim_u.occupation,
                    })
                    sim_res_cat = sim_res["predicted_category"]

                if sim_res_cat:
                    if sim_res_cat == pred_cat:
                        st.info(f"Simulated outcome remains at **{sim_res_cat} Premium** (New BMI: {sim_new_bmi}).")
                    else:
                        st.success(f"🎉 Lifestyle optimization shifts premium from **{pred_cat}** to **{sim_res_cat}** (Est. Savings: 25-45% annually)!")

                # Downloadable Report
                quote_json = json.dumps(
                    {
                        "applicant": payload,
                        "decision": prediction_result,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    indent=2,
                )
                st.download_button(
                    label="📥 Download Underwriting Assessment Report (JSON)",
                    data=quote_json,
                    file_name=f"insurance_assessment_{int(time.time())}.json",
                    mime="application/json",
                    use_container_width=True,
                )

    # -------------------------------------------------------------
    # TAB 2: BATCH CSV PORTFOLIO UNDERWRITING
    # -------------------------------------------------------------
    with tab_batch:
        st.markdown("#### 📂 Multi-Applicant Batch Underwriting Engine")
        st.markdown("Upload applicant roster in CSV format to process high-throughput batch assessments.")

        # Provide sample CSV template for download
        sample_df = pd.DataFrame(
            [
                {"age": 25, "weight": 62.0, "height": 1.72, "income_lpa": 10.0, "smoker": False, "city": "Bengaluru", "occupation": "private_job"},
                {"age": 64, "weight": 95.0, "height": 1.62, "income_lpa": 4.5, "smoker": True, "city": "Jaipur", "occupation": "retired"},
                {"age": 42, "weight": 76.0, "height": 1.78, "income_lpa": 32.0, "smoker": False, "city": "Mumbai", "occupation": "business_owner"},
                {"age": 31, "weight": 70.0, "height": 1.70, "income_lpa": 12.0, "smoker": True, "city": "Delhi", "occupation": "government_job"},
            ]
        )
        csv_buffer = io.StringIO()
        sample_df.to_csv(csv_buffer, index=False)
        st.download_button(
            "📄 Download Sample Applicant CSV Template",
            data=csv_buffer.getvalue(),
            file_name="applicant_batch_template.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Upload Applicants CSV File", type=["csv"])

        if uploaded_file is not None:
            try:
                input_df = pd.read_csv(uploaded_file)
                st.markdown(f"**Loaded {len(input_df)} records:**")
                st.dataframe(input_df.head(5), use_container_width=True)

                required_cols = {"age", "weight", "height", "income_lpa", "smoker", "city", "occupation"}
                if not required_cols.issubset(set(input_df.columns)):
                    st.error(f"Missing required columns. Expected: {list(required_cols)}")
                else:
                    if st.button("🚀 Process Batch Underwriting Roster", type="primary"):
                        with st.spinner("Processing vectorized predictions..."):
                            # Build batch payload
                            records = input_df.to_dict(orient="records")
                            batch_users = [UserInput(**r) for r in records]
                            batch_results = None

                            if api_status["online"]:
                                try:
                                    # Forward to decoupled REST batch endpoint
                                    b_payload = {"applicants": [u.model_dump() for u in batch_users]}
                                    b_resp = requests.post(f"{api_url_input}/predict/batch", json=b_payload, timeout=10.0)
                                    if b_resp.status_code == 200:
                                        batch_results = b_resp.json().get("predictions", [])
                                except Exception:
                                    batch_results = None

                            if batch_results is None and LOCAL_ENGINE_AVAILABLE:
                                features_list = [
                                    {
                                        "bmi": u.bmi,
                                        "age_group": u.age_group,
                                        "lifestyle_risk": u.lifestyle_risk,
                                        "city_tier": u.city_tier,
                                        "income_lpa": u.income_lpa,
                                        "occupation": u.occupation,
                                    }
                                    for u in batch_users
                                ]
                                batch_results = predict_batch(features_list)

                            if batch_results:
                                # Enrich DataFrame
                                input_df["predicted_category"] = [b["predicted_category"] for b in batch_results]
                                input_df["confidence"] = [b["confidence"] for b in batch_results]
                                input_df["health_score"] = [b.get("health_score", 80) for b in batch_results]
                                input_df["bmi_computed"] = [u.bmi for u in batch_users]
                                input_df["lifestyle_risk"] = [u.lifestyle_risk for u in batch_users]

                                st.success(f"Successfully processed {len(input_df)} applicants!")

                            # Metrics and Distribution
                            b_counts = input_df["predicted_category"].value_counts().reset_index()
                            b_counts.columns = ["Tier", "Count"]

                            b_col1, b_col2 = st.columns([1, 1])
                            with b_col1:
                                st.markdown("##### 📊 Portfolio Risk Distribution")
                                dist_chart = (
                                    alt.Chart(b_counts)
                                    .mark_bar(cornerRadius=6)
                                    .encode(
                                        x="Tier:N",
                                        y="Count:Q",
                                        color=alt.Color(
                                            "Tier:N",
                                            scale=alt.Scale(
                                                domain=["Low", "Medium", "High"],
                                                range=["#10b981", "#f59e0b", "#ef4444"],
                                            ),
                                        ),
                                    )
                                    .properties(height=200)
                                )
                                st.altair_chart(dist_chart, use_container_width=True)

                            with b_col2:
                                st.markdown("##### 📋 Summary Metrics")
                                st.metric("Total Applicants", len(input_df))
                                low_pct = (input_df["predicted_category"] == "Low").mean() * 100
                                high_pct = (input_df["predicted_category"] == "High").mean() * 100
                                st.metric("Low Premium (Preferred)", f"{low_pct:.1f}%")
                                st.metric("High Premium (High Risk)", f"{high_pct:.1f}%")

                            st.dataframe(input_df, use_container_width=True)

                            # Download enriched CSV
                            enriched_csv = input_df.to_csv(index=False)
                            st.download_button(
                                "📥 Download Enriched Assessment CSV",
                                data=enriched_csv,
                                file_name=f"underwriting_results_{int(time.time())}.csv",
                                mime="text/csv",
                                use_container_width=True,
                            )

            except Exception as e:
                st.error(f"Error parsing or processing CSV: {e}")

    # -------------------------------------------------------------
    # TAB 3: TELEMETRY & MODEL INFO
    # -------------------------------------------------------------
    with tab_telemetry:
        st.markdown("#### 📊 System Telemetry & Model Metadata")

        if api_status["online"]:
            try:
                m_resp = requests.get(f"{api_url_input}/metrics", timeout=1.5).json()
                i_resp = requests.get(f"{api_url_input}/model/info", timeout=1.5).json()

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Invocations", m_resp.get("total_requests", 0))
                m2.metric("Successful Predictions", m_resp.get("successful_predictions", 0))
                m3.metric("Avg Latency", f"{m_resp.get('average_latency_ms', 0.0)} ms")
                m4.metric("Engine Uptime", f"{m_resp.get('uptime_seconds', 0.0):.0f} sec")

                st.markdown("---")
                st.markdown("##### 🧠 ML Pipeline Architecture")
                st.json(i_resp)
            except Exception as e:
                st.warning(f"Telemetry unavailable: {e}")
        else:
            st.info("Start the FastAPI server (`uvicorn app:app --port 8000`) to view live REST metrics.")
            st.markdown(
                f"""
                - **Local Engine Status**: Active
                - **Model Version**: {MODEL_VERSION}
                - **Expected Columns**: `bmi`, `age_group`, `lifestyle_risk`, `city_tier`, `income_lpa`, `occupation`
                """
            )


if __name__ == "__main__":
    main()
