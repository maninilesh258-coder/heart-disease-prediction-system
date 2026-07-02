"""
Cardiovascular Risk Prediction System
Interactive clinical decision-support demo built on a tuned Random Forest classifier.

Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Cardiovascular Risk Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Custom styling
# ------------------------------------------------------------------
st.markdown("""
<style>
    html, body, [class*="css"]  { font-family: 'Segoe UI', 'Helvetica Neue', sans-serif; }
    .main-header {
        font-size: 2.1rem; font-weight: 700; color: #0B3954;
        margin-bottom: 0px;
    }
    .sub-header { color: #5A6B7B; font-size: 1.0rem; margin-top: 0px; }
    .metric-card {
        background: #F4F8FA; border-radius: 10px; padding: 18px 20px;
        border-left: 5px solid #0B3954;
    }
    .risk-high {
        background: #FDECEA; border-left: 6px solid #C0392B; padding: 22px;
        border-radius: 10px; color: #7B241C;
    }
    .risk-low {
        background: #EAFBEE; border-left: 6px solid #1E8449; padding: 22px;
        border-radius: 10px; color: #145A32;
    }
    .footer-note { color: #8A99A8; font-size: 0.8rem; margin-top: 30px; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Load model artifacts
# ------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "heart_disease_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    return model, scaler, feature_names

model, scaler, feature_names = load_artifacts()

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown('<p class="main-header">🫀 Cardiovascular Risk Prediction System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">ML-powered clinical decision-support demo — '
    'tuned Random Forest classifier, 91.2% ROC-AUC on held-out test data</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ------------------------------------------------------------------
# Sidebar — patient inputs
# ------------------------------------------------------------------
st.sidebar.header("Patient Clinical Data")

age = st.sidebar.slider("Age", 20, 90, 54)
sex = st.sidebar.radio("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
cp = st.sidebar.selectbox(
    "Chest Pain Type", options=[0, 1, 2, 3],
    format_func=lambda x: {0: "Typical Angina", 1: "Atypical Angina",
                            2: "Non-anginal Pain", 3: "Asymptomatic"}[x]
)
trestbps = st.sidebar.slider("Resting Blood Pressure (mm Hg)", 80, 200, 130)
chol = st.sidebar.slider("Serum Cholesterol (mg/dl)", 100, 600, 246)
fbs = st.sidebar.radio("Fasting Blood Sugar > 120 mg/dl", options=[1, 0], format_func=lambda x: "Yes" if x else "No")
restecg = st.sidebar.selectbox(
    "Resting ECG Result", options=[0, 1, 2],
    format_func=lambda x: {0: "Normal", 1: "ST-T Abnormality", 2: "Left Ventricular Hypertrophy"}[x]
)
thalach = st.sidebar.slider("Max Heart Rate Achieved", 60, 220, 150)
exang = st.sidebar.radio("Exercise-Induced Angina", options=[1, 0], format_func=lambda x: "Yes" if x else "No")
oldpeak = st.sidebar.slider("ST Depression (oldpeak)", 0.0, 6.5, 1.0, step=0.1)
slope = st.sidebar.selectbox(
    "Slope of Peak Exercise ST Segment", options=[0, 1, 2],
    format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x]
)
ca = st.sidebar.selectbox("Major Vessels Colored by Fluoroscopy", options=[0, 1, 2, 3, 4])
thal = st.sidebar.selectbox(
    "Thalassemia", options=[0, 1, 2, 3],
    format_func=lambda x: {0: "Unknown", 1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"}[x]
)

predict_btn = st.sidebar.button("Run Risk Assessment", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# Main panel
# ------------------------------------------------------------------
left, right = st.columns([1.3, 1])

with left:
    st.subheader("Patient Summary")
    summary = pd.DataFrame({
        "Feature": ["Age", "Sex", "Resting BP", "Cholesterol", "Max Heart Rate", "ST Depression"],
        "Value": [age, "Male" if sex == 1 else "Female", f"{trestbps} mm Hg",
                  f"{chol} mg/dl", f"{thalach} bpm", oldpeak],
    })
    st.table(summary.set_index("Feature"))

with right:
    st.subheader("Model Info")
    st.markdown(
        """
        <div class="metric-card">
        <b>Algorithm:</b> Random Forest (tuned)<br>
        <b>Test ROC-AUC:</b> 0.912<br>
        <b>Test Recall (Disease):</b> 0.94<br>
        <b>Training data:</b> 303 patients, 13 clinical features
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

if predict_btn:
    input_dict = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }
    input_df = pd.DataFrame([input_dict])[feature_names]
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Risk Assessment Result")
    c1, c2 = st.columns([1, 1])

    with c1:
        if prediction == 1:
            st.markdown(
                f"""
                <div class="risk-high">
                <h3>⚠️ Elevated Risk — Heart Disease Indicated</h3>
                <p>Model-estimated probability: <b>{probability:.1%}</b></p>
                <p>Recommend follow-up clinical evaluation and consultation with a cardiologist.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="risk-low">
                <h3>✅ Low Risk — No Heart Disease Indicated</h3>
                <p>Model-estimated probability of disease: <b>{probability:.1%}</b></p>
                <p>Continue routine monitoring and healthy lifestyle habits.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c2:
        st.progress(float(probability))
        st.caption(f"Predicted risk probability: {probability:.1%}")

    st.info(
        "⚕️ **Disclaimer:** This tool is an educational/portfolio demonstration of a machine "
        "learning pipeline and is **not** a certified diagnostic device. Predictions should "
        "never replace evaluation by a qualified healthcare professional.",
        icon="ℹ️",
    )
else:
    st.info("Adjust the patient's clinical parameters in the sidebar, then click **Run Risk Assessment**.")

st.markdown(
    '<p class="footer-note">Cardiovascular Risk Prediction System · Built with scikit-learn & Streamlit · '
    'Portfolio project by Nilesh, Dept. of ISE, NMIT Bengaluru</p>',
    unsafe_allow_html=True,
)
