import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HeartGuard AI · Early Disease Detection",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(12px);
    border-right: 1px solid rgba(255,255,255,0.1);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

.card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 20px;
    backdrop-filter: blur(10px);
}

.section-title {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 14px;
}

.hero { text-align: center; padding: 40px 20px 24px; }
.hero h1 {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #f472b6, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}
.hero p { color: #94a3b8; font-size: 1.05rem; max-width: 560px; margin: 0 auto; }

.metric-badge {
    display: inline-block;
    background: rgba(167,139,250,0.15);
    border: 1px solid rgba(167,139,250,0.35);
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 0.82rem;
    color: #c4b5fd;
    font-weight: 500;
    margin: 4px;
}

.result-danger {
    background: linear-gradient(135deg, rgba(239,68,68,0.18), rgba(185,28,28,0.12));
    border: 1px solid rgba(239,68,68,0.45);
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    animation: pulse-red 2s infinite;
}
.result-safe {
    background: linear-gradient(135deg, rgba(34,197,94,0.18), rgba(21,128,61,0.12));
    border: 1px solid rgba(34,197,94,0.45);
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    animation: pulse-green 2s infinite;
}
@keyframes pulse-red {
    0%,100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.3); }
    50%      { box-shadow: 0 0 24px 6px rgba(239,68,68,0.15); }
}
@keyframes pulse-green {
    0%,100% { box-shadow: 0 0 0 0 rgba(34,197,94,0.3); }
    50%      { box-shadow: 0 0 24px 6px rgba(34,197,94,0.15); }
}

.risk-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 999px;
    height: 12px;
    overflow: hidden;
    margin: 10px 0;
}
.risk-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 1s ease;
}

.tip {
    background: rgba(255,255,255,0.05);
    border-left: 3px solid #a78bfa;
    border-radius: 0 10px 10px 0;
    padding: 10px 16px;
    margin: 8px 0;
    font-size: 0.88rem;
    color: #cbd5e1;
}

[data-testid="stNumberInput"] label,
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label {
    color: #e2e8f0 !important;
    font-weight: 500;
    font-size: 0.9rem;
}
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #6d28d9);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 14px 36px;
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    width: 100%;
    transition: all 0.25s ease;
    cursor: pointer;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #8b5cf6, #7c3aed);
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(124,58,237,0.45);
}
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 14px 18px;
}
div[data-testid="stMetric"] * { color: #e2e8f0 !important; }

hr { border-color: rgba(255,255,255,0.1) !important; }

.disclaimer {
    font-size: 0.78rem;
    color: #64748b;
    text-align: center;
    padding: 12px 0 4px;
}
</style>
""", unsafe_allow_html=True)

# ── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("xgb_best_model.pkl")

model = load_model()

# ── Hard-coded scaler statistics (computed from X_train, random_state=42) ────
# Avoids loading preprocessor.pkl which is version-sensitive.
# Columns: age, ap_hi, ap_lo, height, weight, BMI,
#          pulse_pressure, mean_arterial_pressure, age_x_cholesterol, bmi_x_ap_hi
_SCALER_MEANS = np.array([
    53.2965726679713,    # age (years)
    127.59166666666667,  # ap_hi
    82.96897619047618,   # ap_lo
    164.37880952380954,  # height
    74.17407690476189,   # weight
    27.500239408033014,  # BMI
    44.62269047619048,   # pulse_pressure
    97.84320634920634,   # mean_arterial_pressure
    73.56941552511417,   # age_x_cholesterol
    3534.2399809776784,  # bmi_x_ap_hi
])
_SCALER_STDS = np.array([
    6.765929247656158,   # age
    19.083397847676352,  # ap_hi
    16.846854006139992,  # ap_lo
    8.001492629319369,   # height
    14.342539618388301,  # weight
    5.375559390516151,   # BMI
    13.510938933196908,  # pulse_pressure
    16.432813439883404,  # mean_arterial_pressure
    40.06850456731799,   # age_x_cholesterol
    995.3285739999199,   # bmi_x_ap_hi
])

# ── Feature engineering & preprocessing ──────────────────────────────────────
def compute_bmi(weight_kg: float, height_cm: float) -> float:
    if height_cm <= 0:
        return 0.0
    return round(weight_kg / (height_cm / 100) ** 2, 1)

def bmi_category(bmi: float):
    if bmi < 18.5:  return "Underweight", "🔵"
    elif bmi < 25:  return "Normal",      "🟢"
    elif bmi < 30:  return "Overweight",  "🟡"
    else:           return "Obese",       "🔴"

def bp_category(systolic: float, diastolic: float):
    if systolic < 120 and diastolic < 80:    return "Normal",       "🟢"
    elif systolic < 130 and diastolic < 80:  return "Elevated",     "🟡"
    elif systolic < 140 or diastolic < 90:   return "High Stage 1", "🟠"
    else:                                    return "High Stage 2", "🔴"

def _hypertension_stage(sbp: float, dbp: float) -> int:
    if sbp < 120 and dbp < 80:                       return 0
    if 120 <= sbp <= 129 and dbp < 80:               return 1
    if (130 <= sbp <= 139) or (80 <= dbp <= 89):     return 2
    return 3

def _bmi_cat(bmi: float) -> int:
    if bmi < 18.5:  return 0
    elif bmi < 25:  return 1
    elif bmi < 30:  return 2
    else:           return 3

def _age_group(age_yrs: float) -> int:
    if age_yrs < 40:    return 0
    elif age_yrs < 45:  return 1
    elif age_yrs < 50:  return 2
    elif age_yrs < 55:  return 3
    elif age_yrs < 60:  return 4
    else:               return 5

def risk_factor_count(smoke, alco, active_flag, bmi, cholesterol_int, glucose_int) -> int:
    """cholesterol_int and glucose_int are the numeric values (1/2/3), not label strings."""
    count = 0
    if smoke          == "Yes": count += 1
    if alco           == "Yes": count += 1
    if active_flag    == "No":  count += 1
    if bmi            >= 30:    count += 1
    if cholesterol_int > 1:     count += 1
    if glucose_int     > 1:     count += 1
    return count

def build_model_input(age_yrs, weight, height, ap_hi, ap_lo,
                      cholesterol, glucose, smoke, alco, active, gender) -> np.ndarray:
    """
    Replicates the full training pipeline in pure Python/NumPy.
    Returns a (1, 19) array ready for model.predict().

    ColumnTransformer output order:
      [0-9]  StandardScaler on continuous cols
      [10-18] passthrough (integer) cols
    """
    # Clip to training bounds
    ap_hi  = float(np.clip(ap_hi,  70,  250))
    ap_lo  = float(np.clip(ap_lo,  40,  200))
    height = float(np.clip(height, 120, 220))
    weight = float(np.clip(weight, 30,  200))
    if ap_hi < ap_lo:
        ap_hi = ap_lo

    bmi               = weight / (height / 100) ** 2
    pulse_pressure    = ap_hi - ap_lo
    mean_art_pressure = ap_lo + pulse_pressure / 3.0
    hyp_stage         = _hypertension_stage(ap_hi, ap_lo)
    bmi_cat_val       = _bmi_cat(bmi)
    age_grp           = _age_group(age_yrs)
    age_x_chol        = age_yrs * cholesterol
    bmi_x_ap_hi       = bmi * ap_hi

    # Continuous columns (will be scaled)
    continuous = np.array([
        age_yrs, ap_hi, ap_lo, height, weight, bmi,
        pulse_pressure, mean_art_pressure, age_x_chol, bmi_x_ap_hi,
    ], dtype=float)

    # Passthrough columns (integer, unchanged)
    passthrough = np.array([
        int(active == "Yes"),   # active
        int(alco == "Yes"),     # alco
        int(cholesterol),       # cholesterol
        int(gender),            # gender
        int(glucose),           # gluc
        int(smoke == "Yes"),    # smoke
        hyp_stage,              # hypertension_stage
        bmi_cat_val,            # bmi_category
        age_grp,                # age_group
    ], dtype=float)

    scaled = (continuous - _SCALER_MEANS) / _SCALER_STDS
    return np.hstack([scaled, passthrough]).reshape(1, -1)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## HeartGuard AI")
    st.markdown("---")
    st.markdown("""
**About this tool**

HeartGuard AI uses a machine learning model trained on cardiovascular health data to estimate your risk of heart disease.

It analyses **18 clinical and lifestyle indicators** to generate a personalised risk assessment.
""")
    st.markdown("---")
    st.markdown("### Model Info")
    st.markdown("""
<span class='metric-badge'>Algorithm: XGBoost</span>
<span class='metric-badge'>Accuracy: 72.86%</span>
<span class='metric-badge'>ROC-AUC: 79.55%</span>
<span class='metric-badge'>Precision: 75.18%</span>
<span class='metric-badge'>Recall: 67.40%</span>
<span class='metric-badge'>F1-Score: 71.08%</span>
<span class='metric-badge'>Features: 19</span>
""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
<div class='disclaimer'>
This tool is for <b>informational purposes only</b>. Not a medical diagnosis.
Always consult a qualified healthcare professional.
</div>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <h1>HeartGuard AI</h1>
    <p>Enter your health details below for an instant, AI-powered cardiovascular risk assessment.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Input form ────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    # ── Personal Info ──
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<p class='section-title'>Personal Information</p>", unsafe_allow_html=True)

    age = st.number_input("Age (years)", min_value=18, max_value=100, value=45, step=1,
                          help="Training data covers ages 29–65. Predictions outside that range are extrapolations.")

    c1, c2 = st.columns(2)
    with c1:
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=75.0, step=0.5)
    with c2:
        height = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0, step=0.5)

    gender_label = st.selectbox("Biological Sex", ["Female (1)", "Male (2)"])
    gender = 1 if "Female" in gender_label else 2

    bmi = compute_bmi(weight, height)
    bmi_cat, bmi_icon = bmi_category(bmi)
    st.markdown(f"""
    <div style='background:rgba(255,255,255,0.04);border-radius:10px;padding:10px 16px;margin-top:4px;'>
        <span style='color:#94a3b8;font-size:0.85rem;'>Calculated BMI: </span>
        <span style='color:#e2e8f0;font-weight:600;font-size:1rem;'>{bmi}</span>
        <span style='margin-left:8px;'>{bmi_icon} <span style='color:#94a3b8;font-size:0.85rem;'>{bmi_cat}</span></span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Lifestyle ──
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<p class='section-title'>Lifestyle Factors</p>", unsafe_allow_html=True)

    c3, c4, c5 = st.columns(3)
    with c3:
        smoke_label  = st.selectbox("Smoker",            ["No", "Yes"])
    with c4:
        alco_label   = st.selectbox("Alcohol use",       ["No", "Yes"])
    with c5:
        active_label = st.selectbox("Physically active", ["Yes", "No"])

    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    # ── Blood Pressure ──
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<p class='section-title'>Blood Pressure</p>", unsafe_allow_html=True)

    ap_hi = st.slider("Systolic BP (mmHg)",  min_value=70,  max_value=250, value=120, step=1)
    ap_lo = st.slider("Diastolic BP (mmHg)", min_value=40,  max_value=200, value=80,  step=1)

    bp_cat, bp_icon = bp_category(ap_hi, ap_lo)
    st.markdown(f"""
    <div style='background:rgba(255,255,255,0.04);border-radius:10px;padding:10px 16px;margin-top:4px;'>
        <span style='color:#94a3b8;font-size:0.85rem;'>BP Status: </span>
        <span style='color:#e2e8f0;font-weight:600;'>{ap_hi}/{ap_lo} mmHg</span>
        <span style='margin-left:8px;'>{bp_icon} <span style='color:#94a3b8;font-size:0.85rem;'>{bp_cat}</span></span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Lab Values ──
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<p class='section-title'>Lab Values</p>", unsafe_allow_html=True)

    chol_options = {
        "Normal (< 200 mg/dL)":             1,
        "Above Normal (200–239 mg/dL)":      2,
        "Well Above Normal (≥ 240 mg/dL)":   3,
    }
    gluc_options = {
        "Normal (< 100 mg/dL)":             1,
        "Above Normal (100–125 mg/dL)":      2,
        "Well Above Normal (≥ 126 mg/dL)":   3,
    }

    chol_label = st.selectbox("Cholesterol Level", list(chol_options.keys()))
    gluc_label = st.selectbox("Glucose Level",     list(gluc_options.keys()))

    cholesterol = chol_options[chol_label]
    glucose     = gluc_options[gluc_label]
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Modifiable risk-factor summary ──
    rf_count = risk_factor_count(smoke_label, alco_label, active_label, bmi, cholesterol, glucose)
    rf_pct   = int((rf_count / 6) * 100)
    rf_color = "#22c55e" if rf_count <= 1 else ("#f59e0b" if rf_count <= 3 else "#ef4444")

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<p class='section-title'>Modifiable Risk Factors</p>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='color:#e2e8f0;font-size:0.92rem;margin-bottom:6px;'>
        <b>{rf_count} of 6</b> modifiable risk factors detected
    </div>
    <div class='risk-bar-bg'>
        <div class='risk-bar-fill' style='width:{rf_pct}%;background:{rf_color};'></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ── Predict button ────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    predict_clicked = st.button("Analyse My Risk", use_container_width=True)

# ── Prediction + results ──────────────────────────────────────────────────────
if predict_clicked:
    # Validate BP
    if ap_hi <= ap_lo:
        st.error("Systolic BP must be greater than Diastolic BP. Please check your values.")
        st.stop()

    # Warn if age is outside training range
    if age < 29 or age > 65:
        st.warning(f"Age {age} is outside the model's training range (29–65 years). The prediction is an extrapolation and may be less reliable.")

    # Build preprocessed input array (pure Python, no .pkl needed)
    X = build_model_input(
        age_yrs=float(age),
        weight=weight,
        height=height,
        ap_hi=ap_hi,
        ap_lo=ap_lo,
        cholesterol=cholesterol,
        glucose=glucose,
        smoke=smoke_label,
        alco=alco_label,
        active=active_label,
        gender=gender,
    )

    # Use saved threshold (0.51) from model_metadata.json instead of default 0.5
    THRESHOLD = 0.51
    prob_disease = None
    try:
        proba        = model.predict_proba(X)
        prob_disease = round(float(proba[0][1]) * 100, 1)
        prediction   = np.array([1 if proba[0][1] >= THRESHOLD else 0])
    except Exception:
        prediction = model.predict(X)

    st.markdown("---")
    st.markdown("### Your Risk Assessment")

    res_col1, res_col2 = st.columns([1.2, 1], gap="large")

    with res_col1:
        if prediction[0] == 1:
            st.markdown("""
            <div class='result-danger'>
                <div style='font-size:3.5rem;'>❤</div>
                <div style='font-size:1.6rem;font-weight:700;color:#fca5a5;margin:8px 0;'>Elevated Risk Detected</div>
                <div style='color:#fecaca;font-size:0.95rem;'>
                    The model indicates potential signs of cardiovascular risk.<br>
                    <b>Please consult a cardiologist for a thorough evaluation.</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class='result-safe'>
                <div style='font-size:3.5rem;'>💚</div>
                <div style='font-size:1.6rem;font-weight:700;color:#86efac;margin:8px 0;'>Low Risk - Looking Good!</div>
                <div style='color:#bbf7d0;font-size:0.95rem;'>
                    No significant cardiovascular risk indicators were detected.<br>
                    <b>Keep up your healthy habits and schedule regular check-ups.</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

        if prob_disease is not None:
            bar_color = "#ef4444" if prob_disease >= 50 else "#22c55e"
            st.markdown(f"""
            <div style='margin-top:18px;'>
                <div style='color:#94a3b8;font-size:0.85rem;margin-bottom:4px;'>Model confidence — disease probability</div>
                <div class='risk-bar-bg'>
                    <div class='risk-bar-fill' style='width:{prob_disease}%;background:{bar_color};'></div>
                </div>
                <div style='color:#e2e8f0;font-weight:600;font-size:0.9rem;'>{prob_disease}%</div>
            </div>
            """, unsafe_allow_html=True)

    with res_col2:
        st.markdown("#### Your Health Summary")
        m1, m2 = st.columns(2)
        m1.metric("BMI",            f"{bmi}",           bmi_cat)
        m2.metric("Blood Pressure", f"{ap_hi}/{ap_lo}", bp_cat)

        m3, m4 = st.columns(2)
        m3.metric("Age",          f"{age} yrs")
        m4.metric("Risk Factors", f"{rf_count}/6")

        st.markdown("#### Personalised Tips")
        if smoke_label == "Yes":
            st.markdown("<div class='tip'>Quitting smoking can cut your heart risk by up to 50% within a year.</div>", unsafe_allow_html=True)
        if alco_label == "Yes":
            st.markdown("<div class='tip'>Limiting alcohol to moderate levels lowers blood pressure significantly.</div>", unsafe_allow_html=True)
        if active_label == "No":
            st.markdown("<div class='tip'>30 minutes of moderate exercise 5 days a week significantly reduces CVD risk.</div>", unsafe_allow_html=True)
        if bmi >= 25:
            st.markdown(f"<div class='tip'>Your BMI is {bmi} ({bmi_cat}). A healthy BMI (18.5–24.9) protects your heart.</div>", unsafe_allow_html=True)
        if cholesterol > 1:
            st.markdown("<div class='tip'>Elevated cholesterol? A diet low in saturated fat and rich in fibre can help.</div>", unsafe_allow_html=True)
        if glucose > 1:
            st.markdown("<div class='tip'>High glucose levels increase risk. Reduce refined sugars and carbohydrates.</div>", unsafe_allow_html=True)
        if ap_hi >= 130:
            st.markdown("<div class='tip'>Your BP is above optimal. Reduce sodium, manage stress, and seek medical advice.</div>", unsafe_allow_html=True)
        if rf_count == 0 and prediction[0] == 0:
            st.markdown("<div class='tip'>Great job! No modifiable risk factors found. Keep maintaining your lifestyle.</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='disclaimer'>
        AI-generated estimate (~73% accurate). This is <b>not a medical diagnosis</b>.
        Always seek advice from a qualified healthcare provider.
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#475569;font-size:0.8rem;padding:10px 0 20px;'>
    Built with Streamlit · XGBoost Classifier · HeartGuard AI v3.0
</div>
""", unsafe_allow_html=True)
