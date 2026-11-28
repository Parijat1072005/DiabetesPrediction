import base64
import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Local Background Image with Real CSS Opacity Control
# ---------------------------------------------------------
def set_bg_from_local(image_file="background.png", image_opacity=0.18):
    """
    Applies a local background image using a CSS ::before pseudo-element.
    This provides TRUE direct opacity control (0.0 = invisible, 1.0 = fully opaque)
    without washed-out gradient artifacts, and keeps text 100% sharp and readable.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        image_file,
        os.path.join(base_dir, image_file),
        os.path.join(base_dir, "diabetes_app", image_file),
        os.path.join(base_dir, "..", image_file),
        os.path.join(base_dir, "..", "diabetes_app", image_file),
    ]

    img_path = None
    for c in candidates:
        if os.path.exists(c):
            img_path = c
            break

    if img_path and os.path.exists(img_path):
        with open(img_path, "rb") as f:
            encoded_string = base64.b64encode(f.read()).decode()

        st.markdown(
            f"""
            <style>
            /* Base background color on body */
            .stApp {{
                background-color: #F8FAFC !important;
            }}

            /* True opacity applied directly to background image pseudo-element */
            .stApp::before {{
                content: "";
                position: fixed;
                top: 0;
                left: 0;
                width: 100vw;
                height: 100vh;
                background-image: url("data:image/png;base64,{encoded_string}") !important;
                background-size: cover !important;
                background-position: center !important;
                background-repeat: no-repeat !important;
                background-attachment: fixed !important;
                opacity: {image_opacity} !important;
                z-index: 0 !important;
                pointer-events: none !important;
            }}

            /* Keep app containers transparent so background image is visible */
            [data-testid="stAppViewContainer"],
            [data-testid="stHeader"],
            section.main,
            .block-container {{
                background: transparent !important;
                position: relative;
                z-index: 1;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="hero-badge">🌿 Clinical System</div>', unsafe_allow_html=True)
    st.title("About the System")
    st.markdown(
        """
        This diagnostic system uses a **Logistic Regression** model coupled with **StandardScaler** 
        normalization to estimate diabetes risk based on standard clinical metrics.
        """
    )
    st.divider()

    st.subheader("🎨 Background Controls")
    bg_opacity = 0.99

    st.divider()
    st.subheader("⚡ Quick Test Profiles")
    preset = st.radio(
        "Select a pre-filled profile:",
        ("Custom Input", "Healthy / Low Risk Sample", "At-Risk / Elevated Sample"),
        index=0,
    )
    st.divider()
    st.caption("⚠️ **Clinical Notice:** Designed for educational and demonstrational use. Real medical decisions must always be confirmed by a licensed clinician.")

# Apply background with the chosen opacity from slider
set_bg_from_local("background.png", image_opacity=bg_opacity)

# ---------------------------------------------------------
# Enhanced Typography & Whitish-Greenish-Slaty Stylesheet
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* Global Body & Text Styling */
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #0F172A;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3.5rem;
        max-width: 1140px;
    }

    /* Top Hero Badge */
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(236, 253, 245, 0.95);
        color: #065F46;
        border: 1.5px solid #A7F3D0;
        padding: 6px 16px;
        border-radius: 9999px;
        font-size: 0.9rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(5, 150, 105, 0.1);
    }

    /* Main Title & Subtitle Typography (Bigger & Crisp) */
    .hero-title {
        font-size: 2.65rem !important;
        font-weight: 800 !important;
        color: #0F172A !important;
        line-height: 1.22 !important;
        margin-bottom: 0.5rem !important;
        letter-spacing: -0.03em;
    }

    .hero-title span {
        color: #059669;
    }

    .hero-subtitle {
        font-size: 1.15rem !important;
        color: #334155 !important;
        font-weight: 500 !important;
        line-height: 1.6 !important;
        margin-bottom: 1.75rem !important;
    }

    /* Section Headers */
    .section-header {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0F172A;
        border-left: 5px solid #059669;
        padding-left: 14px;
        margin-top: 1.25rem;
        margin-bottom: 1.25rem;
        letter-spacing: -0.02em;
    }

    /* Card Containers with Slaty Borders and Glassmorphism */
    [data-testid="stForm"], .custom-card {
        background: rgba(255, 255, 255, 0.86) !important;
        backdrop-filter: blur(12px) !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 14px !important;
        padding: 1.75rem !important;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.06), 0 4px 6px -2px rgba(15, 23, 42, 0.04) !important;
        margin-bottom: 1.5rem !important;
    }

    .card-title {
        font-size: 1.22rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 1.1rem;
        display: flex;
        align-items: center;
        gap: 8px;
        letter-spacing: -0.01em;
    }

    /* Form Labels: Prominent & High Contrast */
    .stNumberInput label, .stRadio label, .stSelectbox label {
        font-size: 1.02rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        letter-spacing: -0.01em;
        margin-bottom: 0.35rem !important;
    }

    /* Inputs Focus and Border */
    .stNumberInput input {
        background-color: #FFFFFF !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 8px !important;
        font-size: 1.05rem !important;
        color: #0F172A !important;
        font-weight: 600 !important;
        padding: 0.65rem 0.85rem !important;
    }

    .stNumberInput input:focus {
        border-color: #059669 !important;
        box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.2) !important;
    }

    /* Predict Button (Greenish Architecture & High Contrast) */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        color: #FFFFFF !important;
        font-size: 1.18rem !important;
        font-weight: 800 !important;
        letter-spacing: 0.02em !important;
        padding: 0.95rem 2rem !important;
        border-radius: 10px !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(5, 150, 105, 0.35) !important;
        transition: all 0.2s ease-in-out !important;
        width: 100%;
        margin-top: 0.75rem;
    }

    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #047857 0%, #065F46 100%) !important;
        box-shadow: 0 6px 22px rgba(5, 150, 105, 0.48) !important;
        transform: translateY(-2px);
    }

    /* Result Cards */
    .result-box-diabetic {
        background: rgba(254, 242, 242, 0.92);
        border: 2px solid #F87171;
        border-radius: 14px;
        padding: 1.75rem;
        box-shadow: 0 6px 18px rgba(239, 68, 68, 0.1);
    }

    .result-box-nondiabetic {
        background: rgba(240, 253, 244, 0.92);
        border: 2px solid #4ADE80;
        border-radius: 14px;
        padding: 1.75rem;
        box-shadow: 0 6px 18px rgba(16, 185, 129, 0.1);
    }

    .result-headline-diabetic {
        font-size: 1.75rem;
        font-weight: 800;
        color: #991B1B;
        margin-bottom: 0.5rem;
    }

    .result-headline-nondiabetic {
        font-size: 1.75rem;
        font-weight: 800;
        color: #166534;
        margin-bottom: 0.5rem;
    }

    .result-text {
        font-size: 1.12rem;
        color: #1E293B;
        line-height: 1.6;
        margin-bottom: 1.1rem;
    }

    /* Metric Summary Boxes */
    .metric-summary-card {
        background: rgba(255, 255, 255, 0.92);
        border: 1.5px solid #CBD5E1;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }

    .metric-summary-title {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }

    .metric-summary-val {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
    }

    .metric-summary-tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.88rem;
        font-weight: 700;
        margin-top: 0.35rem;
    }

    .tag-normal {
        background: #DCFCE7;
        color: #15803D;
    }

    .tag-warning {
        background: #FEF3C7;
        color: #B45309;
    }

    .tag-danger {
        background: #FEE2E2;
        color: #B91C1C;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(241, 245, 249, 0.92) !important;
        backdrop-filter: blur(12px) !important;
        border-right: 1.5px solid #CBD5E1 !important;
    }

    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #0F172A !important;
        font-weight: 800 !important;
    }

    /* Expander Details */
    .streamlit-expanderHeader {
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# ---------------------------------------------------------
# Model and Scaler Loader (Cached)
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading machine learning pipeline...")
def load_or_train_model():
    """
    Loads pre-trained model and scaler from disk.
    If not found, automatically trains on the fly using local dataset or online repository.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_dirs = [
        os.path.join(base_dir, "model"),
        os.path.join(base_dir, "diabetes_app", "model"),
        os.path.join(base_dir, "..", "model"),
        os.path.join(base_dir, "..", "diabetes_app", "model"),
    ]

    for c_dir in candidate_dirs:
        model_path = os.path.join(c_dir, "model.pkl")
        scaler_path = os.path.join(c_dir, "scaler.pkl")
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            with open(model_path, "rb") as mf, open(scaler_path, "rb") as sf:
                model = pickle.load(mf)
                scaler = pickle.load(sf)
                return model, scaler

    # Fallback: Train model on the fly if files are missing
    csv_candidates = [
        os.path.join(base_dir, "diebeties.csv"),
        os.path.join(base_dir, "diabetes.csv"),
        os.path.join(base_dir, "..", "diebeties.csv"),
        os.path.join(base_dir, "..", "diabetes.csv"),
    ]
    df = None
    for p in csv_candidates:
        if os.path.exists(p):
            df = pd.read_csv(p)
            break

    if df is None:
        url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
        df = pd.read_csv(url)

    mean_insulin = df["Insulin"][df["Insulin"] != 0].mean()
    df["Insulin"] = df["Insulin"].replace(0, mean_insulin)

    mean_skin = df["SkinThickness"][df["SkinThickness"] != 0].mean()
    df["SkinThickness"] = df["SkinThickness"].replace(0, mean_skin)

    x = df.iloc[:, :8]
    y = df.iloc[:, -1]

    x_train, _, y_train, _ = train_test_split(x, y, test_size=0.1, random_state=42)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    model = LogisticRegression(max_iter=1000)
    model.fit(x_train_scaled, y_train)

    return model, scaler


# ---------------------------------------------------------
# Preset Values Configuration
# ---------------------------------------------------------
if preset == "Healthy / Low Risk Sample":
    default_vals = {
        "pregnancies": 1,
        "glucose": 85.0,
        "blood_pressure": 66.0,
        "skin_thickness": 29.0,
        "insulin": 80.0,
        "bmi": 24.5,
        "dpf": 0.250,
        "age": 25,
    }
elif preset == "At-Risk / Elevated Sample":
    default_vals = {
        "pregnancies": 6,
        "glucose": 168.0,
        "blood_pressure": 82.0,
        "skin_thickness": 35.0,
        "insulin": 180.0,
        "bmi": 35.2,
        "dpf": 0.750,
        "age": 52,
    }
else:
    default_vals = {
        "pregnancies": 1,
        "glucose": 120.0,
        "blood_pressure": 70.0,
        "skin_thickness": 20.0,
        "insulin": 79.0,
        "bmi": 32.0,
        "dpf": 0.450,
        "age": 33,
    }

# ---------------------------------------------------------
# Hero Header
# ---------------------------------------------------------
st.markdown('<div class="hero-badge">AI Health Assessment</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Diabetes <span>Prediction System</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-subtitle">Input patient physiological indicators and diagnostic readings to calculate standardized clinical diabetes risk in real time.</p>',
    unsafe_allow_html=True,
)

# Load ML Pipeline
try:
    model, scaler = load_or_train_model()
except Exception as e:
    st.error(f"Error loading model pipeline: {e}")
    st.stop()

# ---------------------------------------------------------
# Input Form
# ---------------------------------------------------------
with st.form("prediction_form"):
    st.markdown('<div class="section-header">Patient Clinical Measurements</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown('<div class="card-title">🧪 Biochemical & Glycemic Indicators</div>', unsafe_allow_html=True)
        glucose = st.number_input(
            "Plasma Glucose Level (mg/dL)",
            min_value=0.0,
            max_value=300.0,
            value=float(default_vals["glucose"]),
            step=1.0,
            help="Plasma glucose concentration after a 2-hour oral glucose tolerance test (Normal fasting < 100 mg/dL)",
        )
        insulin = st.number_input(
            "2-Hour Serum Insulin (mu U/ml)",
            min_value=0.0,
            max_value=900.0,
            value=float(default_vals["insulin"]),
            step=1.0,
            help="2-Hour serum insulin level (mu U/ml)",
        )
        skin_thickness = st.number_input(
            "Triceps Skin Fold Thickness (mm)",
            min_value=0.0,
            max_value=100.0,
            value=float(default_vals["skin_thickness"]),
            step=1.0,
            help="Indicator of body fat distribution (mm)",
        )
        dpf = st.number_input(
            "Diabetes Pedigree Function (DPF)",
            min_value=0.0,
            max_value=3.0,
            value=float(default_vals["dpf"]),
            step=0.001,
            format="%.3f",
            help="Scores genetic predisposition based on family medical history",
        )

    with col2:
        st.markdown('<div class="card-title">👤 Patient Vitals & Demographics</div>', unsafe_allow_html=True)
        pregnancies = st.number_input(
            "Number of Pregnancies",
            min_value=0,
            max_value=25,
            value=int(default_vals["pregnancies"]),
            step=1,
            help="Total number of times pregnant",
        )
        blood_pressure = st.number_input(
            "Diastolic Blood Pressure (mm Hg)",
            min_value=0.0,
            max_value=200.0,
            value=float(default_vals["blood_pressure"]),
            step=1.0,
            help="Diastolic blood pressure reading (mm Hg)",
        )
        bmi = st.number_input(
            "Body Mass Index (BMI)",
            min_value=0.0,
            max_value=70.0,
            value=float(default_vals["bmi"]),
            step=0.1,
            format="%.1f",
            help="Weight in kg / (height in meters squared)",
        )
        age = st.number_input(
            "Patient Age (Years)",
            min_value=1,
            max_value=120,
            value=int(default_vals["age"]),
            step=1,
            help="Patient's age in full years",
        )

    st.write("")
    submit_button = st.form_submit_button("Run Risk Prediction", type="primary")

# ---------------------------------------------------------
# Prediction and Results
# ---------------------------------------------------------
if submit_button:
    try:
        # Organize features into DataFrame preserving column headers
        raw_df = pd.DataFrame(
            [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
            columns=FEATURE_NAMES,
        )

        # Scale features using pre-fitted StandardScaler
        scaled_features = scaler.transform(raw_df)

        # Make prediction and probabilities
        prediction = model.predict(scaled_features)[0]
        probabilities = model.predict_proba(scaled_features)[0]
        diabetic_prob = float(probabilities[1])
        nondiabetic_prob = float(probabilities[0])

        st.markdown('<div class="section-header">Diagnostic Assessment Outcome</div>', unsafe_allow_html=True)

        res_col1, res_col2 = st.columns([1.1, 0.9], gap="large")

        with res_col1:
            if prediction == 1:
                st.markdown(
                    f"""
                    <div class="result-box-diabetic">
                        <div class="result-headline-diabetic">⚠️ Result: DIABETIC TENDENCY DETECTED</div>
                        <div class="result-text">
                            The trained model identifies indicators consistent with diabetes. 
                            Estimated risk probability is <strong>{diabetic_prob * 100:.1f}%</strong>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-box-nondiabetic">
                        <div class="result-headline-nondiabetic">✅ Result: NON-DIABETIC PROFILE</div>
                        <div class="result-text">
                            The model indicates measurements within the non-diabetic range. 
                            Estimated non-diabetic confidence is <strong>{nondiabetic_prob * 100:.1f}%</strong>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            st.markdown(f"**Calculated Diabetes Risk Gauge ({diabetic_prob * 100:.1f}%):**")
            st.progress(diabetic_prob)
            st.caption(f"Confidence: Non-Diabetic {nondiabetic_prob * 100:.1f}% | Diabetic {diabetic_prob * 100:.1f}%")

        with res_col2:
            st.markdown('<div class="card-title">🩺 Primary Health Indicators</div>', unsafe_allow_html=True)

            # BMI Evaluation
            if bmi < 18.5:
                bmi_tag_cls, bmi_label = "tag-warning", "Underweight"
            elif bmi < 25.0:
                bmi_tag_cls, bmi_label = "tag-normal", "Healthy Weight"
            elif bmi < 30.0:
                bmi_tag_cls, bmi_label = "tag-warning", "Overweight"
            else:
                bmi_tag_cls, bmi_label = "tag-danger", "Obese"

            # Glucose Evaluation
            if glucose < 100:
                gluc_tag_cls, gluc_label = "tag-normal", "Optimal (<100)"
            elif glucose < 126:
                gluc_tag_cls, gluc_label = "tag-warning", "Prediabetic Range (100-125)"
            else:
                gluc_tag_cls, gluc_label = "tag-danger", "Elevated (≥126)"

            st.markdown(
                f"""
                <div class="metric-summary-card">
                    <div class="metric-summary-title">Body Mass Index (BMI)</div>
                    <div class="metric-summary-val">{bmi:.1f} <span style="font-size: 0.95rem; font-weight: 500; color: #64748B;">kg/m²</span></div>
                    <span class="metric-summary-tag {bmi_tag_cls}">{bmi_label}</span>
                </div>
                <div class="metric-summary-card">
                    <div class="metric-summary-title">Plasma Glucose Level</div>
                    <div class="metric-summary-val">{glucose:.0f} <span style="font-size: 0.95rem; font-weight: 500; color: #64748B;">mg/dL</span></div>
                    <span class="metric-summary-tag {gluc_tag_cls}">{gluc_label}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Expander with standardized values
        with st.expander("🔍 Inspect Standardized Z-Score Feature Breakdown"):
            breakdown_df = pd.DataFrame(
                {
                    "Feature": FEATURE_NAMES,
                    "Patient Value": raw_df.iloc[0].values,
                    "Normalized Z-Score": [f"{v:+.3f}" for v in scaled_features[0]],
                }
            )
            st.dataframe(breakdown_df, hide_index=True)

    except Exception as e:
        st.error(f"Error executing prediction: {str(e)}")
