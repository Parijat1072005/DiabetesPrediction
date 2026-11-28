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
# Page Configuration (Full width, no sidebar)
# ---------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------
# Local Background Image with 0.99 Opacity
# ---------------------------------------------------------
def set_bg_from_local(image_file="background.png", image_opacity=0.99):
    """
    Applies a local background image using a CSS ::before pseudo-element.
    Renders with 0.99 opaqueness as desired while ensuring container cards
    provide high contrast for sharp, readable text.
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

            /* True opacity applied directly to background image */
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
            section.main,
            .block-container {{
                background: transparent !important;
                position: relative;
                z-index: 1;
            }}

            /* Completely hide sidebar and collapse toggle */
            [data-testid="stSidebar"],
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="stSidebarCollapseButton"] {{
                display: none !important;
            }}

            /* Header bar transparent */
            [data-testid="stHeader"] {{
                background: rgba(0, 0, 0, 0) !important;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )

# Apply background with 0.99 opacity
set_bg_from_local("background.png", image_opacity=0.99)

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
        padding-top: 1.5rem;
        padding-bottom: 3.5rem;
        max-width: 1140px;
    }

    /* Top Hero Badge */
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: #ECFDF5;
        color: #065F46;
        border: 1.5px solid #A7F3D0;
        padding: 6px 16px;
        border-radius: 9999px;
        font-size: 0.9rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
        box-shadow: 0 2px 6px rgba(5, 150, 105, 0.12);
    }

    /* Main Title & Subtitle Typography */
    .hero-title {
        font-size: 2.75rem !important;
        font-weight: 800 !important;
        color: #0F172A !important;
        line-height: 1.2 !important;
        margin-bottom: 0.4rem !important;
        letter-spacing: -0.03em;
    }

    .hero-title span {
        color: #059669;
    }

    .hero-subtitle {
        font-size: 1.12rem !important;
        color: #334155 !important;
        font-weight: 500 !important;
        line-height: 1.6 !important;
        margin-bottom: 0.75rem !important;
    }

    /* Section Headers */
    .section-header {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0F172A;
        border-left: 5px solid #059669;
        padding-left: 14px;
        margin-top: 1rem;
        margin-bottom: 1.25rem;
        letter-spacing: -0.02em;
    }

    /* Card Containers with Slaty Borders and High Contrast */
    [data-testid="stForm"], .custom-card, .header-card {
        background: rgba(255, 255, 255, 0.94) !important;
        backdrop-filter: blur(12px) !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 14px !important;
        padding: 1.75rem !important;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.08), 0 4px 6px -2px rgba(15, 23, 42, 0.05) !important;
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
        box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.25) !important;
    }

    /* Predict Button (Greenish Architecture & High Contrast) */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        color: #FFFFFF !important;
        font-size: 1.2rem !important;
        font-weight: 800 !important;
        letter-spacing: 0.02em !important;
        padding: 0.95rem 2rem !important;
        border-radius: 10px !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(5, 150, 105, 0.4) !important;
        transition: all 0.2s ease-in-out !important;
        width: 100%;
        margin-top: 0.75rem;
    }

    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #047857 0%, #065F46 100%) !important;
        box-shadow: 0 6px 22px rgba(5, 150, 105, 0.55) !important;
        transform: translateY(-2px);
    }

    /* Result Cards */
    .result-box-diabetic {
        background: rgba(254, 242, 242, 0.95);
        border: 2px solid #F87171;
        border-radius: 14px;
        padding: 1.75rem;
        box-shadow: 0 6px 18px rgba(239, 68, 68, 0.12);
    }

    .result-box-nondiabetic {
        background: rgba(240, 253, 244, 0.95);
        border: 2px solid #4ADE80;
        border-radius: 14px;
        padding: 1.75rem;
        box-shadow: 0 6px 18px rgba(16, 185, 129, 0.12);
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
        background: rgba(255, 255, 255, 0.95);
        border: 1.5px solid #CBD5E1;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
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


# Load ML Pipeline
try:
    model, scaler = load_or_train_model()
except Exception as e:
    st.error(f"Error loading model pipeline: {e}")
    st.stop()

# ---------------------------------------------------------
# Top Header Card (Replaces the Sidebar)
# ---------------------------------------------------------
with st.container():
    st.markdown(
        """
        <div class="custom-card" style="margin-bottom: 1.25rem;">
            <div class="hero-badge">🌿 AI Health Diagnostic Assessment</div>
            <h1 class="hero-title">Diabetes <span>Prediction System</span></h1>
            <p class="hero-subtitle">
                An intelligent clinical prediction tool powered by <strong>Logistic Regression</strong> 
                and <strong>StandardScaler</strong> preprocessing to assess diabetes likelihood from patient health metrics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Navigation Bar: About info & Sample Profile Selector
    with st.expander("ℹ️ About the Diagnostic System & Clinical Notice", expanded=False):
        info_col1, info_col2 = st.columns([1.2, 0.8])
        with info_col1:
            st.markdown(
                """
                **How this system works:**
                - Evaluates 8 key physiological and glycemic measurements.
                - Features are normalized with a pre-trained `StandardScaler`.
                - A regularized `LogisticRegression` classifier determines likelihood and confidence scores.
                """
            )
        with info_col2:
            st.caption(
                "⚠️ **Clinical Notice:** This web application is intended for educational, informational, "
                "and research purposes. It is not an alternative to licensed clinical diagnosis or medical consultation."
            )

    # Quick Test Profile Selection (Top Horizontal Selector)
    st.markdown('<div class="section-header">⚡ Patient Profile Selection</div>', unsafe_allow_html=True)
    preset = st.radio(
        "Choose a sample profile to auto-fill metrics, or select Custom Input to enter your own values:",
        ("Custom Input", "Healthy / Low Risk Sample", "At-Risk / Elevated Sample"),
        horizontal=True,
    )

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
