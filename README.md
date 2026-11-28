# Diabetes Prediction System 🩺
https://diabetesprediction-using-ai.streamlit.app/
An interactive Machine Learning web application for predicting diabetes risk based on diagnostic health indicators, powered by **Streamlit** and **Scikit-Learn**.

---

## 🏛️ Architecture Overview

- **Single Unified Streamlit Application (`app.py`):**
  - Modern, responsive UI with whitish-greenish-slaty theme
  - Clinical metric evaluation, risk gauge, and probability estimation (`predict_proba`)
  - Background image with customizable opacity slider
  - Automated fallback model training and resource caching (`@st.cache_resource`)
- **ML Pipeline:**
  - Preprocessing with `StandardScaler`
  - Classification with `LogisticRegression`
  - Automated feature validation preserving column headers

---

## 🚀 Quickstart: Running Locally

### 1. Clone the repository
```bash
git clone https://github.com/Parijat1072005/DiabetesPrediction.git
cd DiabetesPrediction
```

### 2. Create and activate a virtual environment
**On Windows:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install requirements
```bash
pip install -r requirements.txt
```

### 4. (Optional) Re-train the model
To regenerate the model and scaler artifacts:
```bash
python train_model.py
```
*(Note: If model artifacts are missing, the Streamlit app will automatically train and cache them on startup.)*

### 5. Launch the Streamlit application
```bash
streamlit run app.py
```
The app will automatically open in your default browser at `http://localhost:8501`.

---

## 🌐 Hosting on Streamlit Community Cloud (Free)

You can easily host this application for free on [Streamlit Community Cloud](https://streamlit.io/cloud):

1. **Push your code to GitHub**:
   ```bash
   git add .
   git commit -m "Configure single Streamlit application"
   git push origin <your-branch>
   ```

2. **Sign in to Streamlit Community Cloud**:
   - Go to [streamlit.io/cloud](https://streamlit.io/cloud) and log in with your GitHub account.

3. **Deploy the App**:
   - Click **"New app"**.
   - Select your repository (`Parijat1072005/DiabetesPrediction`).
   - Select your branch (e.g., `main` or your current working branch).
   - Set **Main file path** to `app.py`.
   - Click **"Deploy!"**.

---

## 📊 Dataset & Features

The model is trained on diagnostic health measurements:
1. **Pregnancies**: Number of times pregnant
2. **Glucose**: Plasma glucose concentration (2 hours in an oral glucose tolerance test)
3. **Blood Pressure**: Diastolic blood pressure (mm Hg)
4. **Skin Thickness**: Triceps skin fold thickness (mm)
5. **Insulin**: 2-Hour serum insulin (mu U/ml)
6. **BMI**: Body Mass Index (weight in kg / (height in m)²)
7. **Diabetes Pedigree Function (DPF)**: Genetic predisposition score
8. **Age**: Age in years

---

## 📁 Repository Structure

```
DiabetesPrediction/
├── app.py                      # Single unified Streamlit application
├── train_model.py              # Model training script
├── requirements.txt            # Project dependencies
├── background.png              # UI background asset
├── diebeties.csv               # Dataset
├── model/                      # Pre-trained model & scaler
│   ├── model.pkl
│   └── scaler.pkl
├── .streamlit/                 # Theme configuration
│   └── config.toml
└── README.md                   # Documentation & hosting guide
```
