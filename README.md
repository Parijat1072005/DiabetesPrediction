# Diabetes Prediction System 🩺
**Live App:** [https://diabetesprediction-using-ai.streamlit.app/](https://diabetesprediction-using-ai.streamlit.app/)

An interactive Machine Learning web application that predicts diabetes risk from patient health metrics, powered by **Streamlit** and **Scikit-Learn**.

---

## 🏛️ Architecture

| Component | Description |
|-----------|-------------|
| `app.py` | Single unified Streamlit application (UI + logic) |
| `train_model.py` | Script to train and save the ML pipeline |
| `model/` | Pre-trained `model.pkl` and `scaler.pkl` artifacts |
| `background.png` | UI background image |
| `diebeties.csv` | Local dataset (Pima Indians Diabetes) |
| `.streamlit/config.toml` | Streamlit theme configuration |
| `requirements.txt` | Python dependencies |

---

## 🚀 Quickstart

### 1. Clone the repository
```bash
git clone https://github.com/Parijat1072005/DiabetesPrediction.git
cd DiabetesPrediction
```

### 2. Create and activate a virtual environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install requirements
```bash
pip install -r requirements.txt
```

### 4. (Optional) Re-train the model
If `model/` artifacts are missing, regenerate them:
```bash
python train_model.py
```
> The app auto-trains on startup if `model.pkl` / `scaler.pkl` are absent.

### 5. Run the app
```bash
streamlit run app.py
```
Opens automatically at `http://localhost:8501`.

---

## 🌐 Deploy on Streamlit Community Cloud (Free)

1. Push your code to GitHub (see commands below).
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud) and sign in with GitHub.
3. Click **"New app"** → select this repo → branch `main` → main file `app.py` → **Deploy!**

---

## 📊 Input Features

| # | Feature | Description |
|---|---------|-------------|
| 1 | Pregnancies | Number of times pregnant |
| 2 | Glucose | Plasma glucose (mg/dL) |
| 3 | BloodPressure | Diastolic blood pressure (mm Hg) |
| 4 | SkinThickness | Triceps skin fold thickness (mm) |
| 5 | Insulin | 2-Hour serum insulin (mu U/ml) |
| 6 | BMI | Body Mass Index (kg/m²) |
| 7 | DiabetesPedigreeFunction | Genetic predisposition score |
| 8 | Age | Age in years |
