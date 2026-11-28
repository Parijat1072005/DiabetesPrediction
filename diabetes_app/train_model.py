import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def train_and_save():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))

    # 1. Load Data (check local CSV paths first, then fallback to URL)
    csv_paths = [
        os.path.join(project_root, "diebeties.csv"),
        os.path.join(project_root, "diabetes.csv"),
        os.path.join(base_dir, "diebeties.csv"),
        os.path.join(base_dir, "diabetes.csv"),
    ]

    df = None
    for path in csv_paths:
        if os.path.exists(path):
            print(f"Loading dataset from: {path}")
            df = pd.read_csv(path)
            break

    if df is None:
        url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
        print(f"Local file not found, loading dataset from URL: {url}")
        df = pd.read_csv(url)

    # 2. Preprocessing (Imputing missing values with non-zero mean)
    mean_insulin = df["Insulin"][df["Insulin"] != 0].mean()
    df["Insulin"] = df["Insulin"].replace(0, mean_insulin)

    mean_skin = df["SkinThickness"][df["SkinThickness"] != 0].mean()
    df["SkinThickness"] = df["SkinThickness"].replace(0, mean_skin)

    # 3. Define X and y
    x = df.iloc[:, :8]
    y = df.iloc[:, -1]

    # 4. Split Data
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.1, random_state=42
    )

    # 5. Scaling (StandardScaler)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # 6. Train Model
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_train_scaled, y_train)

    train_acc = clf.score(x_train_scaled, y_train)
    test_acc = clf.score(x_test_scaled, y_test)
    print(f"Model trained successfully! Train accuracy: {train_acc:.2%}, Test accuracy: {test_acc:.2%}")

    # 7. Save Model and Scaler in both diabetes_app/model and project_root/model
    save_dirs = [
        os.path.join(base_dir, "model"),
        os.path.join(project_root, "model"),
    ]

    for d in save_dirs:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "model.pkl"), "wb") as f:
            pickle.dump(clf, f)
        with open(os.path.join(d, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)
        print(f"Saved model.pkl and scaler.pkl to: {d}")

    return clf, scaler


if __name__ == "__main__":
    train_and_save()
