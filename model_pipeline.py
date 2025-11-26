import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd, joblib, os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from src.preprocess import build_preprocessing_pipeline
from src.explainers import build_shap_explainer, explain_sample_with_shap_text


# ---------------------------
# Helper functions
# ---------------------------
def available_model_path():
    return os.path.join("models", "final_model.pkl")

# ---------------------------
# Training pipeline
# ---------------------------
def train_pipeline(csv_path, label_col="Label", test_size=0.2, random_state=42, save_model=True, model_out_path=None):
    df = pd.read_csv(csv_path)

    # Build preprocessing pipeline
    pre, numeric_cols, categorical_cols = build_preprocessing_pipeline(df, label_col)

    X = df.drop(columns=[label_col])
    y = df[label_col]

    # Convert Yes/No columns to numeric for training
    yes_no_cols = ['UsesCryptoAPI', 'HasNetworkFunction', 'HasFileIO', 'RansomNote', 'ProcessInjection']
    for col in yes_no_cols:
        if col in X.columns:
            X[col] = X[col].map({'Yes': 1, 'No': 0})
        else:
            X[col] = 0  # fill missing columns with 0

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=test_size, random_state=random_state
    )

    # Fit and transform
    pre.fit(X_train)
    X_train_t, X_test_t = pre.transform(X_train), pre.transform(X_test)

    # Define model
    rf = RandomForestClassifier(n_estimators=200)
    gb = GradientBoostingClassifier()
    xgb = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss")

    model = VotingClassifier([("rf", rf), ("gb", gb), ("xgb", xgb)], voting="soft")
    model.fit(X_train_t, y_train)

    # Evaluate
    y_pred = model.predict(X_test_t)
    acc = accuracy_score(y_test, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
    metrics = {"accuracy": acc, "precision": pr, "recall": rc, "f1_score": f1}

    # Save model + preprocessor
    if save_model:
        model_out_path = model_out_path or available_model_path()
        joblib.dump({"pre": pre, "model": model}, model_out_path)

        # Build and save SHAP explainer
        explainer = build_shap_explainer(model, X_train_t, feature_names=(numeric_cols + categorical_cols))
        joblib.dump(explainer, os.path.splitext(model_out_path)[0] + "_shap.pkl")

    return metrics, model_out_path

# ---------------------------
# Load model
# ---------------------------
def load_model(path=None):
    p = path or available_model_path()
    art = joblib.load(p)
    return art["pre"], art["model"]

# ---------------------------
# Predict single file safely
# ---------------------------
def predict_single(path=None):
    pre, model = load_model()
    df = pd.read_csv(path)

    # Yes/No columns mapping
    yes_no_cols = ['UsesCryptoAPI', 'HasNetworkFunction', 'HasFileIO', 'RansomNote', 'ProcessInjection']
    for col in yes_no_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
        else:
            df[col] = 0  # fill missing columns with 0

    # Ensure all required columns exist
    train_cols = pre.feature_names_in_
    for col in train_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[train_cols]

    # Transform and predict
    Xt = pre.transform(df)
    pred = model.predict(Xt)
    probs = model.predict_proba(Xt)

    # SHAP explanation
    explainer = joblib.load(os.path.splitext(available_model_path())[0] + "_shap.pkl")
    explanation = explain_sample_with_shap_text(explainer, Xt, df.columns.tolist())

    return pred.tolist(), probs.tolist(), explanation

# ---------------------------
# Run training directly
# ---------------------------
if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.utils import ensure_dirs
    ensure_dirs(["models"])

    csv_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data", "simulated_ransomware_dataset_1000.csv"
    )

    metrics, path = train_pipeline(csv_path, save_model=True, model_out_path=available_model_path())
    print("✅ Model trained successfully!")
    print("Metrics:", metrics)
