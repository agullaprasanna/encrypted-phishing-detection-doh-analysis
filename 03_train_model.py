"""
Step 3 - Model Training & Risk-Level Mapping
Reads features.csv (from 02_feature_extraction.py), trains a Random Forest
classifier, evaluates it, and saves the trained model + a risk-level mapping
function for use in the Streamlit app.

Output:
  - phishing_rf_model.pkl   (trained model, via joblib)
  - feature_columns.pkl     (list of feature columns, so the app builds
                              the exact same feature vector at inference time)
  - evaluation_report.txt   (metrics you paste into your report's Results section)
  - confusion_matrix.png / feature_importance.png (for your report/PPT)
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

FEATURES_CSV = "features.csv"
MODEL_OUT = "phishing_rf_model.pkl"
COLUMNS_OUT = "feature_columns.pkl"
RANDOM_SEED = 42


def load_data():
    df = pd.read_csv(FEATURES_CSV)
    y = df["label"]
    X = df.drop(columns=["url", "label"])
    # -1 sentinel values (failed WHOIS/DoH lookups) are left as-is on purpose:
    # Random Forest handles this fine, and "-1 = lookup unavailable" is itself
    # informative signal (e.g. brand-new domains sometimes fail WHOIS lookups).
    return X, y, df


def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    print("Tuning Random Forest (small grid, keeps this fast)...")
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 12, 20],
        "min_samples_split": [2, 5],
    }
    base_model = RandomForestClassifier(random_state=RANDOM_SEED, class_weight="balanced")
    grid = GridSearchCV(base_model, param_grid, cv=3, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)
    model = grid.best_estimator_
    print("Best params:", grid.best_params_)

    return model, X_train, X_test, y_train, y_test


def evaluate(model, X_test, y_test, feature_names):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }

    report_lines = ["=== Model Evaluation ===\n"]
    for k, v in metrics.items():
        line = f"{k}: {v:.4f}"
        print(line)
        report_lines.append(line)

    report_lines.append("\n" + classification_report(y_test, y_pred, target_names=["Legit", "Phishing"]))

    with open("evaluation_report.txt", "w") as f:
        f.write("\n".join(report_lines))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], ["Legit", "Phishing"])
    plt.yticks([0, 1], ["Legit", "Phishing"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    # Feature importance plot
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    plt.figure(figsize=(7, 6))
    importances.tail(15).plot(kind="barh")
    plt.title("Top 15 Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()

    print("\nSaved: evaluation_report.txt, confusion_matrix.png, feature_importance.png")
    return metrics


# ----------------------------- Risk-level mapping -----------------------------
# Converts model probability -> a 5-tier risk label, exactly as specified in
# your Title Approval Form (Safe / Low / Medium / High / Critical).

def probability_to_risk(p):
    """p = predicted probability of being phishing (0.0 - 1.0)"""
    if p < 0.2:
        return "Safe"
    elif p < 0.4:
        return "Low"
    elif p < 0.6:
        return "Medium"
    elif p < 0.8:
        return "High"
    else:
        return "Critical"


# ----------------------------- Model comparison -----------------------------
# Benchmarks Random Forest against classical alternatives (Logistic Regression,
# SVM) on the identical train/test split -- directly mirrors the comparative
# methodology of the 2025 base paper (Thapa et al.), which found classical ML
# stays competitive with heavier models while being far cheaper to deploy.
# This produces the evidence for that claim on YOUR OWN dataset, not just a
# citation of someone else's result.

def compare_models(rf_model, X_train, X_test, y_train, y_test):
    print("\nTraining comparison models (Logistic Regression, SVM)...")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    candidates = {
        "Random Forest": (rf_model, X_test),  # already trained
        "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced"), X_test_s),
        "SVM (RBF kernel)": (SVC(probability=True, class_weight="balanced"), X_test_s),
    }

    rows = []
    for name, (mdl, X_eval) in candidates.items():
        if name != "Random Forest":
            mdl.fit(X_train_s, y_train)
        y_pred = mdl.predict(X_eval)
        y_proba = mdl.predict_proba(X_eval)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
        })

    comparison_df = pd.DataFrame(rows).set_index("Model")
    comparison_df.to_csv("model_comparison.csv")
    print("\n=== Model Comparison ===")
    print(comparison_df.round(4).to_string())

    # Bar chart: one group of bars per metric, one bar per model
    ax = comparison_df.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_title("Model Comparison: Random Forest vs Logistic Regression vs SVM")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    plt.close()

    print("\nSaved: model_comparison.csv, model_comparison.png")
    return comparison_df


def main():
    X, y, df = load_data()
    model, X_train, X_test, y_train, y_test = train(X, y)
    evaluate(model, X_test, y_test, X.columns.tolist())
    compare_models(model, X_train, X_test, y_train, y_test)

    joblib.dump(model, MODEL_OUT)
    joblib.dump(X.columns.tolist(), COLUMNS_OUT)
    print(f"\nSaved trained model -> {MODEL_OUT}")
    print(f"Saved feature column order -> {COLUMNS_OUT}")

    # Quick demo of risk mapping on the test set
    sample_proba = model.predict_proba(X_test)[:5, 1]
    print("\nSample risk-level outputs:")
    for p in sample_proba:
        print(f"  probability={p:.3f} -> risk={probability_to_risk(p)}")


if __name__ == "__main__":
    main()
