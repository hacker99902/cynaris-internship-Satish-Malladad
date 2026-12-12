"""W4D1: Precision, Recall, F1, ROC-AUC, cross-validation and learning curves.
Standalone exercise using Scikit-Learn's built-in Breast Cancer dataset.
Independent of the AI Capstone.
"""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, classification_report, ConfusionMatrixDisplay,
)
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, learning_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")


def load_dataset():
    """Load features, labels and class names."""
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target, list(data.target_names)


def build_model():
    """Create a pipeline so scaling is fitted only on training folds."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])


def calculate_metrics(y_true, y_pred, y_probability):
    """Calculate binary classification metrics (class 1 is positive)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_probability),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, target_names = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = build_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(y_test, y_pred, y_probability)
    print("===== Test Set Metrics =====")
    for name, value in metrics.items():
        print(f"{name.replace('_', ' ').title():<12}: {value:.4f}")
    print("\\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

    # Save confusion matrix.
    display = ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["malignant", "benign"],
        cmap="Blues", values_format="d"
    )
    display.ax_.set_title("Confusion Matrix — Logistic Regression")
    display.figure_.tight_layout()
    display.figure_.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(display.figure_)

    # Save ROC curve. The positive class is label 1 (benign).
    fpr, tpr, _ = roc_curve(y_test, y_probability)
    auc_value = roc_auc_score(y_test, y_probability)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc_value:.3f}")
    plt.plot([0, 1], [0, 1], "--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Logistic Regression")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150)
    plt.close()

    # Stratified CV preserves class proportions in each fold.
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(build_model(), X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print("\\n===== Stratified 5-Fold CV =====")
    print("Fold scores:", [round(score, 4) for score in cv_scores])
    print(f"Mean accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    pd.DataFrame({
        "fold": np.arange(1, CV_FOLDS + 1),
        "accuracy": cv_scores,
    }).to_csv(OUTPUT_DIR / "cross_validation_scores.csv", index=False)

    # Learning curve compares training and validation performance.
    sizes, train_scores, validation_scores = learning_curve(
        build_model(), X, y, cv=cv, scoring="accuracy",
        train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1
    )
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, train_scores.mean(axis=1), marker="o", label="Training accuracy")
    plt.plot(sizes, validation_scores.mean(axis=1), marker="o", label="Validation accuracy")
    plt.xlabel("Number of Training Examples")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve — Logistic Regression")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "learning_curve.png", dpi=150)
    plt.close()

    joblib.dump(model, MODEL_DIR / "logistic_regression_pipeline.joblib")
    print("\\nSaved model, metrics, CV scores and three plots.")


if __name__ == "__main__":
    main()
