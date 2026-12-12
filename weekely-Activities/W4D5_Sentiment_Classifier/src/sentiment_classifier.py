"""Train and compare Logistic Regression and Random Forest sentiment models."""

from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_score, recall_score, f1_score,
    roc_auc_score, RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "IMDB_Dataset.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"


def build_pipeline(classifier):
    """Create a text-to-features-to-classifier pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words=None,
            ngram_range=(1, 2),
            max_features=100000,
            sublinear_tf=True
        )),
        ("classifier", classifier),
    ])


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    # Convert IMDb column names to the names used by our project
    df = df.rename(columns={
        "review": "text",
        "sentiment": "label"
    })

    df = df.dropna(subset=["text", "label"]).copy()
    # Remove HTML line-break tags from reviews
    import re
    import html

    df["text"] = df["text"].apply(
        lambda x: html.unescape(
            re.sub(r"<br\s*/?>", " ", str(x), flags=re.IGNORECASE)
        )
    )

    if df["label"].nunique() != 2:
        raise ValueError("Expected positive and negative sentiment classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].astype(str), df["label"].astype(str),
        test_size=0.25, random_state=42, stratify=df["label"]
    )

    models = {
        "LogisticRegression": build_pipeline(
            LogisticRegression(max_iter=1000, random_state=42)
        ),
        "RandomForest": build_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=42)
        ),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        positive_index = list(model.classes_).index("positive")

        print(f"\\n--- {name} ---")
        print(classification_report(y_test, predictions, zero_division=0))

        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision_positive": precision_score(
                y_test, predictions, pos_label="positive", zero_division=0
            ),
            "recall_positive": recall_score(
                y_test, predictions, pos_label="positive", zero_division=0
            ),
            "f1_positive": f1_score(
                y_test, predictions, pos_label="positive", zero_division=0
            ),
            "roc_auc": roc_auc_score(
                (y_test == "positive").astype(int),
                probabilities[:, positive_index]
            ),
        })

        # Save a confusion-matrix image for each model.
        ConfusionMatrixDisplay.from_predictions(
            y_test, predictions, labels=["negative", "positive"],
            display_labels=["negative", "positive"], cmap="Blues"
        )
        plt.title(f"{name} - Confusion Matrix")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{name.lower()}_confusion_matrix.png")
        plt.close()

        # ROC curve uses predicted probabilities, not hard class labels.
        RocCurveDisplay.from_predictions(
            (y_test == "positive").astype(int),
            probabilities[:, positive_index],
            name=name
        )
        plt.title(f"{name} - ROC Curve")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{name.lower()}_roc_curve.png")
        plt.close()

        joblib.dump(model, MODEL_DIR / f"{name.lower()}_pipeline.joblib")

    comparison = pd.DataFrame(rows).set_index("model")
    print("\\n--- Model Comparison ---")
    print(comparison.round(3))
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv")

    best_name = comparison["f1_positive"].idxmax()
    with open(OUTPUT_DIR / "best_model.txt", "w", encoding="utf-8") as f:
        f.write(f"Selected by positive-class F1 score: {best_name}\\n")
    print(f"\\nBest model by positive-class F1: {best_name}")


if __name__ == "__main__":
    main()
