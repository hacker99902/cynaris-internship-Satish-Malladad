"""
W3D4: Compare Support Vector Machine (SVM) and K-Nearest Neighbours (KNN).

Uses scikit-learn's built-in Breast Cancer Wisconsin dataset, so no external
dataset download or CSV setup is required.
"""
from pathlib import Path
import joblib
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
TEST_SIZE = 0.20
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")


def load_dataset():
    """Load the built-in binary breast-cancer classification dataset."""
    dataset = load_breast_cancer(as_frame=True)
    return dataset.data, dataset.target, list(dataset.target_names)


def build_models():
    """Create scaling + classifier pipelines for a fair comparison."""
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale")),
    ])
    knn = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5, weights="uniform")),
    ])
    return {"SVM": svm, "KNN": knn}


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    X, y, target_names = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    rows = []
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        print(f"\\n===== {name} =====")
        print(f"Accuracy: {accuracy:.4f}")
        print("Classification report:")
        print(classification_report(y_test, predictions, target_names=target_names))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, predictions))

        rows.append({"model": name, "accuracy": accuracy})
        joblib.dump(model, MODEL_DIR / f"{name.lower()}_pipeline.joblib")

    results = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    results.to_csv(OUTPUT_DIR / "comparison_results.csv", index=False)
    print("\\nComparison:")
    print(results.to_string(index=False))
    print("\\nSaved fitted pipelines in models/ and comparison_results.csv in outputs/.")


if __name__ == "__main__":
    main()
