"""
W4D3: Model Serialisation using joblib and pickle.

Standalone exercise using Scikit-Learn's built-in Iris dataset.
Independent of the AI Capstone.
"""
from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")


def load_dataset():
    """Load Iris features, labels and class names."""
    dataset = load_iris(as_frame=True)
    return dataset.data, dataset.target, list(dataset.target_names)


def build_model():
    """Create a preprocessing and classification pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def save_with_joblib(model, path):
    """Save a fitted model using joblib."""
    joblib.dump(model, path)


def load_with_joblib(path):
    """Load a model previously saved using joblib."""
    return joblib.load(path)


def save_with_pickle(model, path):
    """Save a fitted model using Python pickle."""
    with open(path, "wb") as model_file:
        pickle.dump(model, model_file)


def load_with_pickle(path):
    """Load a model previously saved using Python pickle."""
    with open(path, "rb") as model_file:
        return pickle.load(model_file)


def evaluate_model(model, X_test, y_test, model_name, class_names):
    """Print and return accuracy and classification predictions."""
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\\n===== {model_name} =====")
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(classification_report(y_test, predictions, target_names=class_names))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    return accuracy, predictions


def main():
    """Train, serialize, reload and compare both saved model versions."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, class_names = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Train once, then serialize the same fitted pipeline in two formats.
    model = build_model()
    model.fit(X_train, y_train)

    joblib_path = MODEL_DIR / "iris_logistic_regression.joblib"
    pickle_path = MODEL_DIR / "iris_logistic_regression.pkl"

    save_with_joblib(model, joblib_path)
    save_with_pickle(model, pickle_path)
    print(f"Saved joblib model: {joblib_path}")
    print(f"Saved pickle model: {pickle_path}")

    # Reload both models and confirm they still make the same predictions.
    joblib_model = load_with_joblib(joblib_path)
    pickle_model = load_with_pickle(pickle_path)

    joblib_accuracy, joblib_predictions = evaluate_model(
        joblib_model, X_test, y_test, "Joblib-loaded model", class_names
    )
    pickle_accuracy, pickle_predictions = evaluate_model(
        pickle_model, X_test, y_test, "Pickle-loaded model", class_names
    )

    predictions_match = np.array_equal(joblib_predictions, pickle_predictions)
    print(f"\\nDo both loaded models predict identically? {predictions_match}")

    results = pd.DataFrame([
        {"serialization": "joblib", "accuracy": joblib_accuracy},
        {"serialization": "pickle", "accuracy": pickle_accuracy},
    ])
    results.to_csv(OUTPUT_DIR / "serialization_results.csv", index=False)

    if not predictions_match:
        raise RuntimeError("The joblib and pickle models produced different predictions.")

    print(f"Saved comparison: {OUTPUT_DIR / 'serialization_results.csv'}")


if __name__ == "__main__":
    main()
