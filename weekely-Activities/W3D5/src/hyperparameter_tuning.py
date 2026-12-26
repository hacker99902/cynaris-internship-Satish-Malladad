"""
W3D5: Hyperparameter tuning with GridSearchCV and RandomizedSearchCV.

This exercise is independent of the AI Capstone. It uses the built-in
Breast Cancer Wisconsin dataset and compares tuned SVM and KNN pipelines.
"""
from pathlib import Path
import joblib
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, train_test_split
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
RANDOM_SEARCH_ITERATIONS = 12
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")


def load_dataset():
    """Return features, target labels and readable class names."""
    dataset = load_breast_cancer(as_frame=True)
    return dataset.data, dataset.target, list(dataset.target_names)


def build_search_spaces():
    """Return compact parameter spaces for both classifiers."""
    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC()),
    ])
    knn_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier()),
    ])

    svm_grid = {
        "classifier__kernel": ["rbf", "linear"],
        "classifier__C": [0.1, 1, 10],
        "classifier__gamma": ["scale", "auto"],
    }
    svm_random = {
        "classifier__kernel": ["rbf", "linear"],
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    }
    knn_grid = {
        "classifier__n_neighbors": [3, 5, 7, 9],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2],
    }
    knn_random = {
        "classifier__n_neighbors": [3, 5, 7, 9, 11, 13, 15],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2],
    }

    return [
        ("SVM GridSearch", svm_pipeline, "grid", svm_grid),
        ("SVM RandomizedSearch", svm_pipeline, "random", svm_random),
        ("KNN GridSearch", knn_pipeline, "grid", knn_grid),
        ("KNN RandomizedSearch", knn_pipeline, "random", knn_random),
    ]


def run_searches(X_train, y_train):
    """Run four CV searches and return their fitted search objects."""
    fitted_searches = []
    for name, estimator, search_type, parameters in build_search_spaces():
        print(f"\\nRunning {name}...")
        if search_type == "grid":
            search = GridSearchCV(
                estimator=estimator,
                param_grid=parameters,
                scoring="accuracy",
                cv=CV_FOLDS,
                n_jobs=-1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=parameters,
                n_iter=RANDOM_SEARCH_ITERATIONS,
                scoring="accuracy",
                cv=CV_FOLDS,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                refit=True,
            )
        search.fit(X_train, y_train)
        fitted_searches.append((name, search))
        print(f"Best CV accuracy: {search.best_score_:.4f}")
        print(f"Best parameters: {search.best_params_}")
    return fitted_searches


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    X, y, target_names = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    searches = run_searches(X_train, y_train)

    # Select using cross-validation score from training data only.
    best_name, best_search = max(searches, key=lambda item: item[1].best_score_)
    best_model = best_search.best_estimator_

    # Evaluate the selected model once on the held-out test set.
    predictions = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, predictions)

    print(f"\\n===== Selected model: {best_name} =====")
    print(f"Best CV accuracy: {best_search.best_score_:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("Classification report:")
    print(classification_report(y_test, predictions, target_names=target_names))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    rows = []
    for name, search in searches:
        rows.append({
            "search": name,
            "best_cv_accuracy": search.best_score_,
            "best_parameters": str(search.best_params_),
        })
    results = pd.DataFrame(rows).sort_values(
        "best_cv_accuracy", ascending=False
    )
    results.to_csv(OUTPUT_DIR / "search_comparison.csv", index=False)

    joblib.dump(best_model, MODEL_DIR / "best_tuned_model.joblib")
    with open(MODEL_DIR / "best_model_summary.txt", "w", encoding="utf-8") as file:
        file.write(f"Selected search: {best_name}\\n")
        file.write(f"Best CV accuracy: {best_search.best_score_:.6f}\\n")
        file.write(f"Test accuracy: {test_accuracy:.6f}\\n")
        file.write(f"Best parameters: {best_search.best_params_}\\n")

    print("\\nSearch comparison:")
    print(results.to_string(index=False))
    print("\\nSaved best_tuned_model.joblib and search_comparison.csv.")


if __name__ == "__main__":
    main()
