"""W3D3 capstone task: train a shallow Decision Tree and export its rules.

Run this file from the AI Capstone project root. It expects:
- data/cleaned_dataset.csv
- preprocessing/pipeline.py with preprocess(df, fit=False)
- models/results.csv (optional; created if missing)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# Make the capstone root importable when this file is run from that root.
sys.path.insert(0, ".")
from preprocessing.pipeline import preprocess


def main():
    # 1. Load the already-cleaned capstone dataset.
    df = pd.read_csv("data/cleaned_dataset.csv")
    X, y = preprocess(df, fit=False)

    # Get feature names whether preprocessing returns a DataFrame or array.
    if hasattr(X, "columns"):
        feature_names = list(X.columns)
    else:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    # 2. Split the data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Train the shallow Decision Tree requested by the task.
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    score = accuracy_score(y_test, predictions)
    print(f"Decision Tree accuracy: {score:.4f}")

    # 4. Export human-readable rules.
    rules = export_text(model, feature_names=feature_names)
    os.makedirs("models", exist_ok=True)
    with open("models/decision_tree_rules.txt", "w", encoding="utf-8") as file:
        file.write(rules)

    # 5. Plot feature importances.
    importance = pd.Series(
        model.feature_importances_, index=feature_names
    ).sort_values(ascending=False)

    plt.figure(figsize=(8, 5))
    importance.head(10).sort_values().plot(kind="barh")
    plt.xlabel("Importance")
    plt.title("Decision Tree Feature Importances")
    plt.tight_layout()
    plt.savefig("models/feature_importances.png", dpi=150)
    plt.close()

    # 6. Append the score to the existing results file.
    results_path = "models/results.csv"
    new_result = pd.DataFrame([{
        "model": "decision_tree",
        "metric": "accuracy",
        "score": score,
    }])

    if os.path.exists(results_path):
        old_results = pd.read_csv(results_path)
        results = pd.concat([old_results, new_result], ignore_index=True)
    else:
        results = new_result

    results.to_csv(results_path, index=False)

    print("\nTop 5 important features:")
    print(importance.head(5).to_string())
    print("\nSaved:")
    print("models/decision_tree_rules.txt")
    print("models/feature_importances.png")
    print("models/results.csv")


if __name__ == "__main__":
    main()
