"""W3D3: Decision Trees and Random Forests.

A simple, self-contained classification exercise using scikit-learn's
built-in Breast Cancer Wisconsin dataset.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


def main():
    # 1. Load a real classification dataset.
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target

    print("Dataset shape:", X.shape)
    print("\nFirst five rows:")
    print(X.head())

    # 2. Split data into training and testing sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Train a shallow Decision Tree to limit overfitting.
    tree_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    tree_model.fit(X_train, y_train)
    tree_predictions = tree_model.predict(X_test)
    tree_accuracy = accuracy_score(y_test, tree_predictions)

    print(f"\nDecision Tree accuracy: {tree_accuracy:.4f}")
    print("\nDecision Tree classification report:")
    print(classification_report(
        y_test, tree_predictions, target_names=dataset.target_names
    ))

    # 4. Train a Random Forest for comparison.
    forest_model = RandomForestClassifier(
        n_estimators=100, random_state=42
    )
    forest_model.fit(X_train, y_train)
    forest_predictions = forest_model.predict(X_test)
    forest_accuracy = accuracy_score(y_test, forest_predictions)

    print(f"Random Forest accuracy: {forest_accuracy:.4f}")

    # 5. Save readable Decision Tree rules.
    rules = export_text(
        tree_model, feature_names=list(X.columns)
    )
    (MODELS_DIR / "decision_tree_rules.txt").write_text(
        rules, encoding="utf-8"
    )

    # 6. Save a plot of the Decision Tree.
    plt.figure(figsize=(20, 10))
    plot_tree(
        tree_model,
        feature_names=list(X.columns),
        class_names=list(dataset.target_names),
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=7,
    )
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "decision_tree.png", dpi=150)
    plt.close()

    # 7. Save feature importances from the Random Forest.
    importance = pd.Series(
        forest_model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)

    plt.figure(figsize=(9, 6))
    importance.head(10).sort_values().plot(kind="barh")
    plt.xlabel("Importance")
    plt.title("Top 10 Random Forest Feature Importances")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "feature_importances.png", dpi=150)
    plt.close()

    # 8. Save the trained models and results.
    joblib.dump(tree_model, MODELS_DIR / "decision_tree.joblib")
    joblib.dump(forest_model, MODELS_DIR / "random_forest.joblib")

    results = pd.DataFrame([
        {"model": "DecisionTreeClassifier", "metric": "accuracy",
         "score": tree_accuracy},
        {"model": "RandomForestClassifier", "metric": "accuracy",
         "score": forest_accuracy},
    ])
    results.to_csv(MODELS_DIR / "results.csv", index=False)

    print("\nTop 5 important features:")
    print(importance.head(5).to_string())
    print("\nSaved rules, plots, models, and results in the project folders.")


if __name__ == "__main__":
    main()
