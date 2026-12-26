
"""
Beginner-friendly Logistic Regression classification example.

Dataset: Breast Cancer Wisconsin (built into scikit-learn)
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# 1. Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


def main():

    # 2. Load the dataset
    dataset = load_breast_cancer()

    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    y = pd.Series(dataset.target, name="target")

    print("Dataset shape:", X.shape)

    print("\nFirst five rows:")
    print(X.head())

    # 3. Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # 4. Scale the features
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Train Logistic Regression
    model = LogisticRegression(max_iter=1000)

    model.fit(X_train_scaled, y_train)

    # 6. Save trained model and scaler
    joblib.dump(
        model,
        "models/logistic_regression.joblib"
    )

    joblib.dump(
        scaler,
        "models/scaler.joblib"
    )

    print("\nTrained model and scaler saved successfully!")

    # 7. Predict classes
    predictions = model.predict(X_test_scaled)

    # 8. Evaluate the model
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions)

    recall = recall_score(y_test, predictions)

    f1 = f1_score(y_test, predictions)

    print("\nModel Evaluation")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=dataset.target_names
        )
    )

    # 9. Save evaluation results
    results = pd.DataFrame([{
        "model": "LogisticRegression",
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }])

    results.to_csv(
        "models/classification_results.csv",
        index=False
    )

    # 10. Save sample predictions
    prediction_sample = pd.DataFrame({
        "actual": dataset.target_names[y_test.to_numpy()],
        "predicted": dataset.target_names[predictions]
    })

    prediction_sample.head(5).to_csv(
        "models/prediction_sample.csv",
        index=False
    )

    # 11. Plot confusion matrix
    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=dataset.target_names
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title("Logistic Regression - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        "outputs/confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # 12. Plot predicted probabilities
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    plt.figure(figsize=(7, 4))

    plt.hist(
        probabilities,
        bins=20,
        edgecolor="black"
    )

    plt.xlabel("Predicted probability for class 1")
    plt.ylabel("Number of records")
    plt.title("Logistic Regression - Predicted Probabilities")

    plt.tight_layout()

    plt.savefig(
        "outputs/predicted_probabilities.png",
        dpi=150
    )

    plt.close()

    # 13. Display saved files
    print("\nSaved model files:")
    print("models/logistic_regression.joblib")
    print("models/scaler.joblib")

    print("\nSaved CSV files:")
    print("models/classification_results.csv")
    print("models/prediction_sample.csv")

    print("\nSaved plots:")
    print("outputs/confusion_matrix.png")
    print("outputs/predicted_probabilities.png")


if __name__ == "__main__":
    main()
