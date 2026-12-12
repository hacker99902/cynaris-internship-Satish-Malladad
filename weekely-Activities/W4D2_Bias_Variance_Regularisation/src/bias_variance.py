"""
W4D2: Bias-Variance Tradeoff and Regularisation.

Standalone exercise using Scikit-Learn's built-in Diabetes regression dataset.
Independent of the AI Capstone.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
POLYNOMIAL_DEGREES = [1, 2, 3, 4]
ALPHA_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")


def load_dataset():
    """Load regression features and target from the built-in Diabetes dataset."""
    dataset = load_diabetes(as_frame=True)
    return dataset.data, dataset.target


def build_polynomial_model(degree):
    """Build a polynomial regression pipeline for a selected degree."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("polynomial", PolynomialFeatures(degree=degree, include_bias=False)),
        ("regressor", LinearRegression()),
    ])


def build_ridge_model(alpha):
    """Build a standardised Ridge regression pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=alpha)),
    ])


def build_lasso_model(alpha):
    """Build a standardised Lasso regression pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Lasso(alpha=alpha, max_iter=20000)),
    ])


def evaluate_regression(model, X_train, X_test, y_train, y_test):
    """Fit a model and return train/test mean squared error."""
    model.fit(X_train, y_train)
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
    return (
        mean_squared_error(y_train, train_predictions),
        mean_squared_error(y_test, test_predictions),
    )


def run_bias_variance_experiment(X_train, X_test, y_train, y_test):
    """Compare training and test error as polynomial model complexity increases."""
    rows = []
    for degree in POLYNOMIAL_DEGREES:
        model = build_polynomial_model(degree)
        train_mse, test_mse = evaluate_regression(
            model, X_train, X_test, y_train, y_test
        )
        rows.append({
            "experiment": "polynomial_degree",
            "setting": degree,
            "train_mse": train_mse,
            "test_mse": test_mse,
        })
        print(
            f"Polynomial degree {degree}: "
            f"train MSE={train_mse:.2f}, test MSE={test_mse:.2f}"
        )
    return pd.DataFrame(rows)


def run_regularisation_experiment(X_train, X_test, y_train, y_test):
    """Compare Ridge and Lasso errors and coefficient sizes over alpha values."""
    rows = []
    fitted_models = {}

    for model_name, builder in [("Ridge", build_ridge_model), ("Lasso", build_lasso_model)]:
        for alpha in ALPHA_VALUES:
            model = builder(alpha)
            train_mse, test_mse = evaluate_regression(
                model, X_train, X_test, y_train, y_test
            )
            coefficients = model.named_steps["regressor"].coef_
            rows.append({
                "experiment": model_name.lower(),
                "setting": alpha,
                "train_mse": train_mse,
                "test_mse": test_mse,
                "coefficient_l1_sum": float(np.abs(coefficients).sum()),
                "nonzero_coefficients": int(np.count_nonzero(coefficients)),
            })
            fitted_models[(model_name, alpha)] = model
            print(
                f"{model_name} alpha={alpha}: train MSE={train_mse:.2f}, "
                f"test MSE={test_mse:.2f}, "
                f"nonzero coefficients={np.count_nonzero(coefficients)}"
            )

    return pd.DataFrame(rows), fitted_models


def save_bias_variance_plot(results):
    """Save training and test MSE against polynomial degree."""
    plt.figure(figsize=(8, 5))
    plt.plot(results["setting"], results["train_mse"], marker="o", label="Training MSE")
    plt.plot(results["setting"], results["test_mse"], marker="o", label="Test MSE")
    plt.xlabel("Polynomial Degree (Model Complexity)")
    plt.ylabel("Mean Squared Error")
    plt.title("Bias-Variance Demonstration")
    plt.xticks(POLYNOMIAL_DEGREES)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bias_variance_curve.png", dpi=150)
    plt.close()


def save_regularisation_plot(results):
    """Save test MSE and coefficient magnitude against regularisation strength."""
    plt.figure(figsize=(8, 5))
    for model_name in ["ridge", "lasso"]:
        subset = results[results["experiment"] == model_name].sort_values("setting")
        plt.plot(subset["setting"], subset["test_mse"], marker="o", label=f"{model_name.title()} test MSE")
    plt.xscale("log")
    plt.xlabel("Alpha (Regularisation Strength)")
    plt.ylabel("Test Mean Squared Error")
    plt.title("Ridge vs Lasso Regularisation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "regularisation_curve.png", dpi=150)
    plt.close()


def main():
    """Run polynomial complexity and regularisation experiments."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print("===== Bias-Variance: Polynomial Model Complexity =====")
    complexity_results = run_bias_variance_experiment(
        X_train, X_test, y_train, y_test
    )
    complexity_results.to_csv(OUTPUT_DIR / "bias_variance_results.csv", index=False)
    save_bias_variance_plot(complexity_results)

    print("\\n===== Regularisation: Ridge and Lasso =====")
    regularisation_results, fitted_models = run_regularisation_experiment(
        X_train, X_test, y_train, y_test
    )
    regularisation_results.to_csv(
        OUTPUT_DIR / "regularisation_results.csv", index=False
    )
    save_regularisation_plot(regularisation_results)

    # Pick the lowest test-MSE model for this learning exercise and save it.
    # The test set is used here for demonstration/model comparison, not as an
    # unbiased final estimate after repeated model selection.
    all_candidates = []
    for degree in POLYNOMIAL_DEGREES:
        model = build_polynomial_model(degree)
        _, test_mse = evaluate_regression(model, X_train, X_test, y_train, y_test)
        all_candidates.append((test_mse, f"Polynomial degree {degree}", model))
    for (model_name, alpha), model in fitted_models.items():
        test_mse = mean_squared_error(y_test, model.predict(X_test))
        all_candidates.append((test_mse, f"{model_name} alpha={alpha}", model))

    best_mse, best_description, best_model = min(all_candidates, key=lambda item: item[0])
    joblib.dump(best_model, MODEL_DIR / "best_regularised_model.joblib")

    with open(MODEL_DIR / "model_summary.txt", "w", encoding="utf-8") as file:
        file.write(f"Selected demonstration model: {best_description}\\n")
        file.write(f"Test MSE: {best_mse:.4f}\\n")

    print(f"\\nLowest comparison test MSE: {best_description} ({best_mse:.2f})")
    print("Saved results, plots and best_regularised_model.joblib.")


if __name__ == "__main__":
    main()
