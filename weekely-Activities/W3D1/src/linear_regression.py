
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


def main():

    # 1. Load dataset
    dataset = load_diabetes(as_frame=True)
    X = dataset.data
    y = dataset.target

    print("Dataset shape:", X.shape)
    print("Features:", list(X.columns))
    print("\nFirst five rows:")
    print(X.head())

    # 2. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Create models
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1, max_iter=10000),
    }

    results = []
    prediction_data = pd.DataFrame({
        "actual": y_test.reset_index(drop=True)
    })

    # 5. Train and evaluate models
    for name, model in models.items():

        model.fit(X_train_scaled, y_train)

        predictions = model.predict(X_test_scaled)

        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
        })

        prediction_data[name] = predictions

        print(f"\n{name}")
        print("Intercept:", round(float(model.intercept_), 3))
        print("Coefficients:", np.round(model.coef_, 3))
        print(
            f"MSE: {mse:.3f} | RMSE: {rmse:.3f} | "
            f"MAE: {mae:.3f} | R2: {r2:.3f}"
        )

    # 6. Save trained models
    joblib.dump(
        models["LinearRegression"],
        MODELS_DIR / "linear_regression.joblib"
    )

    joblib.dump(
        models["Ridge"],
        MODELS_DIR / "ridge.joblib"
    )

    joblib.dump(
        models["Lasso"],
        MODELS_DIR / "lasso.joblib"
    )

    # Save scaler used during training
    joblib.dump(
        scaler,
        MODELS_DIR / "scaler.joblib"
    )

    print("\nTrained models and scaler saved successfully!")

    # 7. Save comparison and predictions
    results_df = pd.DataFrame(results).sort_values("RMSE")

    results_df.to_csv(
        MODELS_DIR / "results.csv",
        index=False
    )

    prediction_data.to_csv(
        MODELS_DIR / "linear_predictions.csv",
        index=False
    )

    print("\n=== Model Comparison ===")
    print(results_df.round(3).to_string(index=False))

    print("\nFirst five predictions:")
    print(prediction_data.head().round(2).to_string(index=False))

    # 8. Predicted vs Actual plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for axis, (name, model) in zip(axes, models.items()):

        predictions = prediction_data[name]

        axis.scatter(y_test, predictions, alpha=0.6)

        low = min(y_test.min(), predictions.min())
        high = max(y_test.max(), predictions.max())

        axis.plot([low, high], [low, high], "r--")

        axis.set_title(name)
        axis.set_xlabel("Actual")
        axis.set_ylabel("Predicted")

    fig.tight_layout()

    fig.savefig(
        OUTPUTS_DIR / "predicted_vs_actual.png",
        dpi=150
    )

    plt.close(fig)

    # 9. Residual plot
    linear_predictions = prediction_data["LinearRegression"]

    residuals = (
        y_test.reset_index(drop=True) - linear_predictions
    )

    plt.figure(figsize=(7, 4))

    plt.scatter(linear_predictions, residuals, alpha=0.6)
    plt.axhline(0, color="red", linestyle="--")

    plt.xlabel("Predicted values")
    plt.ylabel("Residuals (actual - predicted)")
    plt.title("Linear Regression Residual Plot")

    plt.tight_layout()

    plt.savefig(
        OUTPUTS_DIR / "residuals.png",
        dpi=150
    )

    plt.close()

    # 10. Display saved files
    print("\nSaved model files:")

    print(MODELS_DIR / "linear_regression.joblib")
    print(MODELS_DIR / "ridge.joblib")
    print(MODELS_DIR / "lasso.joblib")
    print(MODELS_DIR / "scaler.joblib")

    print("\nSaved CSV files:")
    print(MODELS_DIR / "results.csv")
    print(MODELS_DIR / "linear_predictions.csv")

    print("\nSaved plots:")
    print(OUTPUTS_DIR / "predicted_vs_actual.png")
    print(OUTPUTS_DIR / "residuals.png")


if __name__ == "__main__":
    main()
