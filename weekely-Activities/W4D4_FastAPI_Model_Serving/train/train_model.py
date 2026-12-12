
from pathlib import Path
import joblib

from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "model.pkl"


def main():

    dataset = load_diabetes(scaled=False)

    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(random_state=42)

    params = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": [0.5, 0.8, 1.0]
    }

    search = RandomizedSearchCV(
        model,
        param_distributions=params,
        n_iter=30,
        cv=5,
        scoring="r2",
        random_state=42,
        n_jobs=-1
    )

    print("Tuning Random Forest...")
    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    predictions = best_model.predict(X_test)

    print("\nBest Parameters:", search.best_params_)
    print("Best CV R2:", search.best_score_)

    print("\nTest Results:")
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
    print("R2:", r2_score(y_test, predictions))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print("\nBest model saved successfully!")


if __name__ == "__main__":
    main()
