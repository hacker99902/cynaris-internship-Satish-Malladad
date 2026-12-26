import numpy as np
import pandas as pd
import pytest
from preprocessing.pipeline import preprocess, engineer_features


@pytest.fixture
def sample_df():
    # Enough rows/classes for a stable stratified split in the main script.
    n = 30
    return pd.DataFrame({
        "PassengerId": range(1, n + 1),
        "Survived": [0, 1] * 15,
        "Pclass": [1, 2, 3] * 10,
        "Sex": ["female", "male", "female"] * 10,
        "Age": [22, np.nan, 35] * 10,
        "Fare": [7.25, 71.8, np.nan] * 10,
        "SibSp": [1, 0, 2] * 10,
        "Parch": [0, 1, 0] * 10,
        "Embarked": ["S", "C", np.nan] * 10,
        "Name": [f"Passenger {i}" for i in range(n)],
        "BookingDate": pd.date_range("2024-01-01", periods=n).astype(str),
    })


def test_engineering_creates_derived_features(sample_df):
    engineered = engineer_features(sample_df)
    assert {"FamilySize", "Fare_log", "AgeGroup",
            "BookingYear", "BookingMonth", "BookingDayOfWeek"}.issubset(engineered.columns)
    assert "PassengerId" not in engineered.columns
    assert "Name" not in engineered.columns


def test_preprocess_fit_and_transform_shapes(sample_df, tmp_path):
    artifact = tmp_path / "preprocessor.pkl"
    train = sample_df.iloc[:24].copy()
    test = sample_df.iloc[24:].copy()
    X_train, y_train = preprocess(train, fit=True, pipeline_path=artifact)
    X_test, y_test = preprocess(test, fit=False, pipeline_path=artifact)
    assert X_train.shape[0] == len(train)
    assert X_test.shape[0] == len(test)
    assert len(y_train) == len(train)
    assert len(y_test) == len(test)
    assert X_train.shape[1] == X_test.shape[1]
    assert artifact.exists()


def test_transform_without_fitted_pipeline_raises(sample_df, tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess(sample_df, fit=False, pipeline_path=tmp_path / "missing.pkl")


def test_missing_values_are_handled(sample_df, tmp_path):
    X, y = preprocess(sample_df, fit=True, pipeline_path=tmp_path / "prep.pkl")
    values = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    assert np.isfinite(values).all()
    assert y is not None
