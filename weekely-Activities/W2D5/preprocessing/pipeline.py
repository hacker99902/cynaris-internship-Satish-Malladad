"""
Reusable Titanic preprocessing pipeline for Week 2 Day 5.

The function separates the target, engineers reusable features, and applies
fitted imputation, categorical encoding, and numeric scaling transformations.
Fit on training data only; pass fit=False for validation, test, or serving data.
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Survived"
DEFAULT_PIPELINE_PATH = Path(__file__).resolve().parents[1] / "models" / "preprocessor.pkl"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic Titanic-derived features without fitting on data."""
    data = df.copy()

    if {"SibSp", "Parch"}.issubset(data.columns):
        data["FamilySize"] = data["SibSp"] + data["Parch"] + 1

    if "Fare" in data.columns:
        fare = pd.to_numeric(data["Fare"], errors="coerce").clip(lower=0)
        data["Fare_log"] = np.log1p(fare)

    if "Age" in data.columns:
        age = pd.to_numeric(data["Age"], errors="coerce")
        data["AgeGroup"] = pd.cut(
            age,
            bins=[-np.inf, 12, 18, 35, 60, np.inf],
            labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"]
        ).astype("object")

    if "BookingDate" in data.columns:
        date = pd.to_datetime(data["BookingDate"], errors="coerce")
        data["BookingYear"] = date.dt.year
        data["BookingMonth"] = date.dt.month
        data["BookingDayOfWeek"] = date.dt.day_of_week

    # Remove identifiers/free text/raw date after extracting useful date features.
    data = data.drop(columns=["PassengerId", "Name", "BookingDate"], errors="ignore")
    return data


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build numeric and categorical preprocessing using detected column types."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def preprocess(
    df: pd.DataFrame,
    fit: bool = False,
    pipeline_path: str | Path = DEFAULT_PIPELINE_PATH,
):
    """
    Clean, engineer, encode, and scale a Titanic-style DataFrame.
    Use fit=True on training data; fit=False reuses the saved fitted transformer.
    Returns transformed feature matrix X and target y (or None if absent).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    data = engineer_features(df)
    y = data[TARGET].copy() if TARGET in data.columns else None
    X = data.drop(columns=[TARGET], errors="ignore")

    # Remove columns that are entirely missing in this input; the fitted
    # transformer still governs expected columns when transforming later data.
    path = Path(pipeline_path)
    if fit:
        transformer = build_preprocessor(X)
        X_transformed = transformer.fit_transform(X)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(transformer, file)
    else:
        if not path.exists():
            raise FileNotFoundError(
                f"No fitted preprocessing pipeline found at {path}. "
                "Run preprocess(training_df, fit=True) first."
            )
        with path.open("rb") as file:
            transformer = pickle.load(file)
        X_transformed = transformer.transform(X)

    return X_transformed, y


def load_data(filepath: str | Path) -> pd.DataFrame:
    """Load a CSV file and return its contents as a DataFrame."""
    frame = pd.read_csv(filepath)
    print("Loaded dataset:", frame.shape)
    return frame


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    root = Path(__file__).resolve().parents[1]
    input_path = root / "data" / "raw" / "titanic.csv"
    df = load_data(input_path)

    print("\nEDA sanity checks")
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum())
    print("Data types:\n", df.dtypes)

    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}' in the dataset")

    # Split raw rows before fitting any imputer, encoder, or scaler.
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    X_train, y_train = preprocess(train_df, fit=True)
    X_test, y_test = preprocess(test_df, fit=False)

    print("\nPipeline completed successfully")
    print("Train feature shape:", X_train.shape, "| train target:", y_train.shape)
    print("Test feature shape:", X_test.shape, "| test target:", y_test.shape)
    print("Saved fitted transformer:", root / "models" / "preprocessor.pkl")

    # Save a compact run summary; keep transformed matrices in NumPy format.
    import scipy.sparse
    if scipy.sparse.issparse(X_train):
        X_train = X_train.toarray()
        X_test = X_test.toarray()
    np.save(root / "data" / "processed" / "X_train.npy", X_train)
    np.save(root / "data" / "processed" / "X_test.npy", X_test)
    y_train.to_csv(root / "data" / "processed" / "y_train.csv", index=False)
    y_test.to_csv(root / "data" / "processed" / "y_test.csv", index=False)
