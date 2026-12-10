from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE / "data" / "processed" / "engineered_dataset.csv")
target = "Survived"

# Drop target, free-text name, raw date, and passenger identifier from predictors.
X = df.drop(columns=[target, "Name", "BookingDate", "PassengerId"], errors="ignore")
y = df[target]
numeric = X.select_dtypes(include="number").columns.tolist()
categorical = X.select_dtypes(exclude="number").columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, numeric),
    ("categorical", categorical_pipe, categorical)
])
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Train rows:", len(X_train))
print("Test rows:", len(X_test))
print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
print("\nClassification report:")
print(classification_report(y_test, predictions, zero_division=0))

# Stratified folds preserve class proportions. Pipeline refits imputation,
# encoding, and scaling independently inside every fold to avoid leakage.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
print("\n5-fold cross-validation accuracy:")
print("Fold scores:", scores)
print(f"Mean: {scores.mean():.4f} +/- {scores.std():.4f}")
