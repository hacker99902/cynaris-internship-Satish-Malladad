from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "engineered_dataset.csv"
MODELS = BASE / "models"
RESULTS = BASE / "results"
DOCS = BASE / "docs"
for folder in (MODELS, RESULTS, DOCS):
    folder.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
target = "Survived"
# Keep identifiers and the target out of the feature scaling step.
numeric_cols = [
    c for c in ["Pclass", "Age", "Fare", "SibSp", "Parch", "FamilySize",
                "Fare_log", "BookingYear", "BookingMonth", "BookingDayOfWeek"]
    if c in df.columns
]
X = df[numeric_cols].copy()
y = df[target].copy()

# Split BEFORE fitting preprocessing to prevent test-set information leakage.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
imputer = SimpleImputer(strategy="median")
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler()
}
comparison = []
for name, scaler in scalers.items():
    train_scaled = scaler.fit_transform(X_train_imputed)
    test_scaled = scaler.transform(X_test_imputed)
    comparison.append({
        "scaler": name,
        "train_mean_first_feature": float(np.mean(train_scaled[:, 0])),
        "train_std_first_feature": float(np.std(train_scaled[:, 0])),
        "test_rows_transformed": int(test_scaled.shape[0])
    })
pd.DataFrame(comparison).to_csv(RESULTS / "scaler_comparison.csv", index=False)

# StandardScaler is selected as a baseline for gradient/distance-sensitive models.
# Persist only the scaler fitted on training data; serving must reuse these exact parameters.
selected_scaler = StandardScaler()
X_train_scaled = selected_scaler.fit_transform(X_train_imputed)
with open(MODELS / "scaler.pkl", "wb") as f:
    pickle.dump(selected_scaler, f)
with open(MODELS / "imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)
with open(MODELS / "scaling_columns.pkl", "wb") as f:
    pickle.dump(numeric_cols, f)

# Side-by-side distributions for the first four numeric columns.
n = min(4, len(numeric_cols))
fig, axes = plt.subplots(n, 2, figsize=(11, 3 * n))
if n == 1:
    axes = np.array([axes])
for i, col in enumerate(numeric_cols[:n]):
    axes[i, 0].hist(X_train[col].dropna(), bins=20, edgecolor="black")
    axes[i, 0].set_title(f"{col} - before")
    axes[i, 1].hist(X_train_scaled[:, i], bins=20, edgecolor="black")
    axes[i, 1].set_title(f"{col} - after StandardScaler")
fig.tight_layout()
fig.savefig(DOCS / "scaling_comparison.png", dpi=160)
plt.close(fig)

print("Dataset shape:", df.shape)
print("Numeric features:", numeric_cols)
print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
print("Scaler comparison saved:", RESULTS / "scaler_comparison.csv")
print("Saved:", MODELS / "scaler.pkl")
print("Saved:", DOCS / "scaling_comparison.png")
