from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "sample_dataset.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_FILE)
original_columns = list(df.columns)

print("Original shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

# Fill missing numeric values used in feature creation.
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Feature 1: family size. Counts passenger plus siblings/spouse and parents/children.
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Feature 2: log fare. Reduces the influence of very large fare values.
df["Fare_log"] = np.log1p(df["Fare"].clip(lower=0))

# Feature 3: age group, for easier group-level analysis.
df["AgeGroup"] = pd.cut(
    df["Age"], bins=[0, 12, 18, 35, 60, np.inf],
    labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"],
    include_lowest=True
).astype("string")

# Date features, when a date column is available.
booking_date = pd.to_datetime(df["BookingDate"], errors="coerce")
df["BookingMonth"] = booking_date.dt.month
df["BookingDayOfWeek"] = booking_date.dt.dayofweek

new_columns = [c for c in df.columns if c not in original_columns]
print("\nNew features:", new_columns)
print("Feature count:", len(original_columns), "->", len(df.columns))

df[new_columns].describe(include="all").to_csv(RESULTS_DIR / "new_features_summary.csv")
df.isnull().sum().rename("missing_values").to_csv(RESULTS_DIR / "missing_values_after_engineering.csv")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(df["Fare"], bins=25, edgecolor="black")
axes[0].set_title("Fare")
axes[1].hist(df["Fare_log"], bins=25, edgecolor="black")
axes[1].set_title("Fare_log")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "fare_log_comparison.png", dpi=160)
plt.close(fig)

output_file = PROCESSED_DIR / "engineered_dataset.csv"
df.to_csv(output_file, index=False)
print("\nPreview:")
print(df[new_columns].head())
print("\nSaved:", output_file)
