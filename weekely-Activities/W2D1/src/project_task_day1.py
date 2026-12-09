
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "titanic.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=== DATASET OVERVIEW ===")
print("Shape:", df.shape)
print("\n=== DESCRIPTIVE STATISTICS ===")
print(df.describe())

# Missing value analysis
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100

missing_report = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": missing_percent
})

print("\n=== MISSING VALUES ===")
print(missing_report[missing_report["Missing_Count"] > 0])

missing_report.to_csv(RESULTS_DIR / "missing_values.csv")

# Target distribution
print("\n=== SURVIVAL DISTRIBUTION ===")
print(df["Survived"].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Survived")
plt.title("Titanic Passenger Survival Distribution")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "survival_distribution.png")
plt.close()

# Numerical feature correlations
numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()

correlation.to_csv(RESULTS_DIR / "correlation_matrix.csv")

# Top 3 feature correlations, excluding self-correlations
corr_pairs = (
    correlation.where(~pd.DataFrame(
        [[i == j for j in correlation.columns]
         for i in correlation.columns],
        index=correlation.index,
        columns=correlation.columns
    ))
    .stack()
    .reset_index()
)

corr_pairs.columns = ["Feature_1", "Feature_2", "Correlation"]
corr_pairs["Absolute_Correlation"] = corr_pairs["Correlation"].abs()

top_correlations = (
    corr_pairs.drop_duplicates(
        subset=["Absolute_Correlation"]
    )
    .sort_values("Absolute_Correlation", ascending=False)
    .head(3)
)

print("\n=== TOP 3 CORRELATIONS ===")
print(top_correlations)

top_correlations.to_csv(
    RESULTS_DIR / "top_correlations.csv", index=False
)

# Numerical distributions
numeric_columns = numeric_df.columns

df[numeric_columns].hist(
    figsize=(12, 9),
    bins=20,
    edgecolor="black"
)

plt.suptitle("Titanic Numerical Feature Distributions")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "numerical_distributions.png")
plt.close()

# Five-point EDA summary
summary = [
    "The dataset contains 891 passenger records and 12 columns.",
    "The target variable Survived contains 549 non-survivors and 342 survivors.",
    "Age has 177 missing values (approximately 19.87%).",
    "Cabin has 687 missing values (approximately 77.10%).",
    "Embarked has 2 missing values (approximately 0.22%)."
]

print("\n=== FIVE-POINT EDA SUMMARY ===")
for point in summary:
    print("-", point)

with open(RESULTS_DIR / "eda_summary.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(f"- {point}" for point in summary))

print("\nEDA completed. Results saved in:", RESULTS_DIR)
