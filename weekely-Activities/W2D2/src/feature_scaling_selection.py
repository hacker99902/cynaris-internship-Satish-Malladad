from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif, chi2, RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler, Normalizer
)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "sample_dataset.csv"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Survived"
df = pd.read_csv(RAW_FILE)

# Separate target and features. Split before fitting preprocessing/scalers.
X = df.drop(columns=[TARGET, "PassengerId"], errors="ignore")
y = df[TARGET]
numeric_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Impute and encode categorical features; leave numeric imputation for scaling pipelines.
numeric_imputer = SimpleImputer(strategy="median")
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

# For plotting, impute numeric training columns only.
X_num_train = pd.DataFrame(
    numeric_imputer.fit_transform(X_train[numeric_cols]),
    columns=numeric_cols, index=X_train.index
)

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
    "Normalizer": Normalizer()
}

# One image per feature, comparing raw and scaled distributions.
for col in numeric_cols:
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.5))
    axes[0].hist(X_num_train[col], bins=20, edgecolor="black")
    axes[0].set_title("Before")
    for ax, (name, scaler) in zip(axes[1:], scalers.items()):
        values = scaler.fit_transform(X_num_train[[col]]).ravel()
        ax.hist(values, bins=20, edgecolor="black")
        ax.set_title(name)
    fig.suptitle(f"{col}: before and after scaling")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"scaling_{col.lower()}.png", dpi=160)
    plt.close(fig)

# Prepare common one-hot encoded matrix for feature selection.
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ]), numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
], verbose_feature_names_out=True)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()

# f_classif can use standardized values (including negatives).
f_selector = SelectKBest(score_func=f_classif, k=min(5, X_train_encoded.shape[1]))
f_selector.fit(X_train_encoded, y_train)
f_scores = pd.DataFrame({
    "feature": feature_names,
    "score": f_selector.scores_,
    "selected": f_selector.get_support()
}).sort_values("score", ascending=False)
f_scores.to_csv(RESULTS_DIR / "selectkbest_f_classif.csv", index=False)

# chi2 requires non-negative values, so use a separate MinMax-scaled matrix.
chi_preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler())
    ]), numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
], verbose_feature_names_out=True)
X_train_chi = chi_preprocessor.fit_transform(X_train)
chi_names = chi_preprocessor.get_feature_names_out()
chi_selector = SelectKBest(score_func=chi2, k=min(5, X_train_chi.shape[1]))
chi_selector.fit(X_train_chi, y_train)
chi_scores = pd.DataFrame({
    "feature": chi_names,
    "score": chi_selector.scores_,
    "selected": chi_selector.get_support()
}).sort_values("score", ascending=False)
chi_scores.to_csv(RESULTS_DIR / "selectkbest_chi2.csv", index=False)

# RFE with LogisticRegression, using the standardized encoded training matrix.
rfe_model = LogisticRegression(max_iter=2000, solver="liblinear", random_state=42)
rfe = RFE(estimator=rfe_model, n_features_to_select=min(5, X_train_encoded.shape[1]))
rfe.fit(X_train_encoded, y_train)
rfe_report = pd.DataFrame({
    "feature": feature_names,
    "selected": rfe.support_,
    "ranking": rfe.ranking_
}).sort_values(["selected", "ranking"], ascending=[False, True])
rfe_report.to_csv(RESULTS_DIR / "rfe_feature_ranking.csv", index=False)

print("Scaling plots saved in:", RESULTS_DIR)
print("\nSelectKBest — f_classif top 5:")
print(f_scores.head(5).to_string(index=False))
print("\nSelectKBest — chi2 top 5:")
print(chi_scores.head(5).to_string(index=False))
print("\nRFE — selected top 5:")
print(rfe_report[rfe_report["selected"]].to_string(index=False))
print("\nRFE — eliminated features:")
print(rfe_report[~rfe_report["selected"]].to_string(index=False))
print("\nDone. All preprocessing was fitted using training data only.")
