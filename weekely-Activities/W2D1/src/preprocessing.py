
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif


# ==================================================
# 1. PATHS AND DATA LOADING
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "titanic.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("TITANIC FEATURE ENGINEERING AND PREPROCESSING")
print("=" * 55)

print("\nDataset loaded:", df.shape)


# ==================================================
# 2. FEATURE ENGINEERING
# ==================================================

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

df["Title"] = (
    df["Name"]
    .str.extract(r",\s*([^.]*)\.", expand=False)
    .str.strip()
)

df["Deck"] = df["Cabin"].str[0].fillna("Unknown")

df["PclassLevel"] = df["Pclass"].map({
    1: "First",
    2: "Second",
    3: "Third"
})

print("\nFeature engineering completed.")
print("New features: FamilySize, IsAlone, Title, Deck, PclassLevel")


# ==================================================
# 3. LABEL ENCODING DEMONSTRATION
# ==================================================

label_encoder = LabelEncoder()

df["Sex_Label_Demo"] = label_encoder.fit_transform(df["Sex"])

print("\nLabelEncoder demonstration:")

label_mapping = dict(
    zip(
        label_encoder.classes_,
        label_encoder.transform(label_encoder.classes_)
    )
)

print(label_mapping)

# LabelEncoder is demonstrated here only.
# For nominal input features, OneHotEncoder is used
# in the main preprocessing pipeline.


# ==================================================
# 4. SELECT FEATURES AND TARGET
# ==================================================

numeric_features = [
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
]

categorical_features = [
    "Sex",
    "Embarked",
    "Title",
    "Deck",
]

ordinal_features = ["PclassLevel"]

X = df[
    numeric_features
    + categorical_features
    + ordinal_features
].copy()

y = df["Survived"].copy()


# ==================================================
# 5. TRAIN-TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==================================================
# 6. ENCODING AND PREPROCESSING PIPELINES
# ==================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )),
])

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[["First", "Second", "Third"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
    ("ordinal", ordinal_pipeline, ordinal_features),
])


# Fit only on training data to prevent data leakage.
X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

print("\nEncoded training shape:", X_train_encoded.shape)
print("Encoded testing shape:", X_test_encoded.shape)

encoded_df = pd.DataFrame(
    X_train_encoded,
    columns=feature_names
)

encoded_df.to_csv(
    RESULTS_DIR / "encoded_training_data.csv",
    index=False
)


# ==================================================
# 7. SCALING COMPARISON
# ==================================================

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
}

# Impute using training data only.
imputer = SimpleImputer(strategy="median")

numeric_train = imputer.fit_transform(
    X_train[numeric_features]
)

scaling_results = []

for scaler_name, scaler in scalers.items():

    # Apply the selected scaler.
    scaled_data = scaler.fit_transform(numeric_train)

    scaled_df = pd.DataFrame(
        scaled_data,
        columns=numeric_features
    )

    # Store statistical comparison.
    scaling_results.append({
        "Scaler": scaler_name,
        "Age_Mean": scaled_df["Age"].mean(),
        "Age_Std": scaled_df["Age"].std(),
        "Fare_Mean": scaled_df["Fare"].mean(),
        "Fare_Std": scaled_df["Fare"].std(),
    })

    # ----------------------------------------------
    # BEFORE AND AFTER SCALING DISTRIBUTIONS
    # ----------------------------------------------

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 8)
    )

    features_to_plot = ["Age", "Fare", "FamilySize"]

    for col, feature in enumerate(features_to_plot):

        feature_index = numeric_features.index(feature)

        # Before scaling
        original_values = numeric_train[:, feature_index]

        axes[0, col].hist(
            original_values,
            bins=25,
            edgecolor="black"
        )

        axes[0, col].set_title(
            f"{feature} - Before Scaling"
        )

        axes[0, col].set_xlabel("Original value")
        axes[0, col].set_ylabel("Frequency")

        # After scaling
        axes[1, col].hist(
            scaled_df[feature],
            bins=25,
            edgecolor="black"
        )

        axes[1, col].set_title(
            f"{feature} - {scaler_name}"
        )

        axes[1, col].set_xlabel("Scaled value")
        axes[1, col].set_ylabel("Frequency")

    plt.suptitle(
        f"Before and After Scaling - {scaler_name}",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{scaler_name}_distributions.png"
    )

    plt.close()


# Save scaling comparison.
scaling_comparison_df = pd.DataFrame(scaling_results)

scaling_comparison_df.to_csv(
    RESULTS_DIR / "scaling_comparison.csv",
    index=False
)

print("\nScaling comparison:")
print(scaling_comparison_df.to_string(index=False))


# ==================================================
# 8. FEATURE SELECTION - SELECT TOP 5
# ==================================================

selector = SelectKBest(
    score_func=f_classif,
    k=5
)

X_train_selected = selector.fit_transform(
    X_train_encoded,
    y_train
)

# Get selected features and scores.
selected_mask = selector.get_support()

selected_features = feature_names[selected_mask]
selected_scores = selector.scores_[selected_mask]

feature_selection_df = pd.DataFrame({
    "Feature": selected_features,
    "F_Score": selected_scores,
})

feature_selection_df = feature_selection_df.sort_values(
    by="F_Score",
    ascending=False
)

feature_selection_df.to_csv(
    RESULTS_DIR / "top_5_features.csv",
    index=False
)

print("\nTop 5 selected features:")
print(feature_selection_df.to_string(index=False))


# ==================================================
# 9. FEATURE SELECTION VISUALIZATION
# ==================================================

plt.figure(figsize=(10, 5))

plt.barh(
    feature_selection_df["Feature"],
    feature_selection_df["F_Score"]
)

plt.xlabel("ANOVA F-Score")
plt.ylabel("Feature")
plt.title("Top 5 Selected Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "top_5_features.png"
)

plt.close()


# ==================================================
# 10. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nTasks completed:")
print("1. LabelEncoder demonstration")
print("2. OneHotEncoder")
print("3. OrdinalEncoder")
print("4. StandardScaler")
print("5. MinMaxScaler")
print("6. RobustScaler")
print("7. Before/after scaling visualizations")
print("8. SelectKBest - Top 5 features")
print("9. Feature engineering")
print("10. Train-test split to prevent data leakage")

print("\nResults saved in:")
print(RESULTS_DIR)
