from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "sample_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_FILE)
print("Missing values before cleaning:", int(df.isna().sum().sum()))

# Drop columns with more than 40% missing values, if any.
missing_ratio = df.isna().mean()
drop_cols = missing_ratio[missing_ratio > 0.40].index.tolist()
df = df.drop(columns=drop_cols)

# Numeric columns: median. Categorical columns: mode (or Unknown if no mode).
for col in df.select_dtypes(include="number").columns:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(exclude="number").columns:
    if df[col].isna().any():
        modes = df[col].mode()
        fill_value = modes.iloc[0] if not modes.empty else "Unknown"
        df[col] = df[col].fillna(fill_value)

assert int(df.isna().sum().sum()) == 0, "Missing values remain!"
output_file = OUTPUT_DIR / "cleaned_dataset.csv"
df.to_csv(output_file, index=False)

print("Missing values after cleaning:", int(df.isna().sum().sum()))
print("Saved:", output_file)
