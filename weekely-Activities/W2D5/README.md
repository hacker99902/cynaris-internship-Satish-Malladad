# W2D5 – End-to-End Preprocessing Pipeline

## Objective
Apply Week 2 preprocessing steps to a Titanic-style dataset: EDA, missing-value
handling, feature engineering, categorical encoding, scaling, and export of
ML-ready train/test features.

## Project structure
- `preprocessing/pipeline.py` – reusable `preprocess(df, fit=False, pipeline_path=...)`
  function, feature engineering, ColumnTransformer, and executable main block.
- `data/raw/titanic.csv` – 300-row practice Titanic-style dataset used in W2D3/W2D4.
- `data/processed/` – generated NumPy feature arrays and target CSV files.
- `models/preprocessor.pkl` – fitted imputation/encoding/scaling transformer.
- `tests/test_pipeline.py` – pytest checks for features, shapes, missing values,
  serialization, and missing fitted artifacts.
- `docs/` – captured execution and test output.

## Setup
```bash
python -m venv venv
# WSL/Linux: source venv/bin/activate
# Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run end-to-end
Run from this W2D5 folder:
```bash
python preprocessing/pipeline.py
```
The main block prints EDA checks, splits data before fitting transformations,
fits on training data only, transforms the held-out test data, saves the fitted
preprocessor, and exports X/y train/test outputs.

## Run tests
```bash
python -m pytest -q
```

## Design decisions
- `Survived` is explicitly treated as the target; it is never scaled or encoded
  as an input feature.
- Numeric columns use median imputation and StandardScaler.
- Categorical columns use most-frequent imputation and OneHotEncoder with
  `handle_unknown='ignore'`.
- A ColumnTransformer keeps numeric and categorical processing separate.
- The train/test split occurs before fitting preprocessing to avoid leakage.
- The fitted transformer is saved and reused for test/serving data.

## Important dataset note
The included CSV is the same 300-row Titanic-style practice dataset from the
previous W2D activities. It is not the full official Kaggle Titanic dataset or
the real Ollama capstone dataset.

## Evidence
After running the script and tests, capture your own terminal screenshots and
place them in `evidence/`. CIA review interactions should also be completed and
logged separately.
