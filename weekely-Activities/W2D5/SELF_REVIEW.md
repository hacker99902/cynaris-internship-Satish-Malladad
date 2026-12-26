# W2D5 Self-Review Checklist

- [ ] Confirmed dataset path and target column (`Survived`).
- [ ] Reviewed shape, columns, data types, and missing-value counts.
- [ ] Added deterministic engineered features.
- [ ] Split train/test before fitting imputation, encoding, and scaling.
- [ ] Used median imputation for numeric features.
- [ ] Used most-frequent imputation and OneHotEncoder for categorical features.
- [ ] Used StandardScaler for numeric features.
- [ ] Wrapped transformations in a ColumnTransformer.
- [ ] Implemented reusable `preprocess(df, fit=False)` function.
- [ ] Saved and reloaded the fitted preprocessing transformer.
- [ ] Exported train/test features and targets.
- [ ] Ran `python preprocessing/pipeline.py` successfully.
- [ ] Ran `python -m pytest -q` successfully.
- [ ] Captured genuine terminal/notebook evidence.
- [ ] Completed at least two CIA Full Stack Mentor Mode interactions.
- [ ] Created at least two descriptive commits and pushed the branch.
