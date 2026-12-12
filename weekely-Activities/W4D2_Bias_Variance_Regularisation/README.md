# W4D2 — Bias-Variance Tradeoff & Regularisation

## Scope
This is the standalone W4D2 practical exercise. It is **separate from the AI
Capstone** and does not read or modify capstone data, models or model cards.

## Dataset
Scikit-Learn's built-in Diabetes regression dataset (442 rows, 10 numeric
features). It is loaded directly by Scikit-Learn; no external CSV is required.

## Project structure
```text
W4D2_Bias_Variance_Regularisation/
├── src/bias_variance.py
├── tests/test_bias_variance.py
├── models/       # selected fitted model and summary after running
├── outputs/      # CSV results and plots after running
├── requirements.txt
├── README.md
└── SELF_REVIEW.md
```

## Setup and run
```bash
python -m pip install -r requirements.txt
python -m src.bias_variance
python -m pytest -q
```

## What the script does
1. Splits the dataset into training and test sets.
2. Fits polynomial regression models with degrees 1, 2, 3 and 4.
3. Compares training and test MSE as model complexity changes.
4. Fits Ridge (L2) and Lasso (L1) models across several alpha values.
5. Records training/test MSE and coefficient information.
6. Saves CSV results and two plots.
7. Saves the lowest-test-MSE model from the demonstration comparisons.

## Concepts
- Underfitting: model is too simple and has high training and test error.
- Overfitting: model fits training data very well but performs worse on unseen data.
- Bias: error from overly simple assumptions.
- Variance: sensitivity to changes in training data.
- Ridge (L2): penalises squared coefficient magnitudes and generally shrinks coefficients.
- Lasso (L1): penalises absolute coefficient magnitudes and can shrink some coefficients to zero.
- Alpha: regularisation strength; larger alpha means stronger penalty.

## Important interpretation note
The saved model selection is a teaching demonstration based on this fixed test split.
For a production estimate, use cross-validation for model selection and keep a
separate final test set untouched until the end.

## Self-review
- [ ] Script runs without errors.
- [ ] Uses the Diabetes dataset and a reproducible train/test split.
- [ ] Compares training and test errors across polynomial degrees.
- [ ] Compares Ridge and Lasso over multiple alpha values.
- [ ] Saves result CSV files and plots.
- [ ] Saves a fitted model and summary.
- [ ] Tests pass and output evidence is captured.

The capstone-specific RandomizedSearchCV task is intentionally excluded.
