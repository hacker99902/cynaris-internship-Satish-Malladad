# W3D1: Linear Regression — Scikit-Learn

A beginner-friendly comparison of Linear Regression, Ridge, and Lasso using scikit-learn's built-in diabetes regression dataset.

## Setup

Run these commands from this folder:

```bash
pip install -r requirements.txt
python src/linear_regression.py
```

## What the script does

1. Loads the real diabetes regression dataset included in scikit-learn.
2. Splits the data into 80% training and 20% testing data.
3. Standardizes features using only the training data.
4. Trains Linear Regression, Ridge, and Lasso.
5. Prints each model's intercept, coefficients, MSE, RMSE, MAE, and R².
6. Saves model comparison and predictions as CSV files.
7. Saves predicted-vs-actual and residual plots.

## Output files

- `models/results.csv` — comparison of the three models.
- `models/linear_predictions.csv` — actual target and predictions from all models.
- `outputs/predicted_vs_actual.png` — comparison plots.
- `outputs/residuals.png` — residual plot for Linear Regression.

Lower MSE, RMSE, and MAE indicate smaller prediction errors. Higher R² indicates that the model explains more of the target variation.

## Dataset note

The diabetes dataset is a real regression dataset provided by scikit-learn. It is used here for the W3D1 learning task. It is separate from the Titanic classification data used in the AI capstone task.
