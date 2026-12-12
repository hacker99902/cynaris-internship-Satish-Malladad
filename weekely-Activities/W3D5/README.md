# W3D5 — Hyperparameter Tuning: GridSearch & RandomSearch

## Scope
This is the standalone W3D5 practical exercise. It is **separate from the
AI Capstone** and does not read or modify any capstone files or datasets.

## Objective
Use GridSearchCV and RandomizedSearchCV to tune SVM and KNN classifiers,
compare cross-validation scores, and evaluate the selected pipeline on a
held-out test set.

## Dataset
Scikit-Learn's built-in Breast Cancer Wisconsin dataset: 569 samples,
30 numeric features and two classes. No external CSV is needed.

## Project structure
```text
W3D5_Hyperparameter_Tuning/
├── src/
│   └── hyperparameter_tuning.py
├── tests/
│   └── test_hyperparameter_tuning.py
├── models/       # best_tuned_model.joblib and summary after running
├── outputs/      # search_comparison.csv after running
├── requirements.txt
└── README.md
```

## Setup and run
```bash
python -m pip install -r requirements.txt
python -m src.hyperparameter_tuning
python -m pytest -q
```

## What the script does
1. Loads the built-in dataset and makes a stratified 80:20 split.
2. Builds scaling + classifier Pipelines so scaling is fitted inside each
   cross-validation fold, avoiding data leakage.
3. Runs GridSearchCV and RandomizedSearchCV for SVM and KNN.
4. Chooses the search with the highest mean cross-validation accuracy.
5. Evaluates that selected model once on the held-out test set.
6. Saves the fitted pipeline and a text summary under models/.
7. Saves a comparison of the four searches under outputs/.

## GridSearch vs RandomizedSearch
- GridSearchCV exhaustively checks every combination in the supplied grid.
- RandomizedSearchCV samples a fixed number of candidate combinations.
- Cross-validation scores are used for model selection; the held-out test
  set is reserved for the final evaluation.

## Self-review checklist
- [ ] Script runs without errors.
- [ ] Uses NumPy, Pandas and Scikit-Learn (joblib for model persistence).
- [ ] Includes both GridSearchCV and RandomizedSearchCV.
- [ ] Tunes both SVM and KNN.
- [ ] Uses a Pipeline to prevent scaling leakage.
- [ ] Selects using CV score, not test-set score.
- [ ] Saves the best fitted pipeline and comparison CSV.
- [ ] Tests pass and output evidence is captured.
