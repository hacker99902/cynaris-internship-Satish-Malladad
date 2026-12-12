# W3D4 — SVM & KNN: When to Use What

## Objective
Train and compare an SVM classifier and a K-Nearest Neighbours classifier using
the approved NumPy, Pandas and Scikit-Learn stack.

## Dataset
Scikit-Learn's built-in Breast Cancer Wisconsin dataset (569 samples, 30 numeric
features, two classes). The dataset is loaded directly by Scikit-Learn; no
separate data file is required.

## Project structure
```text
W3D4_SVM_KNN/
├── src/
│   └── svm_knn_comparison.py
├── tests/
│   └── test_svm_knn.py
├── models/       # fitted pipelines saved here after running
├── outputs/      # comparison_results.csv saved here
├── requirements.txt
└── README.md
```

## Setup and run
```bash
python -m pip install -r requirements.txt
python -m src.svm_knn_comparison
python -m pytest -q
```

## Design notes
- A stratified 80:20 train/test split preserves class proportions.
- Each model is in a Pipeline with StandardScaler. The scaler is fitted only
  on the training folds/data, preventing test-data leakage.
- SVM uses an RBF kernel with C=1.0 and gamma='scale'.
- KNN uses 5 neighbours and uniform voting.
- Both models are evaluated on the same held-out test set using accuracy,
  classification report and confusion matrix.
- Fitted pipelines (including their scalers) are saved with joblib.

## When to use which
- SVM is often a strong choice for medium-sized or high-dimensional datasets,
  especially when a suitable kernel can separate the classes. It can be
  sensitive to scaling and parameter choices.
- KNN is intuitive and can work well when nearby samples have similar labels.
  Prediction can become slower as the training set grows, and distance-based
  results are sensitive to feature scaling and irrelevant features.
- Choose based on validation/test performance, dataset size, dimensionality,
  inference requirements and interpretability needs—not accuracy alone.

## Self-review checklist
- [ ] Script runs without errors.
- [ ] Uses NumPy/Pandas/Scikit-Learn (joblib for persistence).
- [ ] Uses stratified train/test split.
- [ ] Scaler is fitted on training data only through Pipeline.
- [ ] Prints accuracy, classification report and confusion matrix for both.
- [ ] Saves both fitted pipelines and comparison CSV.
- [ ] Tests pass.
- [ ] Output evidence captured after running.
