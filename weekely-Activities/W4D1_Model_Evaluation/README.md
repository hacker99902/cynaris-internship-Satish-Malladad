# W4D1 — Model Evaluation Metrics

## Scope
Standalone W4D1 practical exercise. This project is **separate from the AI Capstone**:
it does not load capstone data, models or results.

## Dataset
Scikit-Learn's built-in Breast Cancer Wisconsin dataset (569 rows, 30 numeric
features, two classes). No external CSV is required.

## Project structure
```text
W4D1_Model_Evaluation/
├── src/model_evaluation.py
├── tests/test_model_evaluation.py
├── models/       # fitted pipeline saved after running
├── outputs/      # metrics, CV scores and plots saved after running
├── requirements.txt
├── README.md
└── SELF_REVIEW.md
```

## Setup and run
```bash
python -m pip install -r requirements.txt
python -m src.model_evaluation
python -m pytest -q
```

## What it does
1. Stratified 80:20 train/test split.
2. Logistic Regression in a StandardScaler pipeline.
3. Accuracy, precision, recall, F1-score, ROC-AUC, classification report and confusion matrix.
4. Saves confusion matrix and ROC curve.
5. Runs stratified 5-fold cross-validation and saves each fold's accuracy.
6. Creates a learning curve showing training and validation accuracy.
7. Saves the fitted pipeline using joblib.

## Metric interpretation
- Precision: proportion of predicted positives that are correct.
- Recall: proportion of actual positives correctly identified.
- F1-score: harmonic mean of precision and recall.
- ROC-AUC: area under the ROC curve across classification thresholds.
- Confusion matrix: counts correct and incorrect predictions by class.

Scikit-Learn encodes malignant as class 0 and benign as class 1 in this dataset.
Therefore binary precision, recall, F1 and ROC-AUC treat benign (class 1) as
the positive class. The classification report includes both classes.

## Learning curve
A large gap between training and validation scores can indicate overfitting.
Low scores for both can indicate underfitting. Scores converging at a high level
suggest better generalisation. Interpret the curve with CV results and dataset size.

## Self-review
- [ ] Script runs without errors.
- [ ] Uses stratified train/test split and stratified 5-fold CV.
- [ ] Scaling occurs inside the pipeline to avoid data leakage.
- [ ] Prints precision, recall, F1 and ROC-AUC.
- [ ] Saves confusion matrix, ROC curve and learning curve.
- [ ] Saves CV scores and fitted model.
- [ ] Tests pass and output evidence is captured.

The capstone-specific task (loading `models/best_model.pkl` and appending to
capstone `models/results.csv`) is intentionally excluded.
