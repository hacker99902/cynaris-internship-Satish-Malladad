# W3D2 — Logistic Regression & Classification

## Part A: Learning task

Run the simple Logistic Regression example using the built-in Breast Cancer
Wisconsin classification dataset.

```bash
pip install -r requirements.txt
python src/logistic_regression.py
```

The script:
- loads a real classification dataset from scikit-learn;
- splits it into training and testing sets;
- scales features using training data only;
- trains Logistic Regression;
- prints accuracy, precision, recall, F1-score and a classification report;
- saves a confusion matrix and predicted probabilities plot;
- saves results and five sample predictions.

## Part B: AI Capstone task

`src/capstone_random_forest.py` is intended to be copied into and run from
the capstone project root. It expects the following to already exist:

- `data/cleaned_dataset.csv`
- `preprocessing/pipeline.py` with `preprocess(df, fit=False)`
- `models/results.csv` from the previous baseline task

Run from the capstone root:

```bash
python path/to/capstone_random_forest.py
```

It trains a RandomForestClassifier, prints accuracy and the top five feature
importances, saves `data/scored_records.csv`, and appends the score to
`models/results.csv`.

**Important:** The learning exercise and capstone are separate. Do not use
the built-in breast-cancer dataset as a replacement for the capstone data.
If the capstone target is categorical (such as Titanic `Survived`), use a
classifier rather than Linear Regression.
