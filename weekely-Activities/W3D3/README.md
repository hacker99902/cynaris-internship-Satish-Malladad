# W3D3 — Decision Trees & Random Forests

This project contains two separate scripts.

## 1. Learning exercise

`src/decision_trees.py` uses the built-in Breast Cancer Wisconsin dataset.
It trains:
- a DecisionTreeClassifier with `max_depth=5`;
- a RandomForestClassifier for comparison.

It prints accuracy and a classification report, exports readable tree
rules, plots the tree and Random Forest feature importances, saves both
trained models, and writes a results CSV.

Run from this folder:

```bash
pip install -r requirements.txt
python src/decision_trees.py
```

## 2. AI Capstone task

`src/project_task_day3.py` is the script for the internship capstone task.
Run it from the capstone project root, where `data/cleaned_dataset.csv`
and `preprocessing/pipeline.py` exist:

```bash
python path/to/project_task_day3.py
```

It trains a shallow Decision Tree (`max_depth=5`), saves
`models/decision_tree_rules.txt`, saves
`models/feature_importances.png`, and appends the accuracy to
`models/results.csv`.

The capstone script has not been run against your actual capstone dataset
in this package because that dataset and preprocessing module are not
included here.

## Tests

Run the learning exercise test from this folder:

```bash
pytest -q
```
