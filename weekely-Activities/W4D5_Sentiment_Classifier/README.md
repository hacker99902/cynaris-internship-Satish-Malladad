# W4D5 – Sentiment Classifier: Logistic Regression vs Random Forest

This hands-on exercise trains two binary text-classification models and compares their evaluation metrics.

## Project structure

- `data/sentiment.csv` – small sample dataset with `text` and `label` columns.
- `src/sentiment_classifier.py` – preprocessing, training, evaluation, plots, and model saving.
- `tests/` – basic pipeline and dataset tests.
- `outputs/` – generated metrics CSV, confusion matrices, ROC curves, and best-model note.
- `models/` – saved fitted Scikit-Learn pipelines (generated when you run the script).

## Important dataset note

The included CSV is a small illustrative sample so the project runs immediately. It is not a benchmark dataset and its metrics are not evidence of real-world performance. For a meaningful capstone result, replace it with a larger, properly labeled sentiment dataset while keeping the column names `text` and `label`.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

From the project root:

```bash
python src/sentiment_classifier.py
```

The script:
1. Reads the labeled text data.
2. Splits it into train and test sets using stratification.
3. Converts text into TF-IDF features inside each Scikit-Learn Pipeline.
4. Trains Logistic Regression and Random Forest.
5. Prints a classification report for each model.
6. Saves confusion-matrix and ROC-curve plots.
7. Compares accuracy, positive-class precision, recall, F1, and ROC-AUC.
8. Saves the fitted pipelines.


## Dataset format

Your replacement CSV should have these columns:

```csv
text,label
"I loved this product","positive"
"This was a terrible experience","negative"
```

The positive class is named `positive`. ROC-AUC is calculated from predicted probabilities, not predicted class labels.

## Scope

This is the W4D5 sentiment-classification practical. It does not implement the separate Ollama local-assistant `/chat` streaming capstone task.
