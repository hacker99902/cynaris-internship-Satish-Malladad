# W4D3 — Model Serialisation: joblib & pickle

## Scope
This is the standalone W4D3 practical exercise. It is **separate from the AI
Capstone**. It does not load or modify capstone models, datasets or documentation.

## Objective
Train a Scikit-Learn model, save it with both joblib and pickle, reload each
saved file, and confirm that both reloaded models produce the same predictions.

## Dataset
Scikit-Learn's built-in Iris dataset:
- 150 samples
- 4 numeric input features
- 3 flower classes

No external dataset download is required.

## Project structure
```text
W4D3_Model_Serialisation/
├── src/model_serialisation.py
├── tests/test_serialisation.py
├── models/       # generated .joblib and .pkl files after running
├── outputs/      # comparison CSV after running
├── requirements.txt
├── README.md
└── SELF_REVIEW.md
```

## Setup and run
```bash
python -m pip install -r requirements.txt
python -m src.model_serialisation
python -m pytest -q
```

## Workflow
1. Load the Iris dataset.
2. Split it into stratified training and test sets.
3. Train a StandardScaler + LogisticRegression pipeline.
4. Save the fitted pipeline with joblib and pickle.
5. Load both saved model files.
6. Evaluate both reloaded models on the same test data.
7. Verify their predictions match and save an accuracy comparison CSV.

## joblib vs pickle
- `pickle` is Python's built-in object serialisation module.
- `joblib` provides convenient persistence for objects containing large NumPy
  arrays and is commonly used with Scikit-Learn.
- Both formats are suitable for this learning demonstration.
- Only load serialized model files from trusted sources. Loading an untrusted
  pickle/joblib file can execute malicious code.
- For reliable reuse, keep the Python and library versions compatible with the
  environment used to save the model.

## Self-review
- [ ] Script runs without errors.
- [ ] Uses the Iris dataset and reproducible stratified split.
- [ ] Trains a Scikit-Learn pipeline.
- [ ] Saves the model with joblib and pickle.
- [ ] Reloads both files successfully.
- [ ] Confirms both loaded models produce identical predictions.
- [ ] Saves the comparison CSV.
- [ ] Tests pass and terminal output is captured.

The capstone-specific task about selecting business metrics and writing
`docs/model_performance.md` is intentionally excluded from this standalone ZIP.
