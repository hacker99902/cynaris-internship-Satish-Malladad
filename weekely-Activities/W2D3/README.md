# W2D3: Feature Engineering

This package follows the lesson's **Today's Project Task**: create at least two features, explain why they may help, and run EDA again.

## Run
From this folder:
```bash
pip install -r requirements.txt
python src/project_task_day3.py
jupyter notebook notebooks/feature_engineering.ipynb
```

## Contents
- `data/raw/sample_dataset.csv`: synthetic Titanic-style practice data
- `src/project_task_day3.py`: complete feature-engineering script
- `notebooks/feature_engineering.ipynb`: simple notebook
- `data/processed/`: generated engineered dataset
- `results/`: generated summaries and plots
- `evidence/`: put actual screenshots here
- `SELF_REVIEW.md`: checklist

The dataset is synthetic practice data, not your actual AI Capstone dataset. Replace it with your approved capstone CSV and update column names as needed.

Features created: `FamilySize` (family group size), `Fare_log` (log transform for high fare values), `AgeGroup` (age bins), `BookingMonth`, and `BookingDayOfWeek` (date features). The lesson title mentions SMOTE, but the supplied project task and deliverable specifically ask for feature engineering; this package follows that project task.
