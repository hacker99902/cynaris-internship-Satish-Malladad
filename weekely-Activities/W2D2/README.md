# W2D2: Feature Scaling & Selection

A small, beginner-friendly practice project for:
- StandardScaler, MinMaxScaler, RobustScaler and Normalizer
- SelectKBest with f_classif and chi2
- RFE with LogisticRegression (top 5 features)
- Missing-value handling for the project task

## Folder structure
- `data/raw/sample_dataset.csv`: practice dataset with some missing values and a few high-fare outliers
- `data/processed/cleaned_dataset.csv`: generated cleaned dataset
- `notebook/W2D2_Feature_Scaling_Selection.ipynb`: simple notebook with short explanations
- `src/feature_scaling_selection.py`: complete scaling and feature-selection workflow
- `src/project_task_day2.py`: missing-data cleaning task
- `results/`: generated plots and CSV reports
- `evidence/`: keep your actual screenshots here

## Run
From the `W2D2_Feature_Scaling_Selection` folder:

```bash
pip install -r requirements.txt
python src/project_task_day2.py
python src/feature_scaling_selection.py
jupyter notebook notebook/W2D2_Feature_Scaling_Selection.ipynb
```

The included dataset is a synthetic Titanic-style practice dataset, not the original Titanic dataset or your AI capstone dataset. Replace it with your approved capstone CSV when doing the capstone-specific task, and update the target column in the script if needed.

Scaling and feature selection are fitted on the training split only to avoid data leakage. `chi2` receives non-negative MinMax-scaled features. The notebook follows the same workflow.
