
from pathlib import Path
import pandas as pd

path = Path("data/relevance_judgements.csv")
df = pd.read_csv(path)
if df["relevant"].isna().any():
    raise SystemExit("Fill every 'relevant' cell with 1 (relevant) or 0 (not relevant), then rerun.")
if not set(df["relevant"].unique()).issubset({0, 1}):
    raise SystemExit("Use only 1 or 0 in the relevant column.")

per_question = (
    df.groupby(["retriever", "question_id"])["relevant"]
      .sum()
      .div(df.groupby(["retriever", "question_id"])["relevant"].count())
      .reset_index(name="precision_at_3")
)
summary = per_question.groupby("retriever")["precision_at_3"].mean()
print("Manual mean Precision@3:")
for method, value in summary.items():
    print(f"  {method}: {value:.3f}")
per_question.to_csv("outputs/manual_precision_per_question.csv", index=False)
print("Saved outputs/manual_precision_per_question.csv")
