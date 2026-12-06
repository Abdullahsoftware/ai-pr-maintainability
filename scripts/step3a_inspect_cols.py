from pathlib import Path
import pandas as pd

PROC_DIR = Path("data/processed")

ai_prs = pd.read_parquet(PROC_DIR / "candidate_ai_prs.parquet")
human_comments = pd.read_parquet(PROC_DIR / "human_review_comments.parquet")

print("=== AI PRs Columns ===")
print(list(ai_prs.columns))
print(ai_prs.head(2).T)

print("\n=== Human Comments Columns ===")
print(list(human_comments.columns))
print(human_comments.head(2).T)