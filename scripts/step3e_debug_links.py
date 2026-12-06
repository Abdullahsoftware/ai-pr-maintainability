from pathlib import Path
import pandas as pd

PROC_DIR = Path("data/processed")

ai_prs = pd.read_parquet(PROC_DIR / "candidate_ai_prs.parquet")
comments = pd.read_parquet(PROC_DIR / "human_review_comments.parquet")

print("=== AI PR sample URLs / IDs ===")
for col in ["repo_url", "html_url", "url", "repo_id", "id", "number"]:
    if col in ai_prs.columns:
        print(col, "->", ai_prs[col].dropna().head(3).tolist())

print("\n=== Comments sample URLs / IDs ===")
for col in ["pull_request_url", "html_url", "url", "repo_url", "pull_request_id", "issue_url"]:
    if col in comments.columns:
        print(col, "->", comments[col].dropna().head(3).tolist())