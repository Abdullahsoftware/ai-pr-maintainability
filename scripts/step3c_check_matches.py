from pathlib import Path
import pandas as pd

PROC_DIR = Path("data/processed")

ai_prs = pd.read_parquet(PROC_DIR / "candidate_ai_prs.parquet")
print("AI PR columns:", list(ai_prs.columns))
print(ai_prs.head(1).T)

for fname in ["matched_pairs.parquet", "linked_review_comments.parquet"]:
    p = PROC_DIR / fname
    if p.exists():
        df = pd.read_parquet(p)
        print(f"\n{fname}: shape = {df.shape}")
        if not df.empty:
            print(df.head(3))
    else:
        print(f"\n{fname}: NOT FOUND")