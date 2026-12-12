import os
import pandas as pd
from scipy.stats import spearmanr

df = pd.read_csv("data/processed/final_study_dataset.csv")
a = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
h = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
eq = (a == h)

print("=== 1. EQUAL TIMESTAMP CHECK (n=175) ===")
print("Same PR number (ai_pr_number == human_pr_number):", (df["ai_pr_number"] == df["human_pr_number"]).sum())
print("Among equal-timestamp pairs, same PR number:", (df.loc[eq, "ai_pr_number"] == df.loc[eq, "human_pr_number"]).sum())
print("Among equal-timestamp pairs, same commit_before_merge:", (df.loc[eq, "ai_commit_before_merge"] == df.loc[eq, "human_commit_before_merge"]).sum())
print("\nSample 5 equal-timestamp rows:")
print(df.loc[eq, ["pair_id", "repo_full_name", "ai_pr_number", "human_pr_number", "ai_merged_at", "human_merged_at", "ai_repo_commits_180d", "human_repo_commits_180d"]].head(5).to_string())

print("\n=== 2. 90-DAY SNAPSHOT LIZARD (ALL vs NON-ZERO GAP) ===")
df["gap_days"] = (a - h).dt.total_seconds() / 86400.0
df["d_liz"] = df["ai_lizard_avg_ccn"] - df["human_lizard_avg_ccn"]
s90 = df[df["gap_days"].abs() <= 90].dropna(subset=["d_liz"])
s90_nz = s90[s90["gap_days"] != 0]
print(f"ALL (n={len(s90)}): rho={spearmanr(s90['gap_days'], s90['d_liz']).statistic:.4f}, p={spearmanr(s90['gap_days'], s90['d_liz']).pvalue:.6g}")
print(f"NON-ZERO GAP (n={len(s90_nz)}): rho={spearmanr(s90_nz['gap_days'], s90_nz['d_liz']).statistic:.4f}, p={spearmanr(s90_nz['gap_days'], s90_nz['d_liz']).pvalue:.6g}")

print("\n=== 3. MATCHED_PAIRS.PARQUET COLUMNS & AGENT COUNTS ===")
pq_path = "data/processed/matched_pairs.parquet"
if os.path.exists(pq_path):
    mp = pd.read_parquet(pq_path)
    print("Rows:", len(mp), "Columns:", list(mp.columns))
    for col in mp.columns:
        if "agent" in col.lower() or "state" in col.lower() or "source" in col.lower():
            print(f"\n--- {col} ---")
            print(mp[col].value_counts(dropna=False))

print("\n=== 4. LOCATE SCRIPTS & PRINT MATCHING/CLONE LOGIC ===")
targets = {"step3g_overlap_match.py", "step4_clone_and_metrics.py"}
for root, _, files in os.walk("."):
    if ".venv" in root or "repos" in root:
        continue
    for fn in files:
        if fn in targets:
            full = os.path.join(root, fn)
            print(f"\n>>> FOUND: {full}")
            with open(full, "r", encoding="utf-8", errors="ignore") as fh:
                for i, line in enumerate(fh, 1):
                    low = line.lower()
                    if any(k in low for k in ["human", "merged", "180", "api.github", "pull_request", "cap", "limit", "clone", "date", "sort", "closest"]):
                        print(f"{i}: {line.rstrip()}")