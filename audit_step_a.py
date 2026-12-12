import numpy as np
import pandas as pd

df = pd.read_csv("data/processed/final_study_dataset.csv")
print("Shape:", df.shape)

ai_dt = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
hu_dt = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
diff_days = (ai_dt - hu_dt).dt.total_seconds() / 86400.0

print("\n=== MERGE TIMESTAMP AUDIT ===")
print("ai_dt non-null:", ai_dt.notna().sum(), "hu_dt non-null:", hu_dt.notna().sum())
print("ai_dt > hu_dt:", int((ai_dt > hu_dt).sum()))
print("ai_dt < hu_dt:", int((ai_dt < hu_dt).sum()))
print("ai_dt == hu_dt:", int((ai_dt == hu_dt).sum()))
print("diff_days summary:\n", diff_days.describe())
print("Sample 5 rows merge dates:\n", df[["ai_merged_at", "human_merged_at"]].head(5))

print("\n=== DIFF FILES AUDIT ===")
a_f = df["ai_diff_files_count"]
h_f = df["human_diff_files_count"]
print("a_f nulls:", a_f.isna().sum(), "h_f nulls:", h_f.isna().sum())
print("a_f == 0:", (a_f == 0).sum(), "h_f == 0:", (h_f == 0).sum())
print("both == 0:", ((a_f == 0) & (h_f == 0)).sum())
abs_d = (a_f - h_f).abs()
print("abs_d == 0:", (abs_d == 0).sum(), "abs_d > 0:", (abs_d > 0).sum(), "abs_d isna:", abs_d.isna().sum())
denom = np.maximum(a_f.fillna(0), h_f.fillna(0))
rel = np.where(denom > 0, abs_d / denom, np.where(abs_d == 0, 0.0, np.nan))
print("rel <= 0.25 count:", np.nansum(rel <= 0.25), "share of 400:", np.nansum(rel <= 0.25) / len(df))
