import os
import datetime
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

print("=== 1. DATASET AUDIT ===")
csv_path = "data/processed/final_study_dataset.csv"
df = pd.read_csv(csv_path)
print("Total rows:", len(df))
print("Columns:", list(df.columns))

for col in ["agent", "ai_agent", "ai_state", "human_state", "cloned", "clone_status", "clone_error", "status"]:
    if col in df.columns:
        print(f"\n--- {col} ---")
        print(df[col].value_counts(dropna=False))

# Timing & sign check
date_pairs = [
    ("ai_merged_at", "human_merged_at"),
    ("ai_date", "human_date"),
    ("ai_closed_at", "human_closed_at"),
]
for ac, hc in date_pairs:
    if ac in df.columns and hc in df.columns:
        a = pd.to_datetime(df[ac], errors="coerce", utc=True)
        h = pd.to_datetime(df[hc], errors="coerce", utc=True)
        valid = a.notna() & h.notna()
        diff_sec = (a[valid] - h[valid]).dt.total_seconds()
        diff_days = diff_sec / 86400.0
        same_day = (a[valid].dt.date == h[valid].dt.date)

        print(f"\n--- Timing ({ac} minus {hc}, valid={valid.sum()}) ---")
        print(f"Exact timestamp: AI>H={(diff_sec>0).sum()}, Equal={(diff_sec==0).sum()}, AI<H={(diff_sec<0).sum()}")
        print(f"Calendar date:   AI>H={(a[valid].dt.date > h[valid].dt.date).sum()}, SameDay={same_day.sum()}, AI<H={(a[valid].dt.date < h[valid].dt.date).sum()}")
        print(f"AI date range: {a.min()}  to  {a.max()}")
        print(f"H  date range: {h.min()}  to  {h.max()}")

        # 90-day correlation with vs without gap==0 ties
        commit_cols = [c for c in df.columns if "commit" in c.lower() and "180" in c.lower()]
        ai_c = [c for c in commit_cols if "ai" in c.lower()]
        hu_c = [c for c in commit_cols if "human" in c.lower() or "hu" in c.lower()]
        if ai_c and hu_c:
            sub = df.loc[valid].copy()
            sub["gap_days"] = diff_days
            sub["d_commits"] = sub[ai_c[0]] - sub[hu_c[0]]
            s90 = sub[sub["gap_days"].abs() <= 90].dropna(subset=["d_commits"])
            s90_nz = s90[s90["gap_days"] != 0]
            r_all = spearmanr(s90["gap_days"], s90["d_commits"])
            r_nz = spearmanr(s90_nz["gap_days"], s90_nz["d_commits"])
            print(f"\n90d commits ALL (n={len(s90)}): rho={r_all.statistic:.4f}, p={r_all.pvalue:.6g}")
            print(f"90d commits NON-ZERO GAP (n={len(s90_nz)}): rho={r_nz.statistic:.4f}, p={r_nz.pvalue:.6g}")
        break

print("\n=== 2. FILE TIMESTAMPS (CLONE DATE PROXY) ===")
for f in [csv_path, "data/processed/matched_pairs.parquet", "data/processed/study_summary.json"]:
    if os.path.exists(f):
        ts = datetime.datetime.fromtimestamp(os.path.getmtime(f))
        print(f"{f} -> last modified: {ts}")

print("\n=== 3. KEY LINES FROM SCRIPTS ===")
keywords = ["human", "merged", "date", "180", "clone", "filter", "agent", "cap", "limit", "diff", "gap"]
for script in ["step3g_overlap_match.py", "step4_clone_and_metrics.py", "robustness_checks.py"]:
    if os.path.exists(script):
        print(f"\n--- {script} ---")
        with open(script, "r", encoding="utf-8", errors="ignore") as fh:
            for idx, line in enumerate(fh, 1):
                low = line.lower()
                if any(k in low for k in keywords):
                    print(f"{idx}: {line.rstrip()}")
    else:
        print(f"\n--- {script} NOT FOUND IN ROOT ---")