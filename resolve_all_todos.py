import os
import datetime
import importlib.metadata
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

print("=== 1. SOFTWARE VERSIONS ===")
for pkg in ["pandas", "scipy", "statsmodels", "radon", "lizard"]:
    try:
        print(f"{pkg}: {importlib.metadata.version(pkg)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{pkg}: NOT INSTALLED")

print("\n=== 2. FILE TIMESTAMPS (API Fetch & Clone Dates) ===")
for path in [
    "data/processed/real_human_prs.parquet",
    "data/processed/pair_ids.csv",
    "data/processed/final_study_dataset.csv",
]:
    if os.path.exists(path):
        ts = datetime.datetime.fromtimestamp(os.path.getmtime(path))
        print(f"{path}: {ts.strftime('%Y-%m-%d %H:%M')}")
    else:
        print(f"{path}: NOT FOUND")

print("\n=== 3. DATASET COLUMNS CHECK ===")
csv_path = "data/processed/final_study_dataset.csv"
if not os.path.exists(csv_path):
    print("final_study_dataset.csv not found! Update csv_path and re-run.")
    raise SystemExit(1)

df = pd.read_csv(csv_path)
print("Rows:", len(df))
print("Columns:", list(df.columns))

# Auto-detect repo, date gap, and changed-file columns
repo_col = next((c for c in df.columns if "repo" in c.lower()), None)
gap_col = next((c for c in df.columns if "gap" in c.lower() and "day" in c.lower()), None)
ai_files_col = next((c for c in df.columns if "ai" in c.lower() and "file" in c.lower() and "count" in c.lower()), None)
hu_files_col = next((c for c in df.columns if ("human" in c.lower() or "hu" in c.lower()) and "file" in c.lower() and "count" in c.lower()), None)

print(f"\nDetected -> repo: {repo_col}, date_gap: {gap_col}, ai_files: {ai_files_col}, hu_files: {hu_files_col}")

# Define candidate outcome pairs (AI col, Human col) - adjust if names differ
OUTCOMES = [
    ("180-day repo commits", "ai_commits_180d", "human_commits_180d"),
    ("Changed-file Lizard CCN", "ai_changed_lizard_ccn", "human_changed_lizard_ccn"),
    ("Changed-file Radon CC", "ai_changed_radon_cc", "human_changed_radon_cc"),
    ("Snapshot Lizard CCN", "ai_snapshot_lizard_ccn", "human_snapshot_lizard_ccn"),
    ("Snapshot Radon CC", "ai_snapshot_radon_cc", "human_snapshot_radon_cc"),
]

print("\n=== 4. TIMING- & SIZE-ADJUSTED GEE MODELS ===")
if repo_col and gap_col and ai_files_col and hu_files_col:
    df["date_gap_months"] = pd.to_numeric(df[gap_col], errors="coerce") / 30.0
    df["log_size_diff"] = np.log1p(pd.to_numeric(df[ai_files_col], errors="coerce")) - np.log1p(pd.to_numeric(df[hu_files_col], errors="coerce"))

    results = []
    for label, ai_c, hu_c in OUTCOMES:
        if ai_c not in df.columns or hu_c not in df.columns:
            print(f"[SKIP] {label}: columns ({ai_c}, {hu_c}) not found. Check column list above.")
            continue
        sub = df[[repo_col, ai_c, hu_c, "date_gap_months", "log_size_diff"]].dropna().copy()
        sub["y"] = np.log1p(sub[ai_c]) - np.log1p(sub[hu_c])
        X = sm.add_constant(sub[["date_gap_months", "log_size_diff"]])
        model = sm.GEE(
            sub["y"], X, groups=sub[repo_col],
            family=sm.families.Gaussian(),
            cov_struct=sm.cov_struct.Exchangeable()
        )
        res = model.fit()
        ci = res.conf_int().loc["const"]
        results.append({
            "Outcome": label,
            "n": len(sub),
            "Intercept": res.params["const"],
            "CI_low": ci[0],
            "CI_high": ci[1],
            "p": res.pvalues["const"],
        })

    if results:
        res_df = pd.DataFrame(results)
        res_df["Holm_p"] = multipletests(res_df["p"], method="holm")[1]
        print(res_df.to_string(index=False))
else:
    print("Could not auto-detect repo/date_gap/files columns. Paste the column list above to me and I will map them.")