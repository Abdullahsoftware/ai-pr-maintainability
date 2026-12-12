import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

df = pd.read_csv("data/processed/final_study_dataset.csv")

# Signed merge-date gap in days (AI minus Human) and months
ai_dt = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
hu_dt = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
df["date_gap_days"] = (ai_dt - hu_dt).dt.total_seconds() / 86400.0
df["date_gap_months"] = df["date_gap_days"] / 30.0

# Log changed-file count difference (AI minus Human)
df["log_size_diff"] = (
    np.log1p(pd.to_numeric(df["ai_diff_files_count"], errors="coerce"))
    - np.log1p(pd.to_numeric(df["human_diff_files_count"], errors="coerce"))
)

OUTCOMES = [
    ("180-day repo commits", "ai_repo_commits_180d", "human_repo_commits_180d"),
    ("Changed-file Lizard CCN", "ai_diff_lizard_avg_ccn", "human_diff_lizard_avg_ccn"),
    ("Changed-file Radon CC", "ai_diff_radon_avg_cc", "human_diff_radon_avg_cc"),
    ("Snapshot Lizard CCN", "ai_lizard_avg_ccn", "human_lizard_avg_ccn"),
    ("Snapshot Radon CC", "ai_radon_avg_cc", "human_radon_avg_cc"),
]

print("=== 1. TIMING- & SIZE-ADJUSTED GEE MODELS ===")
rows = []
for label, ai_c, hu_c in OUTCOMES:
    sub = df[["repo_full_name", ai_c, hu_c, "date_gap_months", "log_size_diff"]].dropna().copy()
    sub["y"] = np.log1p(sub[ai_c]) - np.log1p(sub[hu_c])
    X = sm.add_constant(sub[["date_gap_months", "log_size_diff"]])
    model = sm.GEE(
        sub["y"],
        X,
        groups=sub["repo_full_name"],
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    res = model.fit()
    ci = res.conf_int().loc["const"]
    rows.append({
        "Measure": label,
        "n": len(sub),
        "Repos": sub["repo_full_name"].nunique(),
        "Intercept": round(res.params["const"], 4),
        "CI_low": round(ci[0], 4),
        "CI_high": round(ci[1], 4),
        "p": round(res.pvalues["const"], 4),
    })

res_df = pd.DataFrame(rows)
res_df["Holm_p"] = np.round(multipletests(res_df["p"], method="holm")[1], 4)
print(res_df.to_string(index=False))

print("\n=== 2. HODGES-LEHMANN CHECK (Walsh vs Median of Non-Zero) ===")
for label, ai_c, hu_c in OUTCOMES:
    sub = df[[ai_c, hu_c]].dropna()
    d = (sub[ai_c] - sub[hu_c]).to_numpy(dtype=float)
    nz = d[d != 0]
    med_nz = float(np.median(nz))
    # Walsh averages on non-zero differences
    idx = np.triu_indices(len(nz))
    walsh_nz = float(np.median((nz[idx[0]] + nz[idx[1]]) / 2.0))
    print(f"{label:25s} | median(non-zero) = {med_nz:8.4f} | Walsh(non-zero) = {walsh_nz:8.4f}")