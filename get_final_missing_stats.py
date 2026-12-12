import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/processed/final_study_dataset.csv")

ai_dt = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
hu_dt = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
signed_gap_days = (ai_dt - hu_dt).dt.total_seconds() / 86400.0
abs_gap_days = signed_gap_days.abs()

valid_dt = ai_dt.notna() & hu_dt.notna()
ai_later_all = (ai_dt[valid_dt] > hu_dt[valid_dt]).mean()
sub90_dt = valid_dt & (abs_gap_days <= 90)
ai_later_90 = (ai_dt[sub90_dt] > hu_dt[sub90_dt]).mean()

print("=== AI MERGED LATER SHARE ===")
print(f"All valid pairs (n={valid_dt.sum()}): share AI merged later = {ai_later_all:.4f} ({ai_later_all*100:.2f}%)")
print(f"<=90d valid pairs (n={sub90_dt.sum()}): share AI merged later = {ai_later_90:.4f} ({ai_later_90*100:.2f}%)")

print("\n=== SPEARMAN(d, signed_date_gap) ON <=90d SUBSET ===")
outcomes = [
    ("180-day repository commits", "ai_repo_commits_180d", "human_repo_commits_180d"),
    ("Snapshot Lizard avg. CCN", "ai_lizard_avg_ccn", "human_lizard_avg_ccn"),
    ("PR-changed Lizard avg. CCN", "ai_diff_lizard_avg_ccn", "human_diff_lizard_avg_ccn"),
    ("Snapshot Radon avg. CC", "ai_radon_avg_cc", "human_radon_avg_cc"),
    ("PR-changed Radon avg. CC", "ai_diff_radon_avg_cc", "human_diff_radon_avg_cc"),
    ("Substantive comments per pair", "ai_substantive_comments", "human_substantive_comments"),
]

for lbl, a, h in outcomes:
    sub = df[(abs_gap_days <= 90)].dropna(subset=[a, h]).copy()
    d = sub[a].astype(float) - sub[h].astype(float)
    g = signed_gap_days.loc[sub.index]
    m = d.notna() & g.notna()
    if m.sum() >= 3 and d[m].nunique() > 1 and g[m].nunique() > 1:
        rho, p_val = stats.spearmanr(d[m], g[m])
        print(f"{lbl} (<=90d, n={int(m.sum())}): Spearman rho={rho:.4f}, p={p_val:.6f}")
    else:
        print(f"{lbl} (<=90d, n={int(m.sum())}): constant/insufficient variance")

print("\n=== CHANGED FILES DETAIL (n=400) ===")
a_f, h_f = "ai_diff_files_count", "human_diff_files_count"
sub_f = df.dropna(subset=[a_f, h_f]).copy()
abs_d = (sub_f[a_f] - sub_f[h_f]).abs()
denom = sub_f[[a_f, h_f]].max(axis=1)
rel_g = abs_d / denom.where(denom > 0)
print(f"n={len(sub_f)}, both_zero={(denom == 0).sum()}, abs_diff==0={(abs_d == 0).sum()}, median_abs={abs_d.median():.4f}, median_rel={rel_g.median():.4f}, share_rel_<=0.25={(rel_g <= 0.25).mean():.4f}")
