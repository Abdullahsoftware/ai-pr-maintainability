# python scripts/sampling_interaction.py [data/public/pair_metrics_public.csv]
import sys
from pathlib import Path
import pandas as pd
import statsmodels.api as sm

default_csv = "data/processed/final_study_dataset_with_delta_cc.csv"
if not Path(default_csv).exists():
    default_csv = "data/public/pair_metrics_public.csv"
csv_path = sys.argv[1] if len(sys.argv) > 1 else default_csv

df = pd.read_csv(csv_path)
ok = ["pr_ref_match", "timestamp_match"]
s = df[df["ai_sha_source"].isin(ok) & df["hu_sha_source"].isin(ok)].copy()
s["d"] = s["ai_delta_lizard_ccn"] - s["hu_delta_lizard_ccn"]
s = s.dropna(subset=["d"]).copy()
s["prioritized"] = s["in_comment_overlap"].astype(str).str.lower().eq("true").astype(int)
repo_col = "repo_full_name" if "repo_full_name" in s.columns else "repo_id"

n_all = len(s)
n_non = int((s["prioritized"] == 0).sum())
n_pri = int((s["prioritized"] == 1).sum())
r_all = s[repo_col].nunique()
print(f"Strict Lizard pairs: total={n_all} (repos={r_all}), not_prioritized={n_non}, prioritized={n_pri}")

X_unadj = sm.add_constant(s[["prioritized"]])
g_unadj = sm.GEE(
    s["d"].to_numpy(),
    X_unadj,
    groups=s[repo_col].to_numpy(),
    family=sm.families.Gaussian(),
    cov_struct=sm.cov_struct.Exchangeable(),
).fit()

est = g_unadj.params["prioritized"]
se = g_unadj.bse["prioritized"]
pv = g_unadj.pvalues["prioritized"]
ci_lo, ci_hi = g_unadj.conf_int().loc["prioritized"]
print(
    f"\nUnadjusted GEE interaction (prioritized - not_prioritized):\n"
    f"  estimate={est:+.4f} CCN, SE={se:.4f}, 95% CI=[{ci_lo:+.4f}, {ci_hi:+.4f}], p={pv:.4f}"
)
print(
    f"  intercept (not_prioritized): {g_unadj.params['const']:+.4f}, p={g_unadj.pvalues['const']:.4f}"
)

s_adj = s.dropna(subset=["date_gap_months", "log_size_diff"]).copy()
X_adj = sm.add_constant(s_adj[["prioritized", "date_gap_months", "log_size_diff"]])
g_adj = sm.GEE(
    s_adj["d"].to_numpy(),
    X_adj,
    groups=s_adj[repo_col].to_numpy(),
    family=sm.families.Gaussian(),
    cov_struct=sm.cov_struct.Exchangeable(),
).fit()

est_a = g_adj.params["prioritized"]
se_a = g_adj.bse["prioritized"]
pv_a = g_adj.pvalues["prioritized"]
ci_lo_a, ci_hi_a = g_adj.conf_int().loc["prioritized"]
print(
    f"\nAdjusted GEE interaction (n={len(s_adj)}, controls: date_gap_months, log_size_diff):\n"
    f"  estimate={est_a:+.4f} CCN, SE={se_a:.4f}, 95% CI=[{ci_lo_a:+.4f}, {ci_hi_a:+.4f}], p={pv_a:.4f}"
)