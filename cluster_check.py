# python cluster_check.py [data/public/pair_metrics_public.csv]
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import wilcoxon, norm

default_csv = "data/processed/final_study_dataset_with_delta_cc.csv"
if not Path(default_csv).exists():
    default_csv = "data/public/pair_metrics_public.csv"
csv_path = sys.argv[1] if len(sys.argv) > 1 else default_csv

df = pd.read_csv(csv_path)
ok = ["pr_ref_match", "timestamp_match"]
s = df[df.ai_sha_source.isin(ok) & df.hu_sha_source.isin(ok)].copy()
s["d"] = s.ai_delta_lizard_ccn - s.hu_delta_lizard_ccn
s = s.dropna(subset=["d"])
flag = s.in_comment_overlap.astype(str).str.lower().eq("true")
repo_col = "repo_full_name" if "repo_full_name" in s.columns else "repo_id"

for name, p in [("All strict", s), ("Not prioritised", s[~flag]), ("Prioritised", s[flag])]:
    means = p.groupby(repo_col).d.mean()
    groups = [g.d.to_numpy() for _, g in p.groupby(repo_col)]
    rng = np.random.default_rng(42)
    boot = [
        np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
        for _ in range(5000)
    ]
    g = sm.GEE(
        p.d.to_numpy(),
        np.ones((len(p), 1)),
        groups=p[repo_col].to_numpy(),
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    est, se, pv = g.params[0], g.bse[0], g.pvalues[0]
    tost = max(norm.sf((est + 0.25) / se), norm.cdf((est - 0.25) / se))
    print(f"\n{name}: pairs={len(p)} repos={len(means)}")
    print(f"  repo-level Wilcoxon p={wilcoxon(means[means != 0]).pvalue:.4f}")
    print(f"  cluster bootstrap 95% CI=[{np.percentile(boot, 2.5):.4f}, {np.percentile(boot, 97.5):.4f}]")
    print(f"  GEE estimate={est:.4f} se={se:.4f} p={pv:.4f}  TOST(0.25) p={tost:.5f}")