import subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

df_path = Path("data/processed/final_study_dataset.csv")
df = pd.read_csv(df_path)
print("Dataset columns:", list(df.columns))

# Detect optional size / language / task columns if present
size_candidates = [c for c in df.columns if any(k in c.lower() for k in ["size", "add", "del", "loc", "lines", "change"])]
extra_meta_cols = [c for c in df.columns if any(k in c.lower() for k in ["lang", "task", "type", "category"])]
print("Candidate size columns:", size_candidates)
print("Candidate language/task columns:", extra_meta_cols)

# Auto-pick likely outcome column pairs from existing columns
cols = set(df.columns)
outcomes = []
candidates = [
    ("180-day repository commits", "ai_repo_commits_180d", "human_repo_commits_180d"),
    ("Snapshot Lizard avg. CCN", "ai_lizard_avg_ccn", "human_lizard_avg_ccn"),
    ("PR-changed Lizard avg. CCN", "ai_diff_lizard_avg_ccn", "human_diff_lizard_avg_ccn"),
    ("Snapshot Radon avg. CC", "ai_radon_avg_cc", "human_radon_avg_cc"),
    ("PR-changed Radon avg. CC", "ai_diff_radon_avg_cc", "human_diff_radon_avg_cc"),
    ("Substantive comments per pair", "ai_substantive_comments", "human_substantive_comments"),
]
for lbl, a, h in candidates:
    if a in cols and h in cols:
        outcomes.append((lbl, a, h))
print("Matched outcome tuples:", outcomes)

ai_dt = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
hu_dt = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
signed_gap_days = (ai_dt - hu_dt).dt.total_seconds() / 86400.0
abs_gap_days = signed_gap_days.abs()

def rank_biserial(nz: pd.Series) -> float:
    ranks = nz.abs().rank()
    t_pos = ranks[nz > 0].sum()
    t_neg = ranks[nz < 0].sum()
    denom = t_pos + t_neg
    return float((t_pos - t_neg) / denom) if denom > 0 else float("nan")

def hl_estimator(nz: pd.Series) -> float:
    vals = nz.to_numpy(dtype=float)
    if len(vals) == 0:
        return float("nan")
    walsh = 0.5 * (vals[:, None] + vals[None, :])
    iu = np.triu_indices(len(vals))
    return float(np.median(walsh[iu]))

for lbl, a, h in outcomes:
    sub = df.dropna(subset=[a, h]).copy()
    d = sub[a].astype(float) - sub[h].astype(float)
    nz = d[d != 0]
    n_pos = int((nz > 0).sum())
    n_neg = int((nz < 0).sum())
    r_rb = rank_biserial(nz)
    hl = hl_estimator(nz)
    g_sub = signed_gap_days.loc[sub.index]
    valid_mask = d.notna() & g_sub.notna()
    rho, p_rho = stats.spearmanr(d[valid_mask], g_sub[valid_mask]) if valid_mask.sum() >= 3 else (np.nan, np.nan)
    n_90 = int((abs_gap_days.loc[sub.index] <= 90).sum())
    print(f"\n[{lbl}] n={len(sub)}, n_90d={n_90}, nz={len(nz)}, AI>Human={n_pos}, AI<Human={n_neg}, HL={hl:.4f}, r_rb={r_rb:.4f}, Spearman(d, signed_date_gap)=rho={rho:.4f} (p={p_rho:.6f})")

print("\n=== VERSIONS & REPO CHECKS ===")
subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=open("requirements.txt", "w", encoding="utf-8"))
for cmd in [
    [sys.executable, "--version"],
    ["git", "--version"],
    ["java", "-version"],
    ["git", "ls-files", "requirements.txt"],
    ["git", "log", "-n", "15", "--oneline"],
]:
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("$", " ".join(cmd), "->", (r.stdout + r.stderr).strip())

readme = Path("README.md")
if readme.exists():
    print("\n=== README.md ===")
    print(readme.read_text(encoding="utf-8", errors="ignore")[:3000])
