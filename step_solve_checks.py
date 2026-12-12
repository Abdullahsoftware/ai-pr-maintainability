from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/processed/final_study_dataset.csv")
ai_dt = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
hu_dt = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
abs_gap = (ai_dt - hu_dt).dt.days.abs()

def rank_biserial(nz: pd.Series) -> float:
    ranks = nz.abs().rank()
    t_pos = ranks[nz > 0].sum()
    t_neg = ranks[nz < 0].sum()
    denom = t_pos + t_neg
    return float((t_pos - t_neg) / denom) if denom > 0 else float("nan")

print("=== 1) RESTRICTED (<=90 DAYS) FOR TWO SIGNIFICANT OUTCOMES ===")
for label, a, h in [
    ("180-day repository commits", "ai_repo_commits_180d", "human_repo_commits_180d"),
    ("Snapshot Lizard avg. CCN", "ai_lizard_avg_ccn", "human_lizard_avg_ccn"),
]:
    sub = df[(abs_gap <= 90)].dropna(subset=[a, h]).copy()
    d = sub[a].astype(float) - sub[h].astype(float)
    nz = d[d != 0]
    print(
        f"{label} (<=90d): n={len(sub)}, nz={len(nz)}, "
        f"AI>Human={int((nz > 0).sum())}, AI<Human={int((nz < 0).sum())}, "
        f"median_diff_all={np.median(d):.4f}, median_diff_nz={np.median(nz):.4f}, "
        f"r_rb={rank_biserial(nz):.4f}"
    )

print("\n=== 2) CHANGED-FILES COUNT BALANCE (PROXY FOR SIZE) ===")
a_sz, h_sz = "ai_diff_files_count", "human_diff_files_count"
sub_sz = df.dropna(subset=[a_sz, h_sz]).copy()
denom = sub_sz[[a_sz, h_sz]].max(axis=1)
rel_gap = (sub_sz[a_sz] - sub_sz[h_sz]).abs() / denom.where(denom > 0)
print(
    f"n={len(sub_sz)}, median_abs_diff={(sub_sz[a_sz] - sub_sz[h_sz]).abs().median():.2f}, "
    f"median_rel_gap={rel_gap.median():.4f}, share_rel_gap_<=0.25={(rel_gap <= 0.25).mean():.4f}"
)

print("\n=== 3) REFINE_STATS_AND_COMMENTS.PY (HL / MEDIAN LOGIC) ===")
ref_p = Path("refine_stats_and_comments.py")
if ref_p.exists():
    for idx, line in enumerate(ref_p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        if any(k in line.lower() for k in ["hodges", "lehmann", "median", "wilcoxon", "biserial", "hl"]):
            print(f"  L{idx}: {line}")

print("\n=== 4) STEP3* SCRIPTS & MODIFIED DATES ===")
for p in sorted(Path(".").rglob("*step3*")):
    st = p.stat()
    print(f"  {p} | modified={pd.to_datetime(st.st_mtime, unit='s')} | size={st.st_size}")
