from pathlib import Path
import pandas as pd

PROC_DIR = Path("data/processed")
IN_PATH = PROC_DIR / "pair_metrics_full.csv" if (PROC_DIR / "pair_metrics_full.csv").exists() else PROC_DIR / "pair_metrics.csv"

df = pd.read_csv(IN_PATH)
valid = df[df["clone_ok"] == True].copy()

print(f"Loaded {len(df)} total pairs | {len(valid)} cloned pairs")

for col_ai, col_hu, label in [
    ("ai_repo_commits_180d", "human_repo_commits_180d", "180-Day Repo Commits"),
    ("ai_radon_avg_cc", "human_radon_avg_cc", "Radon Avg CC"),
    ("ai_lizard_avg_ccn", "human_lizard_avg_ccn", "Lizard Avg CCN"),
]:
    if col_ai in valid.columns and col_hu in valid.columns:
        sub = valid[[col_ai, col_hu]].dropna()
        if len(sub) > 0:
            diff = sub[col_ai] - sub[col_hu]
            print(f"\n--- {label} (n={len(sub)}) ---")
            print(f"AI mean/median    : {sub[col_ai].mean():.3f} / {sub[col_ai].median():.3f}")
            print(f"Human mean/median : {sub[col_hu].mean():.3f} / {sub[col_hu].median():.3f}")
            print(f"AI - Human diff   : mean={diff.mean():.3f}, median={diff.median():.3f}")
            print(f"AI > Human / == / < : {(diff > 0).sum()} / {(diff == 0).sum()} / {(diff < 0).sum()}")