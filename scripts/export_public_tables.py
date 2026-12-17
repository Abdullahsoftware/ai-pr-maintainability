# python scripts/export_public_tables.py
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "public"
OUT.mkdir(parents=True, exist_ok=True)

# 1) Main Study Public Table -> data/public/pair_metrics_public.csv
df = pd.read_csv(PROC / "final_study_dataset_with_delta_cc.csv")
repos = sorted(df["repo_full_name"].dropna().unique())
repo_map = {name: f"repo_{i + 1:03d}" for i, name in enumerate(repos)}
df["repo_id"] = df["repo_full_name"].map(repo_map)

PUBLIC_COLS = [
    "pair_id", "repo_id", "clone_ok", "clone_status", "ai_agent",
    "in_comment_overlap", "ai_repo_commits_180d", "human_repo_commits_180d",
    "ai_substantive_comments", "human_substantive_comments",
    "date_gap_days", "date_gap_months", "log_size_diff",
    "ai_sha_source", "hu_sha_source", "ai_mod_files", "hu_mod_files",
    "ai_diff_files_count", "human_diff_files_count",
    "ai_radon_avg_cc", "human_radon_avg_cc", "delta_radon_cc",
    "ai_lizard_avg_ccn", "human_lizard_avg_ccn", "delta_lizard_ccn",
    "ai_diff_radon_avg_cc", "human_diff_radon_avg_cc", "diff_delta_radon_cc",
    "ai_diff_lizard_avg_ccn", "human_diff_lizard_avg_ccn", "diff_delta_lizard_ccn",
    "ai_delta_lizard_ccn", "hu_delta_lizard_ccn",
    "ai_log_delta_lizard_ccn", "hu_log_delta_lizard_ccn",
    "ai_delta_radon_cc", "hu_delta_radon_cc",
    "ai_log_delta_radon_cc", "hu_log_delta_radon_cc",
]

pub_main = df[[c for c in PUBLIC_COLS if c in df.columns]].copy()
main_out = OUT / "pair_metrics_public.csv"
pub_main.to_csv(main_out, index=False)
print(f"[OK] {main_out}: {len(pub_main)} rows, {len(pub_main.columns)} cols")

# 2) Blind Validation Labels -> data/public/blind_validation_labels.csv
key_df = pd.read_csv(PROC / "blind_validation_62_KEY.csv")
hum_df = pd.read_csv(PROC / "blind_validation_62_TO_LABEL.csv")

m = key_df[["sample_id", "theme"]].merge(
    hum_df[["sample_id", "human_theme"]], on="sample_id", how="left"
)
m = m.rename(columns={"theme": "keyword_theme"})
m["keyword_theme"] = m["keyword_theme"].astype(str).str.strip()
m["human_theme"] = m["human_theme"].fillna("").astype(str).str.strip()

if (m["human_theme"] == "").any():
    raise SystemExit("ERROR: Kuch human_theme labels khali hain!")

blind_out = OUT / "blind_validation_labels.csv"
m[["sample_id", "keyword_theme", "human_theme"]].to_csv(blind_out, index=False)
print(f"[OK] {blind_out}: {len(m)} rows, cols={list(m.columns)}")