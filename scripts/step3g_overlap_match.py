import re
from pathlib import Path
import pandas as pd
import numpy as np

PROC_DIR = Path("data/processed")
MAX_PER_REPO = 5
TARGET_PAIRS = 400
MAX_GAP_DAYS = 90  # Symmetric date tolerance (<= 90 days)
SEED = 42


def normalize_repo(url_series: pd.Series) -> pd.Series:
    return (
        url_series.fillna("")
        .astype(str)
        .str.replace("https://api.github.com/repos/", "", regex=False)
        .str.replace("https://github.com/", "", regex=False)
        .str.strip("/")
        .str.lower()
    )


def extract_comment_keys(comments_df: pd.DataFrame) -> set[tuple[str, int]]:
    keys = set()
    if "pull_request_url" not in comments_df.columns:
        return keys
    pat = re.compile(r"repos/([^/]+/[^/]+)/pulls/(\d+)")
    for u in comments_df["pull_request_url"].dropna().astype(str):
        m = pat.search(u)
        if m:
            keys.add((m.group(1).lower(), int(m.group(2))))
    return keys


def main():
    ai_prs = pd.read_parquet(PROC_DIR / "candidate_ai_prs.parquet").copy()
    human_prs = pd.read_parquet(PROC_DIR / "real_human_prs.parquet").copy()

    # Comment overlap lookup (optional, for compatibility)
    comment_keys = set()
    comments_path = PROC_DIR / "human_review_comments.parquet"
    if comments_path.exists():
        comments = pd.read_parquet(comments_path)
        comment_keys = extract_comment_keys(comments)

    # Prepare AI pool (merged only)
    ai_prs["repo_key"] = normalize_repo(ai_prs["repo_url"])
    ai_prs["_dt"] = pd.to_datetime(ai_prs["merged_at"], errors="coerce", utc=True)
    ai_prs = ai_prs[ai_prs["repo_key"].ne("") & ai_prs["_dt"].notna()].copy()
    ai_prs["number"] = pd.to_numeric(ai_prs["number"], errors="coerce")
    ai_prs = ai_prs.dropna(subset=["number"]).copy()
    ai_prs["number"] = ai_prs["number"].astype(int)

    # Prepare Human pool (merged only)
    human_prs["repo_key"] = human_prs["repo_full_name"].astype(str).str.strip().str.lower()
    human_prs["_dt"] = pd.to_datetime(human_prs["merged_at"], errors="coerce", utc=True)
    human_prs = human_prs[human_prs["repo_key"].ne("") & human_prs["_dt"].notna()].copy()
    human_prs["number"] = pd.to_numeric(human_prs["number"], errors="coerce")
    human_prs = human_prs.dropna(subset=["number"]).copy()
    human_prs["number"] = human_prs["number"].astype(int)
    human_prs = human_prs.reset_index(drop=True)

    # Keep only repos present in both pools
    common_repos = set(ai_prs["repo_key"]).intersection(set(human_prs["repo_key"]))
    ai_pool = ai_prs[ai_prs["repo_key"].isin(common_repos)].copy()
    human_pool = human_prs[human_prs["repo_key"].isin(common_repos)].copy()

    # Flag comment overlap
    ai_pool["in_comment_overlap"] = [
        (r, n) in comment_keys for r, n in zip(ai_pool["repo_key"], ai_pool["number"])
    ]

    # Deterministic ordering: prioritize comment-overlap PRs, then shuffle deterministically with SEED
    rng = np.random.default_rng(SEED)
    ai_pool["_rand"] = rng.random(len(ai_pool))
    ai_sorted = ai_pool.sort_values(
        by=["in_comment_overlap", "_rand"], ascending=[False, True]
    )

    human_by_repo = {k: g for k, g in human_pool.groupby("repo_key", sort=False)}
    used_human_idx = set()
    repo_counts: dict[str, int] = {}
    matched_rows = []

    for ai_idx, ai_row in ai_sorted.iterrows():
        if len(matched_rows) >= TARGET_PAIRS:
            break
        repo = ai_row["repo_key"]
        if repo_counts.get(repo, 0) >= MAX_PER_REPO:
            continue

        h_group = human_by_repo.get(repo)
        if h_group is None or h_group.empty:
            continue

        # Strictly exclude used human PRs AND any same PR number
        avail = h_group[
            (~h_group.index.isin(used_human_idx))
            & (h_group["number"] != ai_row["number"])
        ]
        if avail.empty:
            continue

        # Symmetric closest merge timestamp within MAX_GAP_DAYS
        gaps_days = (ai_row["_dt"] - avail["_dt"]).abs().dt.total_seconds() / 86400.0
        within_tol = gaps_days[gaps_days <= MAX_GAP_DAYS]
        if within_tol.empty:
            continue

        best_h_idx = within_tol.idxmin()
        h_row = avail.loc[best_h_idx]

        used_human_idx.add(best_h_idx)
        repo_counts[repo] = repo_counts.get(repo, 0) + 1

        matched_rows.append(
            {
                "pair_id": len(matched_rows) + 1,
                "repo_full_name": h_row["repo_full_name"],
                "in_comment_overlap": bool(ai_row["in_comment_overlap"]),
                "ai_pr_index": int(ai_idx),
                "ai_pr_number": int(ai_row["number"]),
                "ai_agent": str(ai_row.get("agent", "")),
                "human_pr_index": int(best_h_idx),
                "human_pr_number": int(h_row["number"]),
                "ai_merged_at": ai_row["merged_at"],
                "human_merged_at": h_row["merged_at"],
            }
        )

    out_df = pd.DataFrame(matched_rows)
    out_pq = PROC_DIR / "matched_pairs.parquet"
    out_csv = PROC_DIR / "pair_ids.csv"
    out_df.to_parquet(out_pq, index=False)
    out_df.to_csv(out_csv, index=False)

    # Diagnostics
    a_dt = pd.to_datetime(out_df["ai_merged_at"], utc=True)
    h_dt = pd.to_datetime(out_df["human_merged_at"], utc=True)
    diff_days = (a_dt - h_dt).dt.total_seconds() / 86400.0
    abs_gap = diff_days.abs()

    print(f"[DONE] Matched {len(out_df)} pairs across {out_df['repo_full_name'].nunique()} repos -> {out_pq}")
    print(f"Self-matches (ai_pr_number == human_pr_number): {(out_df['ai_pr_number'] == out_df['human_pr_number']).sum()}")
    print(f"Timing (AI minus Human): AI>H={(diff_days > 0).sum()} ({(diff_days > 0).mean()*100:.1f}%), "
          f"Equal={(diff_days == 0).sum()}, AI<H={(diff_days < 0).sum()} ({(diff_days < 0).mean()*100:.1f}%)")
    print(f"Abs date gap (days): median={abs_gap.median():.2f}, IQR=[{abs_gap.quantile(0.25):.2f}, {abs_gap.quantile(0.75):.2f}], max={abs_gap.max():.2f}")
    print("\n--- Agent Breakdown ---")
    print(out_df["ai_agent"].value_counts())


if __name__ == "__main__":
    main()