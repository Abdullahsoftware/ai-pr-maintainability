import gc
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "hao-li/AIDev"

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_FILES = {
    "pull_request": [
        "pull_request.parquet",
        "data/pull_request.parquet",
    ],
    "pr_review_comments": [
        "pr_review_comments.parquet",
        "pr_review_comment.parquet",
        "data/pr_review_comments.parquet",
        "data/pr_review_comment.parquet",
    ],
    "all_user": [
        "all_user.parquet",
        "data/all_user.parquet",
    ],
}


def download_table(key: str) -> Path:
    last_err = None
    for filename in CANDIDATE_FILES[key]:
        try:
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                repo_type="dataset",
                local_dir=RAW_DIR,
            )
            print(f"[OK] Downloaded {key} -> {local_path}")
            return Path(local_path)
        except Exception as err:
            last_err = err
    raise RuntimeError(f"Could not download {key}. Last error: {last_err}")


def main():
    pr_path = download_table("pull_request")
    comments_path = download_table("pr_review_comments")
    users_path = download_table("all_user")

    pr_df = pd.read_parquet(pr_path)
    comments_df = pd.read_parquet(comments_path)
    users_df = pd.read_parquet(users_path)

    print("PR shape:", pr_df.shape)
    print("Comments shape:", comments_df.shape)
    print("Users shape:", users_df.shape)

    # 1. Bot users ki list banayein
    bot_ids = set()
    if {"id", "is_bot"}.issubset(users_df.columns):
        bot_ids = set(
            users_df.loc[users_df["is_bot"].fillna(False).astype(bool), "id"].dropna().tolist()
        )

    bot_logins = set()
    if "login" in users_df.columns:
        logins_lower = users_df["login"].fillna("").astype(str).str.lower()
        bot_logins = set(logins_lower[logins_lower.str.endswith("[bot]", na=False)].tolist())

    del users_df
    gc.collect()

    # 2. Human review comments filter karein (single-pass mask)
    comment_keep = pd.Series(True, index=comments_df.index)
    if "user_id" in comments_df.columns and bot_ids:
        comment_keep &= ~comments_df["user_id"].isin(bot_ids)

    for col in ["user", "login", "author"]:
        if col in comments_df.columns:
            s_lower = comments_df[col].fillna("").astype(str).str.lower()
            is_bot_login = s_lower.isin(bot_logins) | s_lower.str.contains(
                r"\[bot\]", regex=True, na=False
            )
            comment_keep &= ~is_bot_login

    human_comments = comments_df.loc[comment_keep].copy()
    del comments_df, comment_keep
    gc.collect()

    # 3. Merged, non-doc AI PRs filter karein (single-pass mask)
    pr_keep = pd.Series(True, index=pr_df.index)
    if "merged_at" in pr_df.columns:
        pr_keep &= pr_df["merged_at"].notna()

    exclude_pattern = r"\b(doc|docs|typo|changelog|license|translation)\b"
    for title_col in ["title", "pr_title", "name"]:
        if title_col in pr_df.columns:
            t_lower = pr_df[title_col].fillna("").astype(str).str.lower()
            is_doc_or_misc = t_lower.str.contains(exclude_pattern, regex=True, na=False)
            pr_keep &= ~is_doc_or_misc

    ai_prs = pr_df.loc[pr_keep].copy()
    del pr_df, pr_keep
    gc.collect()

    ai_prs.to_parquet(PROC_DIR / "candidate_ai_prs.parquet", index=False)
    human_comments.to_parquet(PROC_DIR / "human_review_comments.parquet", index=False)

    print(f"[DONE] Saved {len(ai_prs)} candidate AI PRs")
    print(f"[DONE] Saved {len(human_comments)} human review comments")


if __name__ == "__main__":
    main()