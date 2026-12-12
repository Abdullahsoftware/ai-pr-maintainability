"""Re-match AI vs human PRs from pull_request.parquet using merge-date tolerance and non-bot human filter."""
import argparse
import pandas as pd


BOT_TOKENS = ("bot", "dependabot", "renovate", "greenkeeper", "snyk", "codecov")


def is_bot_user(u) -> bool:
    if pd.isna(u):
        return False
    s = str(u).strip().lower()
    return s.endswith("[bot]") or any(t in s for t in BOT_TOKENS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/raw/pull_request.parquet")
    ap.add_argument("--max-days", type=float, default=90.0)
    ap.add_argument("--max-per-repo", type=int, default=5)
    ap.add_argument("--out", default="data/processed/rematched_pairs_90d.csv")
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)
    df["merged_dt"] = pd.to_datetime(df["merged_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["merged_dt", "repo_url"]).copy()

    has_agent = df["agent"].notna() & (df["agent"].astype(str).str.strip() != "") & (df["agent"].astype(str).str.lower() != "none")
    ai_df = df[has_agent].copy()
    hu_df = df[~has_agent & (~df["user"].apply(is_bot_user))].copy()

    pairs = []
    for repo_url, g_ai in ai_df.groupby("repo_url"):
        g_hu = hu_df[hu_df["repo_url"] == repo_url]
        if g_hu.empty:
            continue
        used_hu = set()
        cands = []
        for idx_a, ra in g_ai.iterrows():
            for idx_h, rh in g_hu.iterrows():
                gap = abs((ra["merged_dt"] - rh["merged_dt"]).total_seconds()) / 86400.0
                if gap <= args.max_days:
                    cands.append((gap, idx_a, idx_h))
        cands.sort(key=lambda x: x[0])
        cnt = 0
        for gap, idx_a, idx_h in cands:
            if cnt >= args.max_per_repo or idx_h in used_hu:
                continue
            used_hu.add(idx_h)
            cnt += 1
            ra = g_ai.loc[idx_a]
            rh = g_hu.loc[idx_h]
            signed_days = (ra["merged_dt"] - rh["merged_dt"]).total_seconds() / 86400.0
            pairs.append({
                "repo_url": repo_url,
                "ai_pr_number": ra["number"],
                "human_pr_number": rh["number"],
                "ai_agent": ra["agent"],
                "human_user": rh["user"],
                "abs_merge_days": gap,
                "signed_merge_days": signed_days,
            })

    out_df = pd.DataFrame(pairs)
    out_df.to_csv(args.out, index=False)
    print(f"Matched {len(out_df)} pairs across {out_df['repo_url'].nunique() if len(out_df) else 0} repos -> {args.out}")


if __name__ == "__main__":
    main()
