import json
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
MIN_COMMENT_LEN = 20
URL_RE = re.compile(r"repos/([^/]+/[^/]+)/pulls/(\d+)", re.IGNORECASE)


def log(msg: str) -> None:
    print(msg, flush=True)


def is_substantive_comment(text: object) -> bool:
    if text is None or pd.isna(text):
        return False
    s = re.sub(r"\s+", " ", str(text)).strip()
    if len(s) < MIN_COMMENT_LEN:
        return False
    low = s.lower()
    trivial_exact = {
        "lgtm", "lgtm!", "+1", "thanks", "thank you", "looks good",
        "looks good to me", "nice", "great", "approved", "approve", "done", "fixed",
    }
    if low in trivial_exact:
        return False
    if low.startswith(("codecov", "sonarcloud", "dependabot", "renovate", "bors r+")):
        return False
    return True


def classify_comment_theme(text: str) -> str:
    low = str(text).lower()
    if any(k in low for k in ("test", "coverage", "spec", "assert", "mock", "unit test")):
        return "testing_and_coverage"
    if any(k in low for k in ("error", "exception", "null", "undefined", "edge case", "timeout", "retry", "race", "bug")):
        return "error_handling_and_correctness"
    if any(k in low for k in ("refactor", "complexity", "readab", "clean", "duplicate", "naming", "extract", "modular")):
        return "readability_and_complexity"
    if any(k in low for k in ("perf", "latency", "memory", "cache", "query", "n+1", "async", "optimi")):
        return "performance_and_resource"
    if any(k in low for k in ("security", "auth", "token", "secret", "xss", "sql", "permission", "sanitiz")):
        return "security_and_safety"
    return "design_and_documentation"


def extract_repo_and_pr(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    repos = []
    nums = []

    url_col = next((c for c in out.columns if "url" in c.lower() and "pull" in c.lower()), None)
    repo_col = next((c for c in out.columns if c.lower() in {"repo_full_name", "repository_full_name", "repo_name", "repo"}), None)
    num_col = next((c for c in out.columns if c.lower() in {"pr_number", "pull_request_number", "number", "pr_id"}), None)

    for _, r in out.iterrows():
        repo_val = ""
        num_val = None

        if url_col and pd.notna(r.get(url_col)):
            m = URL_RE.search(str(r[url_col]).strip())
            if m:
                repo_val = m.group(1).strip().lower()
                try:
                    num_val = int(m.group(2))
                except Exception:
                    num_val = None

        if not repo_val and repo_col and pd.notna(r.get(repo_col)):
            repo_val = str(r[repo_col]).strip().lower()

        if num_val is None and num_col and pd.notna(r.get(num_col)):
            try:
                num_val = int(float(r[num_col]))
            except Exception:
                num_val = None

        repos.append(repo_val)
        nums.append(num_val)

    out["_repo_key"] = repos
    out["_pr_num"] = nums
    out = out[out["_pr_num"].notna()].copy()
    out["_pr_num"] = out["_pr_num"].astype(int)
    return out


def paired_stats_with_effect_size(df: pd.DataFrame, col_ai: str, col_hu: str, label: str) -> dict:
    if col_ai not in df.columns or col_hu not in df.columns:
        return {"metric": label, "n": 0}
    sub = df[[col_ai, col_hu]].apply(pd.to_numeric, errors="coerce").dropna()
    if sub.empty:
        return {"metric": label, "n": 0}

    a = sub[col_ai].to_numpy(dtype=float)
    h = sub[col_hu].to_numpy(dtype=float)
    diff = a - h

    # Hodges-Lehmann median of pairwise differences (or non-zero diffs)
    nonzero_diff = diff[diff != 0]
    hl_median = float(np.median(nonzero_diff)) if len(nonzero_diff) > 0 else 0.0

    p_val = None
    rank_biserial_r = None
    try:
        from scipy.stats import wilcoxon
        if len(nonzero_diff) >= 5:
            stat_w, p_val = wilcoxon(a[diff != 0], h[diff != 0], zero_method="wilcox")
            n_nz = len(nonzero_diff)
            max_w = n_nz * (n_nz + 1) / 2.0
            # Signed rank-biserial correlation from W
            pos_sum = float(np.sum(np.arange(1, n_nz + 1)[np.argsort(np.abs(nonzero_diff))][nonzero_diff[np.argsort(np.abs(nonzero_diff))] > 0]))
            neg_sum = max_w - pos_sum
            rank_biserial_r = round((pos_sum - neg_sum) / max_w, 4)
            p_val = round(float(p_val), 6)
    except Exception:
        p_val = None
        rank_biserial_r = None

    return {
        "metric": label,
        "n": int(len(sub)),
        "n_nonzero_pairs": int(len(nonzero_diff)),
        "ai_mean": round(float(np.mean(a)), 4),
        "ai_median": round(float(np.median(a)), 4),
        "human_mean": round(float(np.mean(h)), 4),
        "human_median": round(float(np.median(h)), 4),
        "diff_mean_ai_minus_human": round(float(np.mean(diff)), 4),
        "diff_median_ai_minus_human": round(float(np.median(diff)), 4),
        "hodges_lehmann_nonzero_diff": round(hl_median, 4),
        "rank_biserial_r": rank_biserial_r,
        "ai_gt_human": int(np.sum(diff > 0)),
        "ai_eq_human": int(np.sum(diff == 0)),
        "ai_lt_human": int(np.sum(diff < 0)),
        "wilcoxon_p": p_val,
    }


def main() -> None:
    matched_path = PROC_DIR / "matched_pairs.parquet"
    full_path = PROC_DIR / "pair_metrics_full.parquet"
    raw_comments_path = DATA_DIR / "raw" / "pr_review_comments.parquet"
    human_comments_path = PROC_DIR / "human_review_comments.parquet"

    matched_df = pd.read_parquet(matched_path).copy()
    metrics_df = pd.read_parquet(full_path).copy() if full_path.exists() else matched_df.copy()

    sources: list[tuple[str, Path]] = []
    if raw_comments_path.exists():
        sources.append(("raw_pr_review_comments", raw_comments_path))
    if human_comments_path.exists():
        sources.append(("processed_human_review_comments", human_comments_path))

    source_counts = {}
    all_sub_frames = []

    for name, path in sources:
        cdf = pd.read_parquet(path).copy()
        source_counts[name] = int(len(cdf))
        if "user_type" in cdf.columns:
            cdf = cdf[cdf["user_type"].astype(str).str.lower() != "bot"].copy()
        text_col = next(
            (c for c in cdf.columns if c.lower() in {"body", "comment_body", "text", "comment", "message"}),
            None,
        )
        if text_col is None:
            continue
        cdf["_body"] = cdf[text_col].astype(str)
        sub = cdf[cdf["_body"].apply(is_substantive_comment)].copy()
        sub = extract_repo_and_pr(sub)
        sub["theme"] = sub["_body"].apply(classify_comment_theme)
        sub["_source"] = name
        all_sub_frames.append(sub)

    combined_sub = pd.concat(all_sub_frames, ignore_index=True) if all_sub_frames else pd.DataFrame()
    if not combined_sub.empty:
        combined_sub = combined_sub.drop_duplicates(subset=["_repo_key", "_pr_num", "_body"]).reset_index(drop=True)

    ai_map: dict[tuple[str, int], list[tuple[object, str]]] = {}
    hu_map: dict[tuple[str, int], list[tuple[object, str]]] = {}
    for _, prow in matched_df.iterrows():
        pid = prow.get("pair_id")
        rkey = str(prow.get("repo_full_name", "")).strip().lower()
        if pd.notna(prow.get("ai_pr_number")):
            try:
                ai_map.setdefault((rkey, int(float(prow["ai_pr_number"]))), []).append((pid, rkey))
            except Exception:
                pass
        if pd.notna(prow.get("human_pr_number")):
            try:
                hu_map.setdefault((rkey, int(float(prow["human_pr_number"]))), []).append((pid, rkey))
            except Exception:
                pass

    linked_rows = []
    if not combined_sub.empty:
        for _, crow in combined_sub.iterrows():
            key = (crow["_repo_key"], int(crow["_pr_num"]))
            body = str(crow["_body"])
            theme = str(crow["theme"])
            src = str(crow["_source"])
            user = str(crow.get("user", ""))
            path_val = str(crow.get("path", ""))

            for pid, actual_repo in ai_map.get(key, []):
                linked_rows.append({
                    "pair_id": pid,
                    "pr_side": "ai",
                    "pr_number": int(crow["_pr_num"]),
                    "repo_full_name": actual_repo,
                    "source": src,
                    "user": user,
                    "path": path_val,
                    "theme": theme,
                    "comment_body": body,
                })
            for pid, actual_repo in hu_map.get(key, []):
                linked_rows.append({
                    "pair_id": pid,
                    "pr_side": "human",
                    "pr_number": int(crow["_pr_num"]),
                    "repo_full_name": actual_repo,
                    "source": src,
                    "user": user,
                    "path": path_val,
                    "theme": theme,
                    "comment_body": body,
                })

    linked_df = pd.DataFrame(linked_rows)
    if not linked_df.empty:
        linked_df = linked_df.drop_duplicates(subset=["pair_id", "pr_side", "pr_number", "comment_body"]).reset_index(drop=True)

    linked_df.to_parquet(PROC_DIR / "linked_review_comments.parquet", index=False)
    linked_df.to_csv(PROC_DIR / "linked_review_comments.csv", index=False)

    if "pair_id" in matched_df.columns and "pair_id" in metrics_df.columns:
        extra_cols = [c for c in matched_df.columns if c not in metrics_df.columns or c == "pair_id"]
        final_df = pd.merge(metrics_df, matched_df[extra_cols], on="pair_id", how="left")
    else:
        final_df = metrics_df.copy()

    if not linked_df.empty and "pair_id" in final_df.columns:
        ai_c = linked_df[linked_df["pr_side"] == "ai"].groupby("pair_id").size().rename("ai_substantive_comments")
        hu_c = linked_df[linked_df["pr_side"] == "human"].groupby("pair_id").size().rename("human_substantive_comments")
        final_df = final_df.drop(columns=[c for c in ["ai_substantive_comments", "human_substantive_comments"] if c in final_df.columns])
        final_df = final_df.merge(ai_c, on="pair_id", how="left").merge(hu_c, on="pair_id", how="left")
    else:
        final_df["ai_substantive_comments"] = 0
        final_df["human_substantive_comments"] = 0

    final_df["ai_substantive_comments"] = final_df["ai_substantive_comments"].fillna(0).astype(int)
    final_df["human_substantive_comments"] = final_df["human_substantive_comments"].fillna(0).astype(int)

    final_df.to_parquet(PROC_DIR / "final_study_dataset.parquet", index=False)
    final_df.to_csv(PROC_DIR / "final_study_dataset.csv", index=False)

    active_comments_df = final_df[
        (final_df["ai_substantive_comments"] + final_df["human_substantive_comments"]) > 0
    ].copy()

    stats_list = [
        paired_stats_with_effect_size(final_df, "ai_repo_commits_180d", "human_repo_commits_180d", "180-Day Repo Commits"),
        paired_stats_with_effect_size(final_df, "ai_radon_avg_cc", "human_radon_avg_cc", "Radon Average CC"),
        paired_stats_with_effect_size(final_df, "ai_lizard_avg_ccn", "human_lizard_avg_ccn", "Lizard Average CCN"),
        paired_stats_with_effect_size(final_df, "ai_substantive_comments", "human_substantive_comments", "Substantive Review Comments (All 400 Pairs)"),
        paired_stats_with_effect_size(active_comments_df, "ai_substantive_comments", "human_substantive_comments", "Substantive Review Comments (Active Pairs Only)"),
    ]

    ai_cnt = int((linked_df["pr_side"] == "ai").sum()) if not linked_df.empty else 0
    hu_cnt = int((linked_df["pr_side"] == "human").sum()) if not linked_df.empty else 0
    theme_counts = linked_df["theme"].value_counts().to_dict() if not linked_df.empty else {}

    comment_summary = {
        "source_raw_counts": source_counts,
        "unique_substantive_comments_filtered": int(len(combined_sub)),
        "linked_substantive_comments": int(len(linked_df)),
        "ai_linked_comments": ai_cnt,
        "human_linked_comments": hu_cnt,
        "active_pairs_with_comments": int(len(active_comments_df)),
        "themes": theme_counts,
    }

    summary_payload = {
        "total_pairs": int(len(final_df)),
        "cloned_pairs": int(final_df["clone_ok"].sum()) if "clone_ok" in final_df.columns else 0,
        "paired_comparisons": stats_list,
        "review_comments": comment_summary,
    }

    with open(PROC_DIR / "study_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    lines = [
        "# AI vs. Human PR Maintainability Study Summary (Refined Stats & Effect Sizes)",
        "",
        f"- **Total Matched Pairs:** {summary_payload['total_pairs']}",
        f"- **Cloned Pairs (`clone_ok`):** {summary_payload['cloned_pairs']}",
        f"- **Active Commented Pairs:** {len(active_comments_df)}",
        "",
        "## Paired Quantitative Comparisons & Effect Sizes",
        "",
        "| Metric | N (Non-zero) | AI Mean / Median | Human Mean / Median | AI - Human Mean | HL Diff (Non-zero) | Rank-Biserial r | AI > / == / < Human | Wilcoxon p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats_list:
        if s.get("n", 0) == 0:
            lines.append(f"| {s['metric']} | 0 | - | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| {s['metric']} | {s['n']} ({s.get('n_nonzero_pairs', 0)}) | "
                f"{s['ai_mean']} / {s['ai_median']} | "
                f"{s['human_mean']} / {s['human_median']} | "
                f"{s['diff_mean_ai_minus_human']} | "
                f"{s['hodges_lehmann_nonzero_diff']} | "
                f"{s['rank_biserial_r'] if s['rank_biserial_r'] is not None else '-'} | "
                f"{s['ai_gt_human']} / {s['ai_eq_human']} / {s['ai_lt_human']} | "
                f"{s['wilcoxon_p'] if s['wilcoxon_p'] is not None else '-'} |"
            )

    lines.extend([
        "",
        "## Substantive Review Comments",
        "",
        f"- **Unique Substantive Comments Filtered:** {comment_summary['unique_substantive_comments_filtered']}",
        f"- **Linked Substantive Comments:** {comment_summary['linked_substantive_comments']} "
        f"(AI: {comment_summary['ai_linked_comments']}, Human: {comment_summary['human_linked_comments']})",
        "",
        "### Themes",
        "",
    ])
    for k, v in theme_counts.items():
        lines.append(f"- **{k}:** {v}")

    with open(PROC_DIR / "study_summary_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log(f"Linked substantive comments: {len(linked_df)} (AI={ai_cnt}, Human={hu_cnt}) across {len(active_comments_df)} active pairs.")


if __name__ == "__main__":
    main()