import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
MIN_COMMENT_LEN = 20

URL_RE = re.compile(r"repos/([^/]+/[^/]+)/pulls/(\d+)", re.IGNORECASE)


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_pr_url(url: object) -> tuple[str, int | None]:
    if not url or pd.isna(url):
        return "", None
    m = URL_RE.search(str(url).strip())
    if not m:
        return "", None
    repo = m.group(1).strip().lower()
    try:
        num = int(m.group(2))
    except Exception:
        num = None
    return repo, num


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


def paired_metric_summary(df: pd.DataFrame, col_ai: str, col_hu: str, label: str) -> dict:
    if col_ai not in df.columns or col_hu not in df.columns:
        return {"metric": label, "n": 0}
    sub = df[[col_ai, col_hu]].apply(pd.to_numeric, errors="coerce").dropna()
    if sub.empty:
        return {"metric": label, "n": 0}
    diff = sub[col_ai] - sub[col_hu]
    p_val = None
    try:
        from scipy.stats import wilcoxon
        nonzero = diff[diff != 0]
        if len(nonzero) >= 5:
            _, p_val = wilcoxon(sub.loc[nonzero.index, col_ai], sub.loc[nonzero.index, col_hu])
            p_val = round(float(p_val), 6)
    except Exception:
        p_val = None

    return {
        "metric": label,
        "n": int(len(sub)),
        "ai_mean": round(float(sub[col_ai].mean()), 4),
        "ai_median": round(float(sub[col_ai].median()), 4),
        "human_mean": round(float(sub[col_hu].mean()), 4),
        "human_median": round(float(sub[col_hu].median()), 4),
        "diff_mean_ai_minus_human": round(float(diff.mean()), 4),
        "diff_median_ai_minus_human": round(float(diff.median()), 4),
        "ai_gt_human": int((diff > 0).sum()),
        "ai_eq_human": int((diff == 0).sum()),
        "ai_lt_human": int((diff < 0).sum()),
        "wilcoxon_p": p_val,
    }


def main() -> None:
    matched_path = PROC_DIR / "matched_pairs.parquet"
    full_path = PROC_DIR / "pair_metrics_full.parquet"
    raw_comments_path = DATA_DIR / "raw" / "pr_review_comments.parquet"
    human_comments_path = PROC_DIR / "human_review_comments.parquet"

    if not matched_path.exists():
        raise FileNotFoundError("matched_pairs.parquet not found.")
    matched_df = pd.read_parquet(matched_path).copy()

    if full_path.exists():
        metrics_df = pd.read_parquet(full_path).copy()
    elif (PROC_DIR / "pair_metrics.parquet").exists():
        metrics_df = pd.read_parquet(PROC_DIR / "pair_metrics.parquet").copy()
    else:
        metrics_df = matched_df.copy()

    comment_source = raw_comments_path if raw_comments_path.exists() else human_comments_path
    if not comment_source.exists():
        raise FileNotFoundError("No pr_review_comments.parquet or human_review_comments.parquet found.")

    cdf = pd.read_parquet(comment_source).copy()
    raw_count = int(len(cdf))

    # Filter out bot accounts if user_type exists
    if "user_type" in cdf.columns:
        cdf = cdf[cdf["user_type"].astype(str).str.lower() != "bot"].copy()

    sub_df = cdf[cdf["body"].apply(is_substantive_comment)].copy()
    sub_df["theme"] = sub_df["body"].apply(classify_comment_theme)

    parsed = sub_df["pull_request_url"].apply(parse_pr_url)
    sub_df["_repo_key"] = [x[0] for x in parsed]
    sub_df["_pr_num"] = [x[1] for x in parsed]
    sub_df = sub_df[sub_df["_pr_num"].notna()].copy()
    sub_df["_pr_num"] = sub_df["_pr_num"].astype(int)

    ai_map: dict[tuple[str, int], list[tuple[object, str]]] = {}
    hu_map: dict[tuple[str, int], list[tuple[object, str]]] = {}

    for _, prow in matched_df.iterrows():
        pid = prow.get("pair_id")
        rkey = str(prow.get("repo_full_name", "")).strip().lower()
        if pd.notna(prow.get("ai_pr_number")):
            try:
                num = int(float(prow["ai_pr_number"]))
                ai_map.setdefault((rkey, num), []).append((pid, rkey))
            except Exception:
                pass
        if pd.notna(prow.get("human_pr_number")):
            try:
                num = int(float(prow["human_pr_number"]))
                hu_map.setdefault((rkey, num), []).append((pid, rkey))
            except Exception:
                pass

    linked_rows = []
    for _, crow in sub_df.iterrows():
        key = (crow["_repo_key"], int(crow["_pr_num"]))
        body = str(crow["body"])
        theme = str(crow["theme"])
        user = str(crow.get("user", ""))
        path_val = str(crow.get("path", ""))

        for pid, actual_repo in ai_map.get(key, []):
            linked_rows.append({
                "pair_id": pid,
                "pr_side": "ai",
                "pr_number": int(crow["_pr_num"]),
                "repo_full_name": actual_repo,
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
        final_df = final_df.merge(ai_c, on="pair_id", how="left").merge(hu_c, on="pair_id", how="left")
    else:
        final_df["ai_substantive_comments"] = 0
        final_df["human_substantive_comments"] = 0

    final_df["ai_substantive_comments"] = final_df["ai_substantive_comments"].fillna(0).astype(int)
    final_df["human_substantive_comments"] = final_df["human_substantive_comments"].fillna(0).astype(int)

    final_df.to_parquet(PROC_DIR / "final_study_dataset.parquet", index=False)
    final_df.to_csv(PROC_DIR / "final_study_dataset.csv", index=False)

    ai_cnt = int((linked_df["pr_side"] == "ai").sum()) if not linked_df.empty else 0
    hu_cnt = int((linked_df["pr_side"] == "human").sum()) if not linked_df.empty else 0
    theme_counts = linked_df["theme"].value_counts().to_dict() if not linked_df.empty else {}

    comment_summary = {
        "raw_comments_loaded": raw_count,
        "substantive_comments_filtered": int(len(sub_df)),
        "linked_substantive_comments": int(len(linked_df)),
        "ai_linked_comments": ai_cnt,
        "human_linked_comments": hu_cnt,
        "themes": theme_counts,
    }

    stats_list = [
        paired_metric_summary(final_df, "ai_repo_commits_180d", "human_repo_commits_180d", "180-Day Repo Commits"),
        paired_metric_summary(final_df, "ai_radon_avg_cc", "human_radon_avg_cc", "Radon Average CC"),
        paired_metric_summary(final_df, "ai_lizard_avg_ccn", "human_lizard_avg_ccn", "Lizard Average CCN"),
        paired_metric_summary(final_df, "ai_substantive_comments", "human_substantive_comments", "Substantive Review Comments"),
    ]

    summary_payload = {
        "total_pairs": int(len(final_df)),
        "cloned_pairs": int(final_df["clone_ok"].sum()) if "clone_ok" in final_df.columns else 0,
        "non_null_counts": {
            c: int(final_df[c].notna().sum())
            for c in [
                "ai_repo_commits_180d", "human_repo_commits_180d",
                "ai_radon_avg_cc", "human_radon_avg_cc",
                "ai_lizard_avg_ccn", "human_lizard_avg_ccn",
            ]
            if c in final_df.columns
        },
        "paired_comparisons": stats_list,
        "review_comments": comment_summary,
    }

    with open(PROC_DIR / "study_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    lines = [
        "# AI vs. Human PR Maintainability Study Summary",
        "",
        f"- **Total Matched Pairs:** {summary_payload['total_pairs']}",
        f"- **Cloned Pairs (`clone_ok`):** {summary_payload['cloned_pairs']}",
        "",
        "## Paired Quantitative Comparisons",
        "",
        "| Metric | N | AI Mean / Median | Human Mean / Median | AI - Human Mean | AI > / == / < Human | Wilcoxon p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats_list:
        if s.get("n", 0) == 0:
            lines.append(f"| {s['metric']} | 0 | - | - | - | - | - |")
        else:
            lines.append(
                f"| {s['metric']} | {s['n']} | "
                f"{s['ai_mean']} / {s['ai_median']} | "
                f"{s['human_mean']} / {s['human_median']} | "
                f"{s['diff_mean_ai_minus_human']} | "
                f"{s['ai_gt_human']} / {s['ai_eq_human']} / {s['ai_lt_human']} | "
                f"{s['wilcoxon_p'] if s['wilcoxon_p'] is not None else '-'} |"
            )

    lines.extend([
        "",
        "## Substantive Review Comments",
        "",
        f"- **Substantive Comments Filtered:** {comment_summary['substantive_comments_filtered']}",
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

    log(f"Linked substantive comments: {len(linked_df)} (AI={ai_cnt}, Human={hu_cnt})")
    log("Updated linked_review_comments, final_study_dataset, study_summary.json, and study_summary_report.md.")


if __name__ == "__main__":
    main()