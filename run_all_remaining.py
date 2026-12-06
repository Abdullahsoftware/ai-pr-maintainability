import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
REPOS_DIR = ROOT / "repos"

PROC_DIR.mkdir(parents=True, exist_ok=True)
REPOS_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILES_PER_SNAPSHOT = 20
MAX_BLOB_BYTES = 512_000  # 500 KB cap to prevent MemoryError on huge files
CMD_TIMEOUT_SEC = 5
CHECKPOINT_EVERY = 15
MIN_COMMENT_LEN = 20

CODE_EXTS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java",
    ".go", ".rs", ".cpp", ".c", ".cs", ".rb", ".php", ".kt", ".swift",
)


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_optional_packages() -> tuple[bool, bool]:
    has_radon = False
    has_lizard = False
    try:
        import radon.complexity  # noqa: F401
        has_radon = True
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "radon"], check=False)
        try:
            import radon.complexity  # noqa: F401
            has_radon = True
        except ImportError:
            has_radon = False

    try:
        import lizard  # noqa: F401
        has_lizard = True
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lizard"], check=False)
        try:
            import lizard  # noqa: F401
            has_lizard = True
        except ImportError:
            has_lizard = False

    return has_radon, has_lizard


def git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    return env


def run_git_bytes(args: list[str], cwd: Path, timeout: int = CMD_TIMEOUT_SEC) -> tuple[bool, bytes]:
    try:
        res = subprocess.run(
            ["git", "-c", "credential.interactive=never", *args],
            cwd=str(cwd),
            env=git_env(),
            capture_output=True,
            timeout=timeout,
        )
        out = res.stdout or b""
        if len(out) > MAX_BLOB_BYTES * 2:
            out = b""
        if res.returncode == 0:
            return True, out
        err = res.stderr or b""
        return False, err[:200]
    except MemoryError:
        gc.collect()
        return False, b"MemoryError"
    except Exception as err:
        return False, str(err).encode("utf-8", errors="replace")[:200]


def list_files_at_commit(repo_dir: Path, commit_sha: str) -> list[str]:
    ok, raw = run_git_bytes(["ls-tree", "-r", "--name-only", commit_sha], cwd=repo_dir, timeout=8)
    if not ok or not raw:
        return []
    text = raw.decode("utf-8", errors="replace")
    files = [line.strip() for line in text.splitlines() if line.strip().lower().endswith(CODE_EXTS)]
    return files[:MAX_FILES_PER_SNAPSHOT]


def read_blob_text_at_commit(repo_dir: Path, commit_sha: str, rel_path: str) -> str | None:
    ok, raw = run_git_bytes(["show", f"{commit_sha}:{rel_path}"], cwd=repo_dir, timeout=CMD_TIMEOUT_SEC)
    if not ok or not raw or len(raw) > MAX_BLOB_BYTES or b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def compute_snapshot_complexity(
    repo_dir: Path,
    commit_sha: str | None,
    cache: dict[tuple[str, str], tuple[float | None, float | None]],
    lizard_mod,
    cc_visit_fn,
) -> tuple[float | None, float | None]:
    if not commit_sha or pd.isna(commit_sha) or not (repo_dir / ".git").exists():
        return None, None

    sha = str(commit_sha).strip()
    key = (repo_dir.name, sha)
    if key in cache:
        return cache[key]

    files = list_files_at_commit(repo_dir, sha)
    if not files:
        cache[key] = (None, None)
        return None, None

    radon_scores: list[float] = []
    lizard_ccns: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i, rel_path in enumerate(files):
            text = read_blob_text_at_commit(repo_dir, sha, rel_path)
            if not text:
                continue

            ext = Path(rel_path).suffix.lower() or ".txt"
            temp_file = tmp_path / f"f_{i}{ext}"
            temp_file.write_text(text, encoding="utf-8", errors="replace")

            if lizard_mod is not None:
                try:
                    analysis = lizard_mod.analyze_file(str(temp_file))
                    for fn in analysis.function_list:
                        ccn = getattr(fn, "cyclomatic_complexity", None)
                        if ccn is not None:
                            lizard_ccns.append(float(ccn))
                except Exception:
                    pass

            if cc_visit_fn is not None and ext == ".py":
                try:
                    for block in cc_visit_fn(text):
                        comp = getattr(block, "complexity", None)
                        if comp is not None:
                            radon_scores.append(float(comp))
                except Exception:
                    pass

    avg_radon = round(sum(radon_scores) / len(radon_scores), 3) if radon_scores else None
    avg_lizard = round(sum(lizard_ccns) / len(lizard_ccns), 3) if lizard_ccns else None

    if len(cache) > 500:
        cache.clear()
    cache[key] = (avg_radon, avg_lizard)
    return avg_radon, avg_lizard


def save_complexity_checkpoint(df: pd.DataFrame) -> None:
    df["delta_radon_cc"] = pd.to_numeric(df["ai_radon_avg_cc"], errors="coerce") - pd.to_numeric(
        df["human_radon_avg_cc"], errors="coerce"
    )
    df["delta_lizard_ccn"] = pd.to_numeric(df["ai_lizard_avg_ccn"], errors="coerce") - pd.to_numeric(
        df["human_lizard_avg_ccn"], errors="coerce"
    )
    df.to_parquet(PROC_DIR / "pair_metrics_full.parquet", index=False)
    df.to_csv(PROC_DIR / "pair_metrics_full.csv", index=False)


def step_complexity(has_radon: bool, has_lizard: bool) -> pd.DataFrame:
    log("\n=== STEP 1: Complexity Metrics (Radon + Lizard) ===")
    base_path = PROC_DIR / "pair_metrics.parquet"
    full_path = PROC_DIR / "pair_metrics_full.parquet"

    if base_path.exists():
        df = pd.read_parquet(base_path).copy()
    elif (PROC_DIR / "pair_metrics.csv").exists():
        df = pd.read_csv(PROC_DIR / "pair_metrics.csv").copy()
    else:
        raise FileNotFoundError("pair_metrics.parquet or pair_metrics.csv not found.")

    for col in ["ai_radon_avg_cc", "human_radon_avg_cc", "ai_lizard_avg_ccn", "human_lizard_avg_ccn"]:
        if col not in df.columns:
            df[col] = math.nan

    if full_path.exists():
        prev = pd.read_parquet(full_path)
        if len(prev) == len(df):
            for col in ["ai_radon_avg_cc", "human_radon_avg_cc", "ai_lizard_avg_ccn", "human_lizard_avg_ccn"]:
                if col in prev.columns:
                    df[col] = prev[col]

    lizard_mod = None
    cc_visit_fn = None
    if has_lizard:
        import lizard as _lz
        lizard_mod = _lz
    if has_radon:
        from radon.complexity import cc_visit as _cc
        cc_visit_fn = _cc

    cache: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    total = len(df)
    for idx, row in df.iterrows():
        if not bool(row.get("clone_ok", False)):
            continue
        already_ai = pd.notna(row.get("ai_lizard_avg_ccn")) or pd.notna(row.get("ai_radon_avg_cc"))
        already_hu = pd.notna(row.get("human_lizard_avg_ccn")) or pd.notna(row.get("human_radon_avg_cc"))
        if already_ai and already_hu:
            continue

        repo_dir = REPOS_DIR / str(row.get("repo_full_name", "")).replace("/", "__")
        r_ai, l_ai = compute_snapshot_complexity(
            repo_dir, row.get("ai_commit_before_merge"), cache, lizard_mod, cc_visit_fn
        )
        r_hu, l_hu = compute_snapshot_complexity(
            repo_dir, row.get("human_commit_before_merge"), cache, lizard_mod, cc_visit_fn
        )

        df.at[idx, "ai_radon_avg_cc"] = r_ai if r_ai is not None else math.nan
        df.at[idx, "human_radon_avg_cc"] = r_hu if r_hu is not None else math.nan
        df.at[idx, "ai_lizard_avg_ccn"] = l_ai if l_ai is not None else math.nan
        df.at[idx, "human_lizard_avg_ccn"] = l_hu if l_hu is not None else math.nan

        step_num = idx + 1
        if step_num % CHECKPOINT_EVERY == 0 or step_num == total:
            save_complexity_checkpoint(df)
            gc.collect()
            log(
                f"[Complexity] {step_num}/{total} | "
                f"radon_ai={int(df['ai_radon_avg_cc'].notna().sum())} | "
                f"lizard_ai={int(df['ai_lizard_avg_ccn'].notna().sum())} | checkpoint saved"
            )

    save_complexity_checkpoint(df)
    return df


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


def is_substantive_comment(text: str) -> bool:
    if not text:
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


def load_comments_dataframe() -> pd.DataFrame:
    candidates: list[Path] = []
    for p in DATA_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".parquet", ".csv", ".jsonl", ".json"}:
            name_low = p.name.lower()
            if any(k in name_low for k in ("comment", "review", "aidev", "pr_")):
                if "pair_metrics" not in name_low and "matched_pairs" not in name_low and "final_study" not in name_low:
                    candidates.append(p)

    for p in candidates:
        try:
            if p.suffix.lower() == ".parquet":
                cdf = pd.read_parquet(p)
            elif p.suffix.lower() == ".csv":
                cdf = pd.read_csv(p, low_memory=False)
            elif p.suffix.lower() == ".jsonl":
                cdf = pd.read_json(p, lines=True)
            else:
                cdf = pd.read_json(p)
            if isinstance(cdf, pd.DataFrame) and len(cdf) > 0:
                text_cols = [c for c in cdf.columns if any(k in c.lower() for k in ("body", "comment", "text", "message", "content"))]
                if text_cols:
                    log(f"[Comments] Loaded local file: {p} (rows={len(cdf)})")
                    return cdf
        except Exception:
            continue

    try:
        from datasets import load_dataset
        for cfg in ("pr_review_comments", "review_comments", "pr_comments", "comments", "all"):
            try:
                ds = load_dataset("hao-li/AIDev", cfg, split="train[:50000]")
                cdf = ds.to_pandas()
                if len(cdf) > 0:
                    log(f"[Comments] Loaded from hao-li/AIDev ({cfg}): rows={len(cdf)}")
                    return cdf
            except Exception:
                continue
    except Exception:
        pass

    return pd.DataFrame()


def step_link_comments(matched_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log("\n=== STEP 2: Substantive Review Comments Linking ===")
    comments_raw = load_comments_dataframe()
    if comments_raw.empty:
        log("[Comments] No external review comments file/dataset found; creating empty link summary.")
        empty_links = pd.DataFrame(columns=["pair_id", "pr_side", "pr_number", "repo_full_name", "theme", "comment_body"])
        empty_links.to_parquet(PROC_DIR / "linked_review_comments.parquet", index=False)
        empty_links.to_csv(PROC_DIR / "linked_review_comments.csv", index=False)
        return empty_links, {
            "raw_comments_loaded": 0,
            "substantive_comments_filtered": 0,
            "linked_substantive_comments": 0,
            "ai_linked_comments": 0,
            "human_linked_comments": 0,
            "themes": {},
        }

    text_col = next(
        (c for c in comments_raw.columns if c.lower() in {"body", "comment_body", "text", "comment", "message"}),
        next((c for c in comments_raw.columns if any(k in c.lower() for k in ("body", "comment", "text", "message"))), None),
    )
    pr_col = next(
        (c for c in comments_raw.columns if c.lower() in {"pr_number", "pull_request_number", "number", "pr_id"}),
        next((c for c in comments_raw.columns if "pr" in c.lower() and ("num" in c.lower() or "id" in c.lower())), None),
    )
    repo_col = next(
        (c for c in comments_raw.columns if "repo" in c.lower()),
        None,
    )

    cdf = comments_raw.copy()
    if text_col is None:
        cdf["comment_body"] = ""
    else:
        cdf["comment_body"] = cdf[text_col].astype(str)

    sub_df = cdf[cdf["comment_body"].apply(is_substantive_comment)].copy()
    sub_df["theme"] = sub_df["comment_body"].apply(classify_comment_theme)

    ai_pr_col = next((c for c in matched_df.columns if "ai" in c.lower() and ("number" in c.lower() or "pr" in c.lower())), None)
    hu_pr_col = next((c for c in matched_df.columns if "human" in c.lower() and ("number" in c.lower() or "pr" in c.lower())), None)

    linked_rows = []
    if pr_col is not None and (ai_pr_col is not None or hu_pr_col is not None):
        sub_df["_pr_key"] = pd.to_numeric(sub_df[pr_col], errors="coerce").astype("Int64")
        if repo_col is not None:
            sub_df["_repo_key"] = sub_df[repo_col].astype(str).str.strip().str.lower()
        else:
            sub_df["_repo_key"] = ""

        ai_map: dict[tuple[str, int], list[tuple[object, str]]] = {}
        hu_map: dict[tuple[str, int], list[tuple[object, str]]] = {}

        for _, prow in matched_df.iterrows():
            pid = prow.get("pair_id")
            rkey = str(prow.get("repo_full_name", "")).strip().lower()
            if ai_pr_col and pd.notna(prow.get(ai_pr_col)):
                try:
                    num = int(float(prow[ai_pr_col]))
                    ai_map.setdefault((rkey, num), []).append((pid, rkey))
                    if rkey:
                        ai_map.setdefault(("", num), []).append((pid, rkey))
                except Exception:
                    pass
            if hu_pr_col and pd.notna(prow.get(hu_pr_col)):
                try:
                    num = int(float(prow[hu_pr_col]))
                    hu_map.setdefault((rkey, num), []).append((pid, rkey))
                    if rkey:
                        hu_map.setdefault(("", num), []).append((pid, rkey))
                except Exception:
                    pass

        for _, crow in sub_df.iterrows():
            pr_num = crow["_pr_key"]
            if pd.isna(pr_num):
                continue
            num_int = int(pr_num)
            rkey = crow["_repo_key"]
            body = crow["comment_body"]
            theme = crow["theme"]

            hits_ai = ai_map.get((rkey, num_int)) or (ai_map.get(("", num_int), []) if not rkey else [])
            hits_hu = hu_map.get((rkey, num_int)) or (hu_map.get(("", num_int), []) if not rkey else [])

            for pid, actual_repo in hits_ai:
                linked_rows.append({
                    "pair_id": pid,
                    "pr_side": "ai",
                    "pr_number": num_int,
                    "repo_full_name": actual_repo or rkey,
                    "theme": theme,
                    "comment_body": body,
                })
            for pid, actual_repo in hits_hu:
                linked_rows.append({
                    "pair_id": pid,
                    "pr_side": "human",
                    "pr_number": num_int,
                    "repo_full_name": actual_repo or rkey,
                    "theme": theme,
                    "comment_body": body,
                })

    linked_df = pd.DataFrame(linked_rows)
    if not linked_df.empty:
        linked_df = linked_df.drop_duplicates(subset=["pair_id", "pr_side", "comment_body"]).reset_index(drop=True)

    linked_df.to_parquet(PROC_DIR / "linked_review_comments.parquet", index=False)
    linked_df.to_csv(PROC_DIR / "linked_review_comments.csv", index=False)

    ai_cnt = int((linked_df["pr_side"] == "ai").sum()) if not linked_df.empty else 0
    hu_cnt = int((linked_df["pr_side"] == "human").sum()) if not linked_df.empty else 0
    theme_counts = linked_df["theme"].value_counts().to_dict() if not linked_df.empty else {}

    summary = {
        "raw_comments_loaded": int(len(cdf)),
        "substantive_comments_filtered": int(len(sub_df)),
        "linked_substantive_comments": int(len(linked_df)),
        "ai_linked_comments": ai_cnt,
        "human_linked_comments": hu_cnt,
        "themes": theme_counts,
    }
    log(
        f"[Comments] Raw={summary['raw_comments_loaded']} | "
        f"Substantive={summary['substantive_comments_filtered']} | "
        f"Linked={summary['linked_substantive_comments']} (AI={ai_cnt}, Human={hu_cnt})"
    )
    return linked_df, summary


def main() -> None:
    log("Starting memory-safe automated end-to-end study pipeline...")
    has_radon, has_lizard = ensure_optional_packages()
    log(f"Complexity backends -> radon={has_radon} | lizard={has_lizard}")

    metrics_df = step_complexity(has_radon, has_lizard)

    matched_path = PROC_DIR / "matched_pairs.parquet"
    if matched_path.exists():
        matched_df = pd.read_parquet(matched_path).copy()
        if "pair_id" in matched_df.columns and "pair_id" in metrics_df.columns:
            extra_cols = [c for c in matched_df.columns if c not in metrics_df.columns or c == "pair_id"]
            final_df = pd.merge(metrics_df, matched_df[extra_cols], on="pair_id", how="left")
        else:
            final_df = metrics_df.copy()
    else:
        matched_df = metrics_df.copy()
        final_df = metrics_df.copy()

    linked_df, comment_summary = step_link_comments(matched_df)

    if not linked_df.empty and "pair_id" in final_df.columns:
        ai_c = linked_df[linked_df["pr_side"] == "ai"].groupby("pair_id").size().rename("ai_substantive_comments")
        hu_c = linked_df[linked_df["pr_side"] == "human"].groupby("pair_id").size().rename("human_substantive_comments")
        final_df = final_df.merge(ai_c, on="pair_id", how="left").merge(hu_c, on="pair_id", how="left")
        final_df["ai_substantive_comments"] = final_df["ai_substantive_comments"].fillna(0).astype(int)
        final_df["human_substantive_comments"] = final_df["human_substantive_comments"].fillna(0).astype(int)

    final_df.to_parquet(PROC_DIR / "final_study_dataset.parquet", index=False)
    final_df.to_csv(PROC_DIR / "final_study_dataset.csv", index=False)

    stats_list = [
        paired_metric_summary(final_df, "ai_repo_commits_180d", "human_repo_commits_180d", "180-Day Repo Commits"),
        paired_metric_summary(final_df, "ai_radon_avg_cc", "human_radon_avg_cc", "Radon Average CC"),
        paired_metric_summary(final_df, "ai_lizard_avg_ccn", "human_lizard_avg_ccn", "Lizard Average CCN"),
    ]
    if "ai_substantive_comments" in final_df.columns and "human_substantive_comments" in final_df.columns:
        stats_list.append(
            paired_metric_summary(
                final_df, "ai_substantive_comments", "human_substantive_comments", "Substantive Review Comments"
            )
        )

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
    ])

    with open(PROC_DIR / "study_summary_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log("\n[ALL DONE] Generated:")
    log(" - data/processed/pair_metrics_full.csv & .parquet")
    log(" - data/processed/linked_review_comments.csv & .parquet")
    log(" - data/processed/final_study_dataset.csv & .parquet")
    log(" - data/processed/study_summary.json")
    log(" - data/processed/study_summary_report.md")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("[ERROR] Pipeline encountered an unexpected error:")
        traceback.print_exc()
        sys.exit(1)