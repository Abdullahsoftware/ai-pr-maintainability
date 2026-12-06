import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
REPOS_DIR = ROOT / "repos"

PROC_DIR.mkdir(parents=True, exist_ok=True)
REPOS_DIR.mkdir(parents=True, exist_ok=True)

MAX_DIFF_FILES = 25
MAX_BLOB_BYTES = 512_000
CMD_TIMEOUT_SEC = 5
CHECKPOINT_EVERY = 15

CODE_EXTS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java",
    ".go", ".rs", ".cpp", ".c", ".cs", ".rb", ".php", ".kt", ".swift",
)


def log(msg: str) -> None:
    print(msg, flush=True)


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
        return False, (res.stderr or b"")[:200]
    except MemoryError:
        gc.collect()
        return False, b"MemoryError"
    except Exception as err:
        return False, str(err).encode("utf-8", errors="replace")[:200]


def get_changed_files(repo_dir: Path, sha: str) -> list[str]:
    # Try diff against parent commit sha^1 first, fallback to diff-tree
    ok, raw = run_git_bytes(["diff", "--name-only", f"{sha}^1", sha], cwd=repo_dir, timeout=8)
    if not ok or not raw:
        ok, raw = run_git_bytes(["diff-tree", "--no-commit-id", "--name-only", "-r", sha], cwd=repo_dir, timeout=8)
    if not ok or not raw:
        return []
    files = [
        line.strip()
        for line in raw.decode("utf-8", errors="replace").splitlines()
        if line.strip() and line.strip().lower().endswith(CODE_EXTS)
    ]
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for f in files:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return uniq[:MAX_DIFF_FILES]


def read_blob_text(repo_dir: Path, sha: str, rel_path: str) -> str | None:
    ok, raw = run_git_bytes(["show", f"{sha}:{rel_path}"], cwd=repo_dir, timeout=CMD_TIMEOUT_SEC)
    if not ok or not raw or len(raw) > MAX_BLOB_BYTES or b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def compute_diff_complexity(
    repo_dir: Path,
    commit_sha: object,
    cache: dict[tuple[str, str], tuple[float | None, float | None, int]],
    lizard_mod,
    cc_visit_fn,
) -> tuple[float | None, float | None, int]:
    if not commit_sha or pd.isna(commit_sha) or not (repo_dir / ".git").exists():
        return None, None, 0

    sha = str(commit_sha).strip()
    key = (repo_dir.name, sha)
    if key in cache:
        return cache[key]

    files = get_changed_files(repo_dir, sha)
    if not files:
        cache[key] = (None, None, 0)
        return None, None, 0

    radon_scores: list[float] = []
    lizard_ccns: list[float] = []
    files_analyzed = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i, rel_path in enumerate(files):
            text = read_blob_text(repo_dir, sha, rel_path)
            if not text:
                continue
            files_analyzed += 1
            ext = Path(rel_path).suffix.lower() or ".txt"
            temp_file = tmp_path / f"d_{i}{ext}"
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
    res = (avg_radon, avg_lizard, files_analyzed)
    cache[key] = res
    return res


def save_diff_checkpoint(df: pd.DataFrame) -> None:
    df["diff_delta_radon_cc"] = pd.to_numeric(df["ai_diff_radon_avg_cc"], errors="coerce") - pd.to_numeric(
        df["human_diff_radon_avg_cc"], errors="coerce"
    )
    df["diff_delta_lizard_ccn"] = pd.to_numeric(df["ai_diff_lizard_avg_ccn"], errors="coerce") - pd.to_numeric(
        df["human_diff_lizard_avg_ccn"], errors="coerce"
    )
    df.to_parquet(PROC_DIR / "pair_metrics_pr_diff.parquet", index=False)
    df.to_csv(PROC_DIR / "pair_metrics_pr_diff.csv", index=False)


def paired_stats(df: pd.DataFrame, col_ai: str, col_hu: str, label: str) -> dict:
    if col_ai not in df.columns or col_hu not in df.columns:
        return {"metric": label, "n": 0}
    sub = df[[col_ai, col_hu]].apply(pd.to_numeric, errors="coerce").dropna()
    if sub.empty:
        return {"metric": label, "n": 0}

    a = sub[col_ai].to_numpy(dtype=float)
    h = sub[col_hu].to_numpy(dtype=float)
    diff = a - h
    nonzero = diff[diff != 0]
    hl_diff = float(np.median(nonzero)) if len(nonzero) > 0 else 0.0

    p_val = None
    rank_r = None
    try:
        from scipy.stats import wilcoxon
        if len(nonzero) >= 5:
            _, p_raw = wilcoxon(a, h)
            p_val = round(float(p_raw), 6)
            n_nz = len(nonzero)
            max_w = n_nz * (n_nz + 1) / 2.0
            order = np.argsort(np.abs(nonzero))
            sorted_nz = nonzero[order]
            ranks = np.arange(1, n_nz + 1, dtype=float)
            pos_sum = float(np.sum(ranks[sorted_nz > 0]))
            neg_sum = max_w - pos_sum
            rank_r = round((pos_sum - neg_sum) / max_w, 4)
    except Exception:
        p_val = None
        rank_r = None

    return {
        "metric": label,
        "n": int(len(sub)),
        "n_nonzero_pairs": int(len(nonzero)),
        "ai_mean": round(float(np.mean(a)), 4),
        "ai_median": round(float(np.median(a)), 4),
        "human_mean": round(float(np.mean(h)), 4),
        "human_median": round(float(np.median(h)), 4),
        "diff_mean_ai_minus_human": round(float(np.mean(diff)), 4),
        "hodges_lehmann_nonzero_diff": round(hl_diff, 4),
        "rank_biserial_r": rank_r,
        "ai_gt_human": int(np.sum(diff > 0)),
        "ai_eq_human": int(np.sum(diff == 0)),
        "ai_lt_human": int(np.sum(diff < 0)),
        "wilcoxon_p": p_val,
    }


def main() -> None:
    log("Starting PR-modified files complexity extraction & report sync...")
    import lizard as _lz
    from radon.complexity import cc_visit as _cc

    base_path = PROC_DIR / "pair_metrics_full.parquet"
    if not base_path.exists():
        base_path = PROC_DIR / "pair_metrics.parquet"
    df = pd.read_parquet(base_path).copy()

    cols_init = {
        "ai_diff_radon_avg_cc": math.nan,
        "human_diff_radon_avg_cc": math.nan,
        "ai_diff_lizard_avg_ccn": math.nan,
        "human_diff_lizard_avg_ccn": math.nan,
        "ai_diff_files_count": 0,
        "human_diff_files_count": 0,
    }
    for c, default in cols_init.items():
        if c not in df.columns:
            df[c] = default

    ckpt_path = PROC_DIR / "pair_metrics_pr_diff.parquet"
    if ckpt_path.exists():
        prev = pd.read_parquet(ckpt_path)
        if len(prev) == len(df):
            for c in cols_init:
                if c in prev.columns:
                    df[c] = prev[c]

    cache: dict[tuple[str, str], tuple[float | None, float | None, int]] = {}
    total = len(df)
    for idx, row in df.iterrows():
        if not bool(row.get("clone_ok", False)):
            continue
        done_ai = pd.notna(row.get("ai_diff_lizard_avg_ccn")) or pd.notna(row.get("ai_diff_radon_avg_cc"))
        done_hu = pd.notna(row.get("human_diff_lizard_avg_ccn")) or pd.notna(row.get("human_diff_radon_avg_cc"))
        if done_ai and done_hu:
            continue

        repo_dir = REPOS_DIR / str(row.get("repo_full_name", "")).replace("/", "__")
        r_ai, l_ai, cnt_ai = compute_diff_complexity(
            repo_dir, row.get("ai_commit_before_merge"), cache, _lz, _cc
        )
        r_hu, l_hu, cnt_hu = compute_diff_complexity(
            repo_dir, row.get("human_commit_before_merge"), cache, _lz, _cc
        )

        df.at[idx, "ai_diff_radon_avg_cc"] = r_ai if r_ai is not None else math.nan
        df.at[idx, "human_diff_radon_avg_cc"] = r_hu if r_hu is not None else math.nan
        df.at[idx, "ai_diff_lizard_avg_ccn"] = l_ai if l_ai is not None else math.nan
        df.at[idx, "human_diff_lizard_avg_ccn"] = l_hu if l_hu is not None else math.nan
        df.at[idx, "ai_diff_files_count"] = int(cnt_ai)
        df.at[idx, "human_diff_files_count"] = int(cnt_hu)

        step_num = idx + 1
        if step_num % CHECKPOINT_EVERY == 0 or step_num == total:
            save_diff_checkpoint(df)
            gc.collect()
            log(
                f"[PR-Diff Complexity] {step_num}/{total} | "
                f"diff_lizard_ai={int(df['ai_diff_lizard_avg_ccn'].notna().sum())} | "
                f"diff_radon_ai={int(df['ai_diff_radon_avg_cc'].notna().sum())} | checkpoint saved"
            )

    save_diff_checkpoint(df)

    # Merge with final_study_dataset if present
    final_path = PROC_DIR / "final_study_dataset.parquet"
    if final_path.exists():
        final_df = pd.read_parquet(final_path).copy()
    else:
        final_df = df.copy()

    merge_cols = ["pair_id"] + [c for c in cols_init if c != "pair_id"] + ["diff_delta_radon_cc", "diff_delta_lizard_ccn"]
    if "pair_id" in final_df.columns and "pair_id" in df.columns:
        drop_existing = [c for c in merge_cols if c != "pair_id" and c in final_df.columns]
        final_df = final_df.drop(columns=drop_existing).merge(df[merge_cols], on="pair_id", how="left")
    else:
        for c in merge_cols:
            if c != "pair_id":
                final_df[c] = df[c]

    final_df.to_parquet(PROC_DIR / "final_study_dataset.parquet", index=False)
    final_df.to_csv(PROC_DIR / "final_study_dataset.csv", index=False)

    active_df = final_df[
        (pd.to_numeric(final_df.get("ai_substantive_comments", 0), errors="coerce").fillna(0)
         + pd.to_numeric(final_df.get("human_substantive_comments", 0), errors="coerce").fillna(0)) > 0
    ].copy()

    stats_list = [
        paired_stats(final_df, "ai_repo_commits_180d", "human_repo_commits_180d", "180-Day Repo Commits"),
        paired_stats(final_df, "ai_radon_avg_cc", "human_radon_avg_cc", "Snapshot Radon Avg CC"),
        paired_stats(final_df, "ai_lizard_avg_ccn", "human_lizard_avg_ccn", "Snapshot Lizard Avg CCN"),
        paired_stats(final_df, "ai_diff_radon_avg_cc", "human_diff_radon_avg_cc", "PR-Changed Files Radon Avg CC"),
        paired_stats(final_df, "ai_diff_lizard_avg_ccn", "human_diff_lizard_avg_ccn", "PR-Changed Files Lizard Avg CCN"),
        paired_stats(final_df, "ai_substantive_comments", "human_substantive_comments", "Substantive Comments (All 400)"),
        paired_stats(active_df, "ai_substantive_comments", "human_substantive_comments", "Substantive Comments (Active Pairs)"),
    ]

    summary_path = PROC_DIR / "study_summary.json"
    comment_summary = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            old_sum = json.load(f)
            comment_summary = old_sum.get("review_comments", {})

    summary_payload = {
        "total_pairs": int(len(final_df)),
        "cloned_pairs": int(final_df["clone_ok"].sum()) if "clone_ok" in final_df.columns else 0,
        "paired_comparisons": stats_list,
        "review_comments": comment_summary,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    lines = [
        "# AI vs. Human PR Maintainability Study Summary (Complete & Synced)",
        "",
        f"- **Total Matched Pairs:** {summary_payload['total_pairs']}",
        f"- **Cloned Pairs (`clone_ok`):** {summary_payload['cloned_pairs']}",
        "",
        "## Paired Quantitative Comparisons & Effect Sizes",
        "",
        "| Metric | N (Non-zero) | AI Mean / Median | Human Mean / Median | AI - Human Mean | HL Diff | Rank-Biserial r | AI > / == / < Human | Wilcoxon p |",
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

    if comment_summary:
        lines.extend([
            "",
            "## Substantive Review Comments",
            "",
            f"- **Unique Substantive Comments Filtered:** {comment_summary.get('unique_substantive_comments_filtered', 0)}",
            f"- **Linked Substantive Comments:** {comment_summary.get('linked_substantive_comments', 0)} "
            f"(AI: {comment_summary.get('ai_linked_comments', 0)}, Human: {comment_summary.get('human_linked_comments', 0)})",
        ])

    with open(PROC_DIR / "study_summary_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log("[ALL DONE] PR-diff complexity + final dataset + summary report synced.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("[ERROR] Failed during PR-diff complexity & sync:")
        traceback.print_exc()
        sys.exit(1)