import gc
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import lizard
from radon.complexity import cc_visit

ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "data" / "processed"
REPOS_DIR = ROOT / "repos"

MAX_DIFF_FILES = 25
MAX_BLOB_BYTES = 512_000
CMD_TIMEOUT_SEC = 8
SEED = 42
N_BOOT = 5000

CODE_EXTS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java",
    ".go", ".rs", ".cpp", ".c", ".cs", ".rb", ".php", ".kt", ".swift",
)


def git_env() -> dict[str, str]:
    env = dict(**__import__("os").environ)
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
        return (res.returncode == 0), out
    except MemoryError:
        gc.collect()
        return False, b""
    except Exception:
        return False, b""


def find_repo_dir(repo_full_name: str) -> Path | None:
    candidates = [
        REPOS_DIR / repo_full_name.replace("/", "__"),
        REPOS_DIR / repo_full_name.replace("/", "_"),
        REPOS_DIR / repo_full_name,
    ]
    for c in candidates:
        if (c / ".git").exists():
            return c
    target = repo_full_name.replace("/", "__").lower()
    target2 = repo_full_name.replace("/", "_").lower()
    if REPOS_DIR.exists():
        for d in REPOS_DIR.iterdir():
            if d.is_dir() and d.name.lower() in (target, target2) and (d / ".git").exists():
                return d
    return None


def resolve_pr_commit(repo_dir: Path, pr_number, merged_at_str, fallback_sha) -> tuple[str | None, str]:
    """
    Resolve the actual commit representing the merged PR:
    1) Check git log around merged_at (+/- 3 days) for (#<pr_number>) or Merge pull request #<pr_number>.
    2) Otherwise check commit whose committer timestamp is closest to merged_at within +/- 120s.
    3) Fallback to commit_before_merge (exact same SHA used in existing pipeline).
    """
    dt = pd.to_datetime(merged_at_str, utc=True, errors="coerce")
    if pd.notna(dt) and pd.notna(pr_number):
        pr_num = int(pr_number)
        after = (dt - pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        before = (dt + pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        ok, raw = run_git_bytes(
            ["log", "--first-parent", f"--after={after}", f"--before={before}", "--format=%H|%ct|%s"],
            cwd=repo_dir,
            timeout=10,
        )
        if ok and raw:
            lines = raw.decode("utf-8", errors="replace").splitlines()
            target_ts = int(dt.timestamp())
            pat1 = f"(#{pr_num})"
            pat2 = f"pull request #{pr_num}"
            pat3 = f"#{pr_num}"
            # Priority 1: explicit PR reference in subject
            for line in lines:
                parts = line.split("|", 2)
                if len(parts) < 3:
                    continue
                sha, _, subj = parts
                if pat1 in subj or pat2 in subj.lower():
                    return sha.strip(), "pr_ref_match"
            # Priority 2: closest commit within +/- 120 seconds of merged_at
            best_sha, best_diff = None, 10**9
            for line in lines:
                parts = line.split("|", 2)
                if len(parts) < 3:
                    continue
                sha, ts_s, subj = parts
                try:
                    diff = abs(int(ts_s) - target_ts)
                except ValueError:
                    continue
                if diff <= 120 and diff < best_diff:
                    best_diff = diff
                    best_sha = sha.strip()
            if best_sha:
                return best_sha, "timestamp_match"
            # Priority 3: looser #PR match in subject
            for line in lines:
                parts = line.split("|", 2)
                if len(parts) < 3:
                    continue
                sha, _, subj = parts
                if pat3 in subj:
                    return sha.strip(), "loose_pr_ref"

    if fallback_sha and pd.notna(fallback_sha):
        return str(fallback_sha).strip(), "fallback_commit_before_merge"
    return None, "missing"


def get_modified_code_files(repo_dir: Path, sha: str) -> tuple[list[tuple[str, str]], int, int]:
    """
    Returns (modified_pairs[(old_path, new_path)], n_added_code, n_deleted_code)
    using git diff --name-status -M <sha>^1 <sha>.
    """
    ok, raw = run_git_bytes(["diff", "--name-status", "-M", f"{sha}^1", sha], cwd=repo_dir, timeout=10)
    if not ok or not raw:
        return [], 0, 0

    mod_pairs: list[tuple[str, str]] = []
    n_added = 0
    n_deleted = 0
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        status = parts[0]
        if status.startswith("M") and len(parts) >= 2:
            path = parts[1].strip()
            if path.lower().endswith(CODE_EXTS):
                mod_pairs.append((path, path))
        elif status.startswith("R") and len(parts) >= 3:
            old_p, new_p = parts[1].strip(), parts[2].strip()
            if new_p.lower().endswith(CODE_EXTS) and old_p.lower().endswith(CODE_EXTS):
                mod_pairs.append((old_p, new_p))
        elif status.startswith("A") and len(parts) >= 2:
            if parts[1].strip().lower().endswith(CODE_EXTS):
                n_added += 1
        elif status.startswith("D") and len(parts) >= 2:
            if parts[1].strip().lower().endswith(CODE_EXTS):
                n_deleted += 1

    return mod_pairs[:MAX_DIFF_FILES], n_added, n_deleted


def read_blob_text(repo_dir: Path, rev: str, rel_path: str) -> str | None:
    ok, raw = run_git_bytes(["show", f"{rev}:{rel_path}"], cwd=repo_dir, timeout=CMD_TIMEOUT_SEC)
    if not ok or not raw or len(raw) > MAX_BLOB_BYTES or b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def analyze_blob(text: str, ext: str, tmp_path: Path, tag: str) -> tuple[list[float], list[float]]:
    liz_vals: list[float] = []
    rad_vals: list[float] = []
    temp_file = tmp_path / f"{tag}{ext}"
    temp_file.write_text(text, encoding="utf-8", errors="replace")
    try:
        analysis = lizard.analyze_file(str(temp_file))
        for fn in analysis.function_list:
            ccn = getattr(fn, "cyclomatic_complexity", None)
            if ccn is not None:
                liz_vals.append(float(ccn))
    except Exception:
        pass

    if ext == ".py":
        try:
            for block in cc_visit(text):
                rad_vals.append(float(block.complexity))
        except Exception:
            pass
    return liz_vals, rad_vals


def compute_before_after_cc(repo_dir: Path, sha: str, cache: dict) -> dict:
    key = (repo_dir.name, sha)
    if key in cache:
        return cache[key]

    mod_pairs, n_added, n_deleted = get_modified_code_files(repo_dir, sha)
    out = {
        "mod_files": 0,
        "added_files": n_added,
        "deleted_files": n_deleted,
        "liz_before": np.nan,
        "liz_after": np.nan,
        "liz_delta": np.nan,
        "liz_log_delta": np.nan,
        "rad_before": np.nan,
        "rad_after": np.nan,
        "rad_delta": np.nan,
        "rad_log_delta": np.nan,
    }
    if not mod_pairs:
        cache[key] = out
        return out

    liz_b_all, liz_a_all = [], []
    rad_b_all, rad_a_all = [], []
    mod_ok = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i, (old_p, new_p) in enumerate(mod_pairs):
            txt_before = read_blob_text(repo_dir, f"{sha}^1", old_p)
            txt_after = read_blob_text(repo_dir, sha, new_p)
            if not txt_before or not txt_after:
                continue
            mod_ok += 1
            ext = Path(new_p).suffix.lower() or ".txt"
            lb, rb = analyze_blob(txt_before, ext, tmp_path, f"b_{i}")
            la, ra = analyze_blob(txt_after, ext, tmp_path, f"a_{i}")
            # Keep only files with parseable functions on BOTH sides so before/after are aligned
            if lb and la:
                liz_b_all.extend(lb)
                liz_a_all.extend(la)
            if rb and ra:
                rad_b_all.extend(rb)
                rad_a_all.extend(ra)

    out["mod_files"] = mod_ok
    if liz_b_all and liz_a_all:
        mb, ma = float(np.mean(liz_b_all)), float(np.mean(liz_a_all))
        out["liz_before"] = mb
        out["liz_after"] = ma
        out["liz_delta"] = ma - mb
        out["liz_log_delta"] = float(np.log1p(ma) - np.log1p(mb))
    if rad_b_all and rad_a_all:
        mb, ma = float(np.mean(rad_b_all)), float(np.mean(rad_a_all))
        out["rad_before"] = mb
        out["rad_after"] = ma
        out["rad_delta"] = ma - mb
        out["rad_log_delta"] = float(np.log1p(ma) - np.log1p(mb))

    cache[key] = out
    return out


def cluster_bootstrap_ci(sub: pd.DataFrame, y_col: str, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    repos = sub["repo_full_name"].unique()
    grouped = {r: sub.loc[sub["repo_full_name"] == r, y_col].to_numpy() for r in repos}
    n_r = len(repos)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen = rng.choice(repos, size=n_r, replace=True)
        vals = np.concatenate([grouped[r] for r in chosen])
        means[b] = np.mean(vals)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyze_outcome(df: pd.DataFrame, label: str, ai_col: str, hu_col: str, ai_log_col: str, hu_log_col: str) -> dict:
    sub = df[["repo_full_name", ai_col, hu_col, ai_log_col, hu_log_col, "date_gap_days", "date_gap_months", "log_size_diff"]].dropna().copy()
    sub["diff"] = sub[ai_col] - sub[hu_col]
    sub["log_diff"] = sub[ai_log_col] - sub[hu_log_col]

    d = sub["diff"].to_numpy(dtype=float)
    nz = d[d != 0]
    w_stat, w_p = stats.wilcoxon(nz, alternative="two-sided") if len(nz) > 0 else (np.nan, np.nan)
    n_nz = len(nz)
    # Rank-biserial r from Wilcoxon signed-rank
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    r_rb = (w_pos - w_neg) / (w_pos + w_neg) if (w_pos + w_neg) > 0 else 0.0

    # Repo-level mean aggregation
    repo_means = sub.groupby("repo_full_name")["diff"].mean().to_numpy()
    repo_nz = repo_means[repo_means != 0]
    repo_p = float(stats.wilcoxon(repo_nz).pvalue) if len(repo_nz) > 0 else np.nan

    # One random pair per repo
    one_per_repo = sub.groupby("repo_full_name", group_keys=False).sample(n=1, random_state=SEED)
    one_d = one_per_repo["diff"].to_numpy()
    one_nz = one_d[one_d != 0]
    one_p = float(stats.wilcoxon(one_nz).pvalue) if len(one_nz) > 0 else np.nan

    # Cluster bootstrap on log-scale delta difference
    ci_lo, ci_hi = cluster_bootstrap_ci(sub, "log_diff")

    # Unadjusted GEE on log_diff
    X0 = np.ones((len(sub), 1))
    gee0 = sm.GEE(sub["log_diff"], X0, groups=sub["repo_full_name"],
                  family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable()).fit()

    # MixedLM on log_diff
    try:
        mlm = smf.mixedlm("log_diff ~ 1", sub, groups=sub["repo_full_name"]).fit(reml=True)
        mlm_b, mlm_p = float(mlm.params["Intercept"]), float(mlm.pvalues["Intercept"])
    except Exception:
        mlm_b, mlm_p = np.nan, np.nan

    # Timing- & size-adjusted GEE on log_diff
    X_adj = sm.add_constant(sub[["date_gap_months", "log_size_diff"]])
    gee_adj = sm.GEE(sub["log_diff"], X_adj, groups=sub["repo_full_name"],
                     family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    adj_ci = gee_adj.conf_int().loc["const"]

    # Timing correlation (Spearman)
    rho, rho_p = stats.spearmanr(sub["diff"], sub["date_gap_days"])

    return {
        "Measure": label,
        "n": len(sub),
        "NZ": n_nz,
        "Repos": int(sub["repo_full_name"].nunique()),
        "AI_mean": round(float(sub[ai_col].mean()), 4),
        "AI_med": round(float(sub[ai_col].median()), 4),
        "Hu_mean": round(float(sub[hu_col].mean()), 4),
        "Hu_med": round(float(sub[hu_col].median()), 4),
        "Mean_diff": round(float(np.mean(d)), 4),
        "Med_NZ_diff": round(float(np.median(nz)), 4) if n_nz else np.nan,
        "r": round(float(r_rb), 4),
        "AI_gt_Hu": int(np.sum(d > 0)),
        "Equal": int(np.sum(d == 0)),
        "AI_lt_Hu": int(np.sum(d < 0)),
        "Wilcoxon_p": round(float(w_p), 6),
        "Repo_lvl_p": round(repo_p, 4),
        "One_pair_p": round(one_p, 4),
        "Boot_CI": [round(ci_lo, 4), round(ci_hi, 4)],
        "GEE_b": round(float(gee0.params.iloc[0]), 4),
        "GEE_p": round(float(gee0.pvalues.iloc[0]), 4),
        "MixedLM_b": round(mlm_b, 4),
        "MixedLM_p": round(mlm_p, 4),
        "AdjGEE_b": round(float(gee_adj.params["const"]), 4),
        "AdjGEE_CI": [round(float(adj_ci[0]), 4), round(float(adj_ci[1]), 4)],
        "AdjGEE_p": round(float(gee_adj.pvalues["const"]), 4),
        "Spearman_rho": round(float(rho), 4),
        "Spearman_p": round(float(rho_p), 4),
    }


def main():
    df = pd.read_csv(PROC_DIR / "final_study_dataset.csv")
    ai_dt = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
    hu_dt = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
    df["date_gap_days"] = (ai_dt - hu_dt).dt.total_seconds() / 86400.0
    df["date_gap_months"] = df["date_gap_days"] / 30.0
    df["log_size_diff"] = (
        np.log1p(pd.to_numeric(df["ai_diff_files_count"], errors="coerce"))
        - np.log1p(pd.to_numeric(df["human_diff_files_count"], errors="coerce"))
    )

    cache = {}
    res_counts = {"ai": {}, "human": {}}
    new_cols = {k: [] for k in [
        "ai_resolved_sha", "ai_sha_source", "hu_resolved_sha", "hu_sha_source",
        "ai_mod_files", "hu_mod_files",
        "ai_delta_lizard_ccn", "hu_delta_lizard_ccn",
        "ai_log_delta_lizard_ccn", "hu_log_delta_lizard_ccn",
        "ai_delta_radon_cc", "hu_delta_radon_cc",
        "ai_log_delta_radon_cc", "hu_log_delta_radon_cc",
    ]}

    print(f"Computing PR-level before/after Delta-CC for {len(df)} pairs...")
    for idx, row in df.iterrows():
        repo_dir = find_repo_dir(str(row["repo_full_name"]))
        if repo_dir is None:
            for k in new_cols:
                new_cols[k].append(np.nan)
            continue

        ai_sha, ai_src = resolve_pr_commit(repo_dir, row["ai_pr_number"], row["ai_merged_at"], row["ai_commit_before_merge"])
        hu_sha, hu_src = resolve_pr_commit(repo_dir, row["human_pr_number"], row["human_merged_at"], row["human_commit_before_merge"])
        res_counts["ai"][ai_src] = res_counts["ai"].get(ai_src, 0) + 1
        res_counts["human"][hu_src] = res_counts["human"].get(hu_src, 0) + 1

        ai_m = compute_before_after_cc(repo_dir, ai_sha, cache) if ai_sha else {}
        hu_m = compute_before_after_cc(repo_dir, hu_sha, cache) if hu_sha else {}

        new_cols["ai_resolved_sha"].append(ai_sha)
        new_cols["ai_sha_source"].append(ai_src)
        new_cols["hu_resolved_sha"].append(hu_sha)
        new_cols["hu_sha_source"].append(hu_src)
        new_cols["ai_mod_files"].append(ai_m.get("mod_files", 0))
        new_cols["hu_mod_files"].append(hu_m.get("mod_files", 0))
        new_cols["ai_delta_lizard_ccn"].append(ai_m.get("liz_delta", np.nan))
        new_cols["hu_delta_lizard_ccn"].append(hu_m.get("liz_delta", np.nan))
        new_cols["ai_log_delta_lizard_ccn"].append(ai_m.get("liz_log_delta", np.nan))
        new_cols["hu_log_delta_lizard_ccn"].append(hu_m.get("liz_log_delta", np.nan))
        new_cols["ai_delta_radon_cc"].append(ai_m.get("rad_delta", np.nan))
        new_cols["hu_delta_radon_cc"].append(hu_m.get("rad_delta", np.nan))
        new_cols["ai_log_delta_radon_cc"].append(ai_m.get("rad_log_delta", np.nan))
        new_cols["hu_log_delta_radon_cc"].append(hu_m.get("rad_log_delta", np.nan))

        if (idx + 1) % 50 == 0 or (idx + 1) == len(df):
            print(f"  Processed {idx + 1}/{len(df)} pairs...")

    for k, v in new_cols.items():
        df[k] = v

    out_csv = PROC_DIR / "final_study_dataset_with_delta_cc.csv"
    df.to_csv(out_csv, index=False)

    print("\n=== COMMIT RESOLUTION AUDIT ===")
    print("AI SHA sources:", res_counts["ai"])
    print("Human SHA sources:", res_counts["human"])

    # Primary PR-level Outcome Family (m = 2, EXCLUDING commits and snapshots per Point 1!)
    results = [
        analyze_outcome(df, "PR-level Delta-CC (Lizard CCN)",
                        "ai_delta_lizard_ccn", "hu_delta_lizard_ccn",
                        "ai_log_delta_lizard_ccn", "hu_log_delta_lizard_ccn"),
        analyze_outcome(df, "PR-level Delta-CC (Radon CC)",
                        "ai_delta_radon_cc", "hu_delta_radon_cc",
                        "ai_log_delta_radon_cc", "hu_log_delta_radon_cc"),
    ]

    # Holm correction over ONLY the 2 primary PR-level outcomes (m = 2)
    raw_ps = [r["Wilcoxon_p"] for r in results]
    adj_ps = [r["AdjGEE_p"] for r in results]
    holm_w = multipletests(raw_ps, method="holm")[1]
    holm_adj = multipletests(adj_ps, method="holm")[1]
    for r, hw, ha in zip(results, holm_w, holm_adj):
        r["Holm_Wilcoxon_p_m2"] = round(float(hw), 4)
        r["Holm_AdjGEE_p_m2"] = round(float(ha), 4)

    out_json = PROC_DIR / "delta_cc_summary.json"
    out_json.write_text(json.dumps({"sha_audit": res_counts, "primary_outcomes": results}, indent=2), encoding="utf-8")

    print("\n=== PRIMARY PR-LEVEL DELTA-CC RESULTS (HOLM m=2; COMMITS & SNAPSHOTS EXCLUDED) ===")
    print(json.dumps(results, indent=2))
    print(f"\nSaved dataset -> {out_csv}")
    print(f"Saved summary -> {out_json}")


if __name__ == "__main__":
    main()