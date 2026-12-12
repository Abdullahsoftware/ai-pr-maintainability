import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
REPOS_DIR = ROOT / "repos"
SCRIPTS_DIR = ROOT / "scripts"
SEED = 42
N_BOOT = 5000

CODE_EXTS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java",
    ".go", ".rs", ".cpp", ".c", ".cs", ".rb", ".php", ".kt", ".swift",
)


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    for cand in candidates:
        for c in df.columns:
            if cand.lower() in c.lower():
                return c
    return None


def find_repo_dir(repo_full_name: str) -> Path | None:
    for name in [repo_full_name.replace("/", "__"), repo_full_name.replace("/", "_"), repo_full_name]:
        p = REPOS_DIR / name
        if (p / ".git").exists():
            return p
    return None


def run_git(args: list[str], cwd: Path, timeout: int = 8) -> tuple[bool, str]:
    try:
        r = subprocess.run(
            ["git", "-c", "credential.interactive=never", *args],
            cwd=str(cwd), capture_output=True, text=True, errors="replace", timeout=timeout,
        )
        return r.returncode == 0, r.stdout.strip()
    except Exception:
        return False, ""


def cluster_boot_mean_ci(sub: pd.DataFrame, col: str, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    repos = sub["repo_full_name"].unique()
    grp = {r: sub.loc[sub["repo_full_name"] == r, col].to_numpy(dtype=float) for r in repos}
    means = np.empty(N_BOOT, dtype=float)
    for b in range(N_BOOT):
        ch = rng.choice(repos, size=len(repos), replace=True)
        means[b] = np.mean(np.concatenate([grp[r] for r in ch]))
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def hodges_lehmann_ci(vals: np.ndarray, n_boot: int = N_BOOT) -> dict:
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    # Walsh averages (pairwise averages including i==j)
    n = len(x)
    idx_i, idx_j = np.triu_indices(n)
    hl = float(np.median(0.5 * (x[idx_i] + x[idx_j])))
    rng = np.random.default_rng(SEED)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s = rng.choice(x, size=n, replace=True)
        boots[b] = np.median(0.5 * (s[idx_i] + s[idx_j]))
    return {
        "HL_median_CCN": round(hl, 4),
        "HL_95CI_CCN": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "HL_90CI_CCN": [round(float(np.percentile(boots, 5.0)), 4), round(float(np.percentile(boots, 95.0)), 4)],
    }


def raw_ccn_and_tost(df: pd.DataFrame, label: str, ai_col: str, hu_col: str) -> dict:
    sub = df[["repo_full_name", ai_col, hu_col, "date_gap_months", "log_size_diff"]].dropna().copy()
    sub["diff"] = sub[ai_col] - sub[hu_col]
    d = sub["diff"].to_numpy(dtype=float)

    # Unadjusted cluster-robust GEE in NATIVE CCN units
    X0 = np.ones((len(sub), 1))
    gee0 = sm.GEE(sub["diff"], X0, groups=sub["repo_full_name"],
                  family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    est0 = float(gee0.params.iloc[0])
    se0 = float(gee0.bse.iloc[0])
    ci95_0 = [round(est0 - 1.96 * se0, 4), round(est0 + 1.96 * se0, 4)]
    ci90_0 = [round(est0 - 1.64485 * se0, 4), round(est0 + 1.64485 * se0, 4)]

    # Adjusted GEE in NATIVE CCN units
    Xa = sm.add_constant(sub[["date_gap_months", "log_size_diff"]])
    geea = sm.GEE(sub["diff"], Xa, groups=sub["repo_full_name"],
                  family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    esta = float(geea.params["const"])
    sea = float(geea.bse["const"])
    ci95_a = [round(esta - 1.96 * sea, 4), round(esta + 1.96 * sea, 4)]
    ci90_a = [round(esta - 1.64485 * sea, 4), round(esta + 1.64485 * sea, 4)]

    # Cluster bootstrap in native CCN
    b95 = cluster_boot_mean_ci(sub, "diff", alpha=0.05)
    b90 = cluster_boot_mean_ci(sub, "diff", alpha=0.10)

    # TOST on cluster-robust GEE (normal approx) for margins +/-0.25, +/-0.50, +/-1.00 CCN
    tost = {}
    for m in [0.25, 0.50, 1.00]:
        z_lo = (est0 - (-m)) / se0
        z_hi = (m - est0) / se0
        p_tost_0 = float(max(1 - stats.norm.cdf(z_lo), 1 - stats.norm.cdf(z_hi)))
        za_lo = (esta - (-m)) / sea
        za_hi = (m - esta) / sea
        p_tost_a = float(max(1 - stats.norm.cdf(za_lo), 1 - stats.norm.cdf(za_hi)))
        tost[f"margin_pm_{m}"] = {
            "GEE_TOST_p": round(p_tost_0, 5),
            "AdjGEE_TOST_p": round(p_tost_a, 5),
            "Equiv_unadj_at_0.05": p_tost_0 < 0.05,
            "Equiv_adj_at_0.05": p_tost_a < 0.05,
        }

    hl = hodges_lehmann_ci(d)
    return {
        "Measure": label,
        "n": len(sub),
        "Repos": int(sub["repo_full_name"].nunique()),
        "Mean_diff_CCN": round(float(np.mean(d)), 4),
        "SD_diff_CCN": round(float(np.std(d, ddof=1)), 4),
        **hl,
        "Boot_95CI_CCN": [round(b95[0], 4), round(b95[1], 4)],
        "Boot_90CI_CCN": [round(b90[0], 4), round(b90[1], 4)],
        "GEE_est_CCN": round(est0, 4),
        "GEE_SE_CCN": round(se0, 4),
        "GEE_95CI_CCN": ci95_0,
        "GEE_90CI_CCN": ci90_0,
        "AdjGEE_est_CCN": round(esta, 4),
        "AdjGEE_SE_CCN": round(sea, 4),
        "AdjGEE_95CI_CCN": ci95_a,
        "AdjGEE_90CI_CCN": ci90_a,
        "TOST": tost,
    }


def classify_side_attrition(repo_dir: Path | None, sha: str | None, sha_src: str, delta_val, is_python: bool = False) -> str:
    if pd.notna(delta_val):
        return "valid"
    if repo_dir is None or not sha or sha_src not in ("pr_ref_match", "timestamp_match"):
        return "unresolved_or_fallback_sha"
    ok, out = run_git(["diff", "--name-status", "-M", f"{sha}^1", sha], repo_dir)
    if not ok or not out:
        return "empty_or_root_diff"
    mod_code, add_del_code, non_code = 0, 0, 0
    exts = (".py",) if is_python else CODE_EXTS
    for line in out.splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        st = parts[0]
        p = parts[-1].lower()
        if p.endswith(exts):
            if st.startswith(("M", "R")):
                mod_code += 1
            else:
                add_del_code += 1
        else:
            non_code += 1
    if mod_code == 0 and add_del_code == 0:
        return "no_python_files" if is_python else "docs_config_or_unsupported_lang_only"
    if mod_code == 0 and add_del_code > 0:
        return "added_or_deleted_code_only_no_before_after"
    return "modified_code_no_parseable_functions_or_too_large"


def main():
    df = pd.read_csv(PROC_DIR / "final_study_dataset_with_delta_cc.csv")
    print("Dataset columns:", list(df.columns))

    ai_dt = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
    hu_dt = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
    df["date_gap_days"] = (ai_dt - hu_dt).dt.total_seconds() / 86400.0
    df["date_gap_months"] = df["date_gap_days"] / 30.0
    df["log_size_diff"] = (
        np.log1p(pd.to_numeric(df["ai_diff_files_count"], errors="coerce"))
        - np.log1p(pd.to_numeric(df["human_diff_files_count"], errors="coerce"))
    )

    report = {}

    # =========================================================================
    # POINT 3: ATTRITION & ASYMMETRY (McNemar)
    # =========================================================================
    print("\n--- POINT 3: ATTRITION & ASYMMETRY ---")
    ai_liz_col = find_col(df, ["ai_diff_lizard_avg_ccn", "ai_changed_lizard", "ai_pr_lizard"])
    hu_liz_col = find_col(df, ["human_diff_lizard_avg_ccn", "human_changed_lizard", "human_pr_lizard"])
    ai_rad_col = find_col(df, ["ai_diff_radon_avg_cc", "ai_changed_radon", "ai_pr_radon"])
    hu_rad_col = find_col(df, ["human_diff_radon_avg_cc", "human_changed_radon", "human_pr_radon"])

    p3 = {}
    for metric_name, a_col, h_col in [
        ("Changed_File_Level_Lizard", ai_liz_col, hu_liz_col),
        ("Changed_File_Level_Radon", ai_rad_col, hu_rad_col),
        ("Full_DeltaCC_Lizard", "ai_delta_lizard_ccn", "hu_delta_lizard_ccn"),
        ("Full_DeltaCC_Radon", "ai_delta_radon_cc", "hu_delta_radon_cc"),
    ]:
        if a_col and h_col and a_col in df.columns and h_col in df.columns:
            a_ok = df[a_col].notna()
            h_ok = df[h_col].notna()
            both = int((a_ok & h_ok).sum())
            ai_only = int((a_ok & ~h_ok).sum())
            hu_only = int((~a_ok & h_ok).sum())
            neither = int((~a_ok & ~h_ok).sum())
            # Exact binomial McNemar test on discordant pairs
            mcnemar_p = float(stats.binomtest(min(ai_only, hu_only), ai_only + hu_only, 0.5).pvalue) if (ai_only + hu_only) > 0 else 1.0
            p3[metric_name] = {
                "both_valid": both, "ai_only_valid": ai_only,
                "human_only_valid": hu_only, "neither_valid": neither,
                "mcnemar_exact_p": round(mcnemar_p, 4),
            }

    # Exact per-side reasons for Strict Delta-CC (Lizard & Radon)
    ai_reasons_liz, hu_reasons_liz = {}, {}
    ai_reasons_rad, hu_reasons_rad = {}, {}
    for _, row in df.iterrows():
        rdir = find_repo_dir(str(row["repo_full_name"]))
        ra_l = classify_side_attrition(rdir, row.get("ai_resolved_sha"), str(row.get("ai_sha_source")), row.get("ai_delta_lizard_ccn"), False)
        rh_l = classify_side_attrition(rdir, row.get("hu_resolved_sha"), str(row.get("hu_sha_source")), row.get("hu_delta_lizard_ccn"), False)
        ra_r = classify_side_attrition(rdir, row.get("ai_resolved_sha"), str(row.get("ai_sha_source")), row.get("ai_delta_radon_cc"), True)
        rh_r = classify_side_attrition(rdir, row.get("hu_resolved_sha"), str(row.get("hu_sha_source")), row.get("hu_delta_radon_cc"), True)
        ai_reasons_liz[ra_l] = ai_reasons_liz.get(ra_l, 0) + 1
        hu_reasons_liz[rh_l] = hu_reasons_liz.get(rh_l, 0) + 1
        ai_reasons_rad[ra_r] = ai_reasons_rad.get(ra_r, 0) + 1
        hu_reasons_rad[rh_r] = hu_reasons_rad.get(rh_r, 0) + 1

    # McNemar on strict verified Delta-CC
    ok_src = {"pr_ref_match", "timestamp_match"}
    s_a_l = df["ai_sha_source"].isin(ok_src) & df["ai_delta_lizard_ccn"].notna()
    s_h_l = df["hu_sha_source"].isin(ok_src) & df["hu_delta_lizard_ccn"].notna()
    b_l, ao_l, ho_l, ne_l = int((s_a_l & s_h_l).sum()), int((s_a_l & ~s_h_l).sum()), int((~s_a_l & s_h_l).sum()), int((~s_a_l & ~s_h_l).sum())
    p3["Strict_DeltaCC_Lizard"] = {
        "both_valid": b_l, "ai_only_valid": ao_l, "human_only_valid": ho_l, "neither_valid": ne_l,
        "mcnemar_exact_p": round(float(stats.binomtest(min(ao_l, ho_l), ao_l + ho_l, 0.5).pvalue), 4),
        "ai_side_reasons": ai_reasons_liz, "human_side_reasons": hu_reasons_liz,
    }
    s_a_r = df["ai_sha_source"].isin(ok_src) & df["ai_delta_radon_cc"].notna()
    s_h_r = df["hu_sha_source"].isin(ok_src) & df["hu_delta_radon_cc"].notna()
    b_r, ao_r, ho_r, ne_r = int((s_a_r & s_h_r).sum()), int((s_a_r & ~s_h_r).sum()), int((~s_a_r & s_h_r).sum()), int((~s_a_r & ~s_h_r).sum())
    p3["Strict_DeltaCC_Radon"] = {
        "both_valid": b_r, "ai_only_valid": ao_r, "human_only_valid": ho_r, "neither_valid": ne_r,
        "mcnemar_exact_p": round(float(stats.binomtest(min(ao_r, ho_r), ao_r + ho_r, 0.5).pvalue), 4),
        "ai_side_reasons": ai_reasons_rad, "human_side_reasons": hu_reasons_rad,
    }
    report["point3_attrition"] = p3
    print(json.dumps(p3, indent=2))

    # =========================================================================
    # POINT 4: AGENT-WISE STRATIFIED ANALYSIS + LEAVE-CODEX-OUT
    # =========================================================================
    print("\n--- POINT 4: AGENT-WISE ANALYSIS & LEAVE-CODEX-OUT ---")
    agent_col = find_col(df, ["ai_agent", "agent", "agent_name"])
    strict_df = df[df["ai_sha_source"].isin(ok_src) & df["hu_sha_source"].isin(ok_src)].copy()
    p4 = {"agent_col": agent_col, "by_agent_strict_lizard_delta": [], "leave_codex_out": {}}
    if agent_col:
        sub_l = strict_df.dropna(subset=["ai_delta_lizard_ccn", "hu_delta_lizard_ccn"]).copy()
        sub_l["diff"] = sub_l["ai_delta_lizard_ccn"] - sub_l["hu_delta_lizard_ccn"]
        groups_kw = []
        for ag, g in df.groupby(agent_col):
            gl = sub_l[sub_l[agent_col] == ag]
            d = gl["diff"].to_numpy()
            nz = d[d != 0]
            wp = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else np.nan
            if len(d) >= 3:
                groups_kw.append(d)
            p4["by_agent_strict_lizard_delta"].append({
                "agent": str(ag),
                "total_pairs": int(len(g)),
                "valid_strict_lizard_n": int(len(gl)),
                "mean_diff_CCN": round(float(np.mean(d)), 4) if len(d) else None,
                "med_diff_CCN": round(float(np.median(d)), 4) if len(d) else None,
                "wilcoxon_p": round(wp, 4) if pd.notna(wp) else None,
            })
        if len(groups_kw) >= 2:
            kw_stat, kw_p = stats.kruskal(*groups_kw)
            p4["kruskal_across_agents_strict_lizard"] = {"H": round(float(kw_stat), 4), "p": round(float(kw_p), 4)}

        # Leave-Codex-out sensitivity
        non_codex = sub_l[~sub_l[agent_col].astype(str).str.lower().str.contains("codex")]
        d_nc = non_codex["diff"].to_numpy()
        nz_nc = d_nc[d_nc != 0]
        p4["leave_codex_out"]["strict_lizard_delta"] = {
            "n": len(non_codex),
            "mean_diff_CCN": round(float(np.mean(d_nc)), 4),
            "med_diff_CCN": round(float(np.median(d_nc)), 4),
            "wilcoxon_p": round(float(stats.wilcoxon(nz_nc).pvalue), 4) if len(nz_nc) else None,
        }
        if ai_liz_col and hu_liz_col:
            sub_cl = df.dropna(subset=[ai_liz_col, hu_liz_col]).copy()
            sub_cl["diff"] = sub_cl[ai_liz_col] - sub_cl[hu_liz_col]
            nc_cl = sub_cl[~sub_cl[agent_col].astype(str).str.lower().str.contains("codex")]
            d2 = nc_cl["diff"].to_numpy()
            nz2 = d2[d2 != 0]
            p4["leave_codex_out"]["changed_file_lizard_level"] = {
                "n": len(nc_cl),
                "mean_diff_CCN": round(float(np.mean(d2)), 4),
                "wilcoxon_p": round(float(stats.wilcoxon(nz2).pvalue), 4) if len(nz2) else None,
            }
    report["point4_agents"] = p4
    print(json.dumps(p4, indent=2))

    # =========================================================================
    # POINT 5: DATASET AUDIT (HF REVISION HASH, TABLES, HUMAN PRs IN AIDEV v5)
    # =========================================================================
    print("\n--- POINT 5: AIDEV DATASET & HF HASH AUDIT ---")
    p5 = {"raw_files": [], "hf_cache_revisions": []}
    if RAW_DIR.exists():
        for f in sorted(RAW_DIR.rglob("*")):
            if f.is_file() and ".git" not in f.parts:
                p5["raw_files"].append({
                    "path": str(f.relative_to(RAW_DIR)),
                    "size_MB": round(f.stat().st_size / (1024 * 1024), 2),
                    "mtime": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                })
    # Check HF cache in user home and local raw dir
    for base in [Path.home() / ".cache" / "huggingface" / "hub", RAW_DIR / ".cache", RAW_DIR / ".huggingface"]:
        if base.exists():
            for p in base.rglob("*AIDev*"):
                refs = p / "refs" / "main"
                if refs.exists():
                    p5["hf_cache_revisions"].append({"path": str(refs), "sha": refs.read_text(errors="ignore").strip()})
                snaps = p / "snapshots"
                if snaps.exists():
                    p5["hf_cache_revisions"].append({"snapshots": [d.name for d in snaps.iterdir() if d.is_dir()]})

    pr_pq = RAW_DIR / "pull_request.parquet"
    if pr_pq.exists():
        pr_df = pd.read_parquet(pr_pq, columns=[c for c in ["id", "number", "agent", "state", "created_at", "merged_at", "repo_url"] if c in pd.read_parquet(pr_pq, columns=None).columns][:0] or None)
        # Safer: just read schema columns needed
        cols_avail = list(pr_df.columns)
        p5["pull_request_parquet"] = {
            "rows": int(len(pr_df)),
            "columns": cols_avail,
            "agents": pr_df["agent"].value_counts(dropna=False).to_dict() if "agent" in pr_df.columns else {},
            "min_created_at": str(pd.to_datetime(pr_df["created_at"], utc=True, errors="coerce").min()) if "created_at" in pr_df.columns else None,
            "max_created_at": str(pd.to_datetime(pr_df["created_at"], utc=True, errors="coerce").max()) if "created_at" in pr_df.columns else None,
            "min_merged_at": str(pd.to_datetime(pr_df["merged_at"], utc=True, errors="coerce").min()) if "merged_at" in pr_df.columns else None,
            "max_merged_at": str(pd.to_datetime(pr_df["merged_at"], utc=True, errors="coerce").max()) if "merged_at" in pr_df.columns else None,
            "merged_count": int(pr_df["merged_at"].notna().sum()) if "merged_at" in pr_df.columns else None,
        }
    report["point5_dataset"] = p5
    print(json.dumps(p5, indent=2, default=str))

    # =========================================================================
    # POINT 6: 180-DAY TRUNCATION CHECK + COMMIT SCRIPT INSPECTION
    # =========================================================================
    print("\n--- POINT 6: 180-DAY TRUNCATION & COMMIT METHODOLOGY ---")
    ai_c_col = find_col(df, ["ai_commits_180d", "ai_repo_commits_180d", "ai_commits_after"])
    hu_c_col = find_col(df, ["human_commits_180d", "human_repo_commits_180d", "human_commits_after"])
    # Check actual latest commit date across the 94 cloned repos!
    repo_head_dates = []
    for rname in df["repo_full_name"].unique():
        rdir = find_repo_dir(str(rname))
        if rdir:
            ok, dt_s = run_git(["log", "-1", "--format=%cI"], rdir)
            if ok and dt_s:
                repo_head_dates.append(pd.to_datetime(dt_s, utc=True, errors="coerce"))
    repo_head_s = pd.Series([d for d in repo_head_dates if pd.notna(d)])
    clone_date_approx = pd.Timestamp("2026-12-12", tz="UTC")
    cutoff_180 = clone_date_approx - pd.Timedelta(days=180)
    complete_mask = (ai_dt <= cutoff_180) & (hu_dt <= cutoff_180)

    p6 = {
        "ai_commits_col": ai_c_col,
        "hu_commits_col": hu_c_col,
        "max_ai_merged_at": str(ai_dt.max()),
        "max_hu_merged_at": str(hu_dt.max()),
        "min_ai_merged_at": str(ai_dt.min()),
        "min_hu_merged_at": str(hu_dt.min()),
        "cutoff_for_complete_180d_on_2026_12_12": str(cutoff_180),
        "n_complete_180d_pairs": int(complete_mask.sum()),
        "n_truncated_pairs": int((~complete_mask).sum()),
        "cloned_repos_head_date_median": str(repo_head_s.median()) if len(repo_head_s) else None,
        "cloned_repos_head_date_max": str(repo_head_s.max()) if len(repo_head_s) else None,
        "cloned_repos_head_date_min": str(repo_head_s.min()) if len(repo_head_s) else None,
    }
    if ai_c_col and hu_c_col:
        sub_all = df.dropna(subset=[ai_c_col, hu_c_col]).copy()
        sub_all["diff"] = sub_all[ai_c_col] - sub_all[hu_c_col]
        rho_all, p_all = stats.spearmanr(sub_all["diff"], sub_all["date_gap_days"])
        sub_cmp = sub_all[complete_mask.loc[sub_all.index]]
        rho_cmp, p_cmp = stats.spearmanr(sub_cmp["diff"], sub_cmp["date_gap_days"]) if len(sub_cmp) > 5 else (np.nan, np.nan)
        nz_cmp = sub_cmp["diff"].to_numpy()
        nz_cmp = nz_cmp[nz_cmp != 0]
        w_cmp = float(stats.wilcoxon(nz_cmp).pvalue) if len(nz_cmp) else np.nan
        p6["commits_all_pairs"] = {"n": len(sub_all), "spearman_rho": round(float(rho_all), 4), "spearman_p": float(p_all)}
        p6["commits_complete_180d_only"] = {
            "n": len(sub_cmp), "wilcoxon_p": round(w_cmp, 6) if pd.notna(w_cmp) else None,
            "spearman_rho": round(float(rho_cmp), 4) if pd.notna(rho_cmp) else None,
            "spearman_p": float(p_cmp) if pd.notna(p_cmp) else None,
        }

    # Extract git rev-list / log lines from step4_clone_and_metrics.py
    step4 = SCRIPTS_DIR / "step4_clone_and_metrics.py"
    if step4.exists():
        txt = step4.read_text(encoding="utf-8", errors="replace")
        git_lines = [line.strip() for line in txt.splitlines() if any(k in line for k in ["rev-list", "git", "clone", "fetch", "pull", "180", "merges"])]
        p6["step4_git_lines"] = git_lines[:35]
    report["point6_truncation_and_commits"] = p6
    print(json.dumps(p6, indent=2, default=str))

    # =========================================================================
    # POINT 7: POPULATION-LEVEL COMMENT FREQUENCY ACROSS ALL 231,214 AI PRs
    # =========================================================================
    print("\n--- POINT 7: POPULATION-LEVEL AI COMMENT PREVALENCE ---")
    p7 = {}
    rc_pq = RAW_DIR / "pr_review_comment.parquet"
    if not rc_pq.exists():
        rc_pq = next(RAW_DIR.rglob("*review_comment*.parquet"), None)
    user_pq = RAW_DIR / "all_user.parquet"
    filtered_pr_pq = next(PROC_DIR.glob("*filtered*pr*.parquet"), None) or next(PROC_DIR.glob("*ai_pr*.parquet"), None)
    if pr_pq.exists() and rc_pq and rc_pq.exists():
        pr_all = pd.read_parquet(pr_pq)
        pr_m = pr_all[pr_all["merged_at"].notna()].copy()
        rc = pd.read_parquet(rc_pq)
        p7["pr_review_comment_columns"] = list(rc.columns)
        p7["raw_comment_rows"] = int(len(rc))

        # Remove bots if user table exists
        bot_logins = set()
        if user_pq.exists():
            u = pd.read_parquet(user_pq)
            if "type" in u.columns and "login" in u.columns:
                bot_logins = set(u.loc[u["type"].astype(str).str.lower() == "bot", "login"].dropna().astype(str).str.lower())
        user_col = find_col(rc, ["user", "user_login", "author", "login"])
        body_col = find_col(rc, ["body", "comment_body", "text"])
        url_col = find_col(rc, ["pull_request_url", "html_url", "pr_url", "url"])
        pr_id_col = find_col(rc, ["pr_id", "pull_request_id"])

        rc_nb = rc.copy()
        if user_col and bot_logins:
            rc_nb = rc_nb[~rc_nb[user_col].astype(str).str.lower().isin(bot_logins)]
            rc_nb = rc_nb[~rc_nb[user_col].astype(str).str.lower().str.endswith("[bot]")]
        if body_col:
            clean_body = rc_nb[body_col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
            rc_sub = rc_nb[clean_body.str.len() >= 20].copy()
        else:
            rc_sub = rc_nb.copy()

        # Link comments to merged AI PRs via pr_id or (repo, number) parsed from URL
        if pr_id_col and "id" in pr_m.columns:
            nb_ids = set(rc_nb[pr_id_col].dropna())
            sub_ids = set(rc_sub[pr_id_col].dropna())
            pr_m["has_nb_comment"] = pr_m["id"].isin(nb_ids)
            pr_m["has_sub_comment"] = pr_m["id"].isin(sub_ids)
            link_mode = f"id_join ({pr_id_col})"
        elif url_col and "repo_url" in pr_m.columns and "number" in pr_m.columns:
            def parse_key(u):
                m = re.search(r"github\.com/(?:repos/)?([^/]+/[^/]+)/(?:pulls|pull)/(\d+)", str(u))
                return (m.group(1).lower(), int(m.group(2))) if m else None
            nb_keys = set(k for k in rc_nb[url_col].map(parse_key) if k is not None)
            sub_keys = set(k for k in rc_sub[url_col].map(parse_key) if k is not None)
            def pr_key(r):
                m = re.search(r"github\.com/(?:repos/)?([^/]+/[^/]+)", str(r["repo_url"]))
                return (m.group(1).lower(), int(r["number"])) if (m and pd.notna(r["number"])) else None
            pr_keys = pr_m.apply(pr_key, axis=1)
            pr_m["has_nb_comment"] = pr_keys.isin(nb_keys)
            pr_m["has_sub_comment"] = pr_keys.isin(sub_keys)
            link_mode = f"url_parse ({url_col})"
        else:
            link_mode = "unavailable"

        if link_mode != "unavailable":
            n_tot = len(pr_m)
            n_nb = int(pr_m["has_nb_comment"].sum())
            n_sub = int(pr_m["has_sub_comment"].sum())
            by_ag = {}
            if "agent" in pr_m.columns:
                for ag, g in pr_m.groupby("agent"):
                    by_ag[str(ag)] = {
                        "merged_PRs": int(len(g)),
                        "with_sub_comment": int(g["has_sub_comment"].sum()),
                        "pct_sub_comment": round(100.0 * g["has_sub_comment"].mean(), 2),
                    }
            p7.update({
                "link_mode": link_mode,
                "total_merged_AI_PRs": n_tot,
                "PRs_with_nonbot_comment": n_nb,
                "pct_nonbot_comment": round(100.0 * n_nb / n_tot, 2),
                "PRs_with_substantive_ge20_comment": n_sub,
                "pct_substantive_ge20_comment": round(100.0 * n_sub / n_tot, 2),
                "by_agent": by_ag,
            })
    report["point7_population_comments"] = p7
    print(json.dumps(p7, indent=2))

    # =========================================================================
    # POINT 8: NATIVE CCN UNITS EFFECT SIZE +/- CI & TOST EQUIVALENCE
    # =========================================================================
    print("\n--- POINT 8: NATIVE CCN UNITS & TOST EQUIVALENCE ---")
    p8 = [
        raw_ccn_and_tost(strict_df, "Strict PR-level Delta-CC (Lizard CCN)", "ai_delta_lizard_ccn", "hu_delta_lizard_ccn"),
        raw_ccn_and_tost(strict_df, "Strict PR-level Delta-CC (Radon CC)", "ai_delta_radon_cc", "hu_delta_radon_cc"),
        raw_ccn_and_tost(df, "Full PR-level Delta-CC (Lizard CCN)", "ai_delta_lizard_ccn", "hu_delta_lizard_ccn"),
    ]
    if ai_liz_col and hu_liz_col:
        p8.append(raw_ccn_and_tost(df, "Changed-file Level (Lizard CCN)", ai_liz_col, hu_liz_col))
    if ai_rad_col and hu_rad_col:
        p8.append(raw_ccn_and_tost(df, "Changed-file Level (Radon CC)", ai_rad_col, hu_rad_col))
    report["point8_native_ccn_tost"] = p8
    print(json.dumps(p8, indent=2))

    # =========================================================================
    # POINT 10: GENERATE BLIND VALIDATION SAMPLE OF 62 COMMENTS (30% OF 206)
    # =========================================================================
    print("\n--- POINT 10: BLIND VALIDATION SHEET (62 COMMENTS) ---")
    p10 = {}
    comment_files = sorted(PROC_DIR.glob("*comment*.csv")) + sorted(PROC_DIR.glob("*comment*.parquet"))
    p10["found_comment_files"] = [str(f.name) for f in comment_files]
    linked_df = None
    for f in comment_files:
        tmp = pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f)
        if len(tmp) == 206:
            linked_df = tmp
            p10["matched_206_file"] = str(f.name)
            p10["columns"] = list(tmp.columns)
            break
    if linked_df is not None:
        theme_col = find_col(linked_df, ["theme", "category", "label"])
        body_col = find_col(linked_df, ["body", "comment", "text"])
        if theme_col and body_col:
            # Stratified proportional sample of exactly 62 comments (seed=42)
            rng = np.random.default_rng(SEED)
            counts = linked_df[theme_col].value_counts()
            raw_alloc = (counts / len(linked_df) * 62).round().astype(int)
            # Ensure every theme with >=1 comment gets at least 1, adjust largest to hit exactly 62
            raw_alloc = raw_alloc.clip(lower=1)
            diff_n = 62 - int(raw_alloc.sum())
            raw_alloc.iloc[0] += diff_n
            sampled_parts = []
            for th, k in raw_alloc.items():
                sub_th = linked_df[linked_df[theme_col] == th]
                k_eff = min(int(k), len(sub_th))
                sampled_parts.append(sub_th.sample(n=k_eff, random_state=SEED))
            samp = pd.concat(sampled_parts, ignore_index=False).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
            samp["sample_id"] = [f"V{i+1:02d}" for i in range(len(samp))]

            # Save secret key (with keyword theme) and BLIND sheet (WITHOUT keyword theme!)
            key_path = PROC_DIR / "blind_validation_62_KEY.csv"
            blind_path = PROC_DIR / "blind_validation_62_TO_LABEL.csv"
            keep_meta = [c for c in ["sample_id", "repo_full_name", "pr_number", "path", body_col] if c in samp.columns]
            samp[keep_meta + [theme_col]].to_csv(key_path, index=False)
            blind_out = samp[keep_meta].copy()
            blind_out["human_theme"] = ""
            blind_out.to_csv(blind_path, index=False)
            p10["saved_blind_csv"] = str(blind_path)
            p10["saved_key_csv"] = str(key_path)
            p10["themes_allowed"] = list(counts.index)
            p10["stratified_counts"] = raw_alloc.to_dict()
    report["point10_blind_validation"] = p10
    print(json.dumps(p10, indent=2))

    # =========================================================================
    # CHECK PILOT SCRIPTS / FILES (FOR POINT 9 TODO)
    # =========================================================================
    pilot_files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and any(k in p.name.lower() for k in ["pilot", "coded", "t01", "churn", "study1"])]
    report["point9_pilot_files_found"] = pilot_files[:25]
    print("\n--- POINT 9: PILOT FILES FOUND ---")
    print(pilot_files[:25])

    out_json = PROC_DIR / "audit_points_3_to_10.json"
    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nALL AUDIT RESULTS SAVED -> {out_json}")


if __name__ == "__main__":
    main()