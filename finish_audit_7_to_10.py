import gc
import json
import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
REPOS_DIR = ROOT / "repos"
SEED = 42
N_BOOT = 5000

CODE_EXTS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java",
    ".go", ".rs", ".cpp", ".c", ".cs", ".rb", ".php", ".kt", ".swift",
)


def find_col(df_cols, candidates):
    low = {c.lower(): c for c in df_cols}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    for cand in candidates:
        for c in df_cols:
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


def hodges_lehmann_ci(vals: np.ndarray) -> dict:
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    idx_i, idx_j = np.triu_indices(n)
    hl = float(np.median(0.5 * (x[idx_i] + x[idx_j])))
    rng = np.random.default_rng(SEED)
    boots = np.empty(N_BOOT, dtype=float)
    for b in range(N_BOOT):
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

    X0 = np.ones((len(sub), 1))
    gee0 = sm.GEE(sub["diff"], X0, groups=sub["repo_full_name"],
                  family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    est0, se0 = float(gee0.params.iloc[0]), float(gee0.bse.iloc[0])

    Xa = sm.add_constant(sub[["date_gap_months", "log_size_diff"]])
    geea = sm.GEE(sub["diff"], Xa, groups=sub["repo_full_name"],
                  family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    esta, sea = float(geea.params["const"]), float(geea.bse["const"])

    b95 = cluster_boot_mean_ci(sub, "diff", 0.05)
    b90 = cluster_boot_mean_ci(sub, "diff", 0.10)

    tost = {}
    for m in [0.25, 0.50, 1.00]:
        p0 = float(max(1 - stats.norm.cdf((est0 + m) / se0), 1 - stats.norm.cdf((m - est0) / se0)))
        pa = float(max(1 - stats.norm.cdf((esta + m) / sea), 1 - stats.norm.cdf((m - esta) / sea)))
        tost[f"pm_{m}_CCN"] = {
            "GEE_TOST_p": round(p0, 5), "AdjGEE_TOST_p": round(pa, 5),
            "Equiv_0.05": (p0 < 0.05 and pa < 0.05),
        }

    return {
        "Measure": label,
        "n": len(sub),
        "Repos": int(sub["repo_full_name"].nunique()),
        "Mean_diff_CCN": round(float(np.mean(d)), 4),
        "SD_diff_CCN": round(float(np.std(d, ddof=1)), 4),
        **hodges_lehmann_ci(d),
        "Boot_95CI_CCN": [round(b95[0], 4), round(b95[1], 4)],
        "Boot_90CI_CCN": [round(b90[0], 4), round(b90[1], 4)],
        "GEE_est_CCN": round(est0, 4),
        "GEE_95CI_CCN": [round(est0 - 1.96 * se0, 4), round(est0 + 1.96 * se0, 4)],
        "GEE_90CI_CCN": [round(est0 - 1.64485 * se0, 4), round(est0 + 1.64485 * se0, 4)],
        "AdjGEE_est_CCN": round(esta, 4),
        "AdjGEE_95CI_CCN": [round(esta - 1.96 * sea, 4), round(esta + 1.96 * sea, 4)],
        "AdjGEE_90CI_CCN": [round(esta - 1.64485 * sea, 4), round(esta + 1.64485 * sea, 4)],
        "TOST": tost,
    }


def classify_strict_side(repo_dir, sha, sha_src, delta_val, is_python=False):
    if sha_src not in ("pr_ref_match", "timestamp_match") or not sha or repo_dir is None:
        return "unresolved_or_fallback_sha"
    if pd.notna(delta_val):
        return "valid_strict"
    ok, out = run_git(["diff", "--name-status", "-M", f"{sha}^1", sha], repo_dir)
    if not ok or not out:
        return "empty_or_root_diff"
    mod_code, add_del_code = 0, 0
    exts = (".py",) if is_python else CODE_EXTS
    for line in out.splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        st, p = parts[0], parts[-1].lower()
        if p.endswith(exts):
            if st.startswith(("M", "R")):
                mod_code += 1
            else:
                add_del_code += 1
    if mod_code == 0 and add_del_code == 0:
        return "no_python_files" if is_python else "docs_config_or_unsupported_lang_only"
    if mod_code == 0 and add_del_code > 0:
        return "added_or_deleted_code_only_no_before_after"
    return "modified_code_no_parseable_functions_or_too_large"


def main():
    df = pd.read_csv(PROC_DIR / "final_study_dataset_with_delta_cc.csv")
    ai_dt = pd.to_datetime(df["ai_merged_at"], utc=True, errors="coerce")
    hu_dt = pd.to_datetime(df["human_merged_at"], utc=True, errors="coerce")
    ok_src = {"pr_ref_match", "timestamp_match"}
    strict_df = df[df["ai_sha_source"].isin(ok_src) & df["hu_sha_source"].isin(ok_src)].copy()
    out = {}

    # 1. Exact Strict Attrition Reasons (checking SHA BEFORE delta_val)
    print("\n=== A. EXACT STRICT ATTRITION REASONS (SUM TO 310 PER SIDE) ===")
    al, hl, ar, hr = {}, {}, {}, {}
    for _, row in df.iterrows():
        rdir = find_repo_dir(str(row["repo_full_name"]))
        for d_map, sha_c, src_c, val_c, is_py in [
            (al, "ai_resolved_sha", "ai_sha_source", "ai_delta_lizard_ccn", False),
            (hl, "hu_resolved_sha", "hu_sha_source", "hu_delta_lizard_ccn", False),
            (ar, "ai_resolved_sha", "ai_sha_source", "ai_delta_radon_cc", True),
            (hr, "hu_resolved_sha", "hu_sha_source", "hu_delta_radon_cc", True),
        ]:
            k = classify_strict_side(rdir, row.get(sha_c), str(row.get(src_c)), row.get(val_c), is_py)
            d_map[k] = d_map.get(k, 0) + 1
    out["strict_attrition_exact"] = {"ai_lizard": al, "hu_lizard": hl, "ai_radon": ar, "hu_radon": hr}
    print(json.dumps(out["strict_attrition_exact"], indent=2))

    # 2. Agent-wise repo-clustered check (Devin, Claude Code, Codex, Leave-Codex-Out)
    print("\n=== B. AGENT-WISE REPO-LEVEL CHECK (STRICT LIZARD DELTA-CC) ===")
    sub_l = strict_df.dropna(subset=["ai_delta_lizard_ccn", "hu_delta_lizard_ccn"]).copy()
    sub_l["diff"] = sub_l["ai_delta_lizard_ccn"] - sub_l["hu_delta_lizard_ccn"]
    ag_check = {}
    for name, mask in [
        ("Claude_Code", sub_l["ai_agent"] == "Claude_Code"),
        ("Devin", sub_l["ai_agent"] == "Devin"),
        ("Copilot", sub_l["ai_agent"] == "Copilot"),
        ("OpenAI_Codex", sub_l["ai_agent"] == "OpenAI_Codex"),
        ("Leave_Codex_Out", sub_l["ai_agent"] != "OpenAI_Codex"),
    ]:
        g = sub_l[mask]
        rm = g.groupby("repo_full_name")["diff"].mean().to_numpy()
        rm_nz = rm[rm != 0]
        rp = float(stats.wilcoxon(rm_nz).pvalue) if len(rm_nz) >= 5 else None
        b95 = cluster_boot_mean_ci(g, "diff", 0.05) if g["repo_full_name"].nunique() >= 3 else (None, None)
        ag_check[name] = {
            "n_pairs": int(len(g)), "n_repos": int(g["repo_full_name"].nunique()),
            "mean_diff_CCN": round(float(g["diff"].mean()), 4),
            "repo_lvl_wilcoxon_p": round(rp, 4) if rp is not None else None,
            "cluster_boot_95CI_CCN": [round(b95[0], 4), round(b95[1], 4)] if b95[0] is not None else None,
        }
    out["agent_repo_check"] = ag_check
    print(json.dumps(ag_check, indent=2))

    # 3. Point 5: HF Metadata ETags + Check HF Hub Repo Files for AIDev v5 (human PRs?)
    print("\n=== C. POINT 5: HF METADATA & AIDEV V5 REPO FILES ===")
    p5_extra = {"local_metadata": {}, "hf_hub_check": {}}
    meta_dir = RAW_DIR / ".cache" / "huggingface" / "download"
    if meta_dir.exists():
        for mf in sorted(meta_dir.glob("*.metadata")):
            p5_extra["local_metadata"][mf.name] = mf.read_text(errors="ignore").strip().splitlines()
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        info = api.dataset_info("hao-li/AIDev")
        p5_extra["hf_hub_check"] = {
            "current_main_sha": info.sha,
            "last_modified": str(info.last_modified),
            "files": sorted([s.rfilename for s in (info.siblings or [])]),
        }
    except Exception as e:
        p5_extra["hf_hub_check"] = {"error": str(e)}
    out["point5_hf_verification"] = p5_extra
    print(json.dumps(p5_extra, indent=2))

    # 4. Point 6: Exact Dec 5, 2026 clone cutoff (Jun 8, 2026) check
    print("\n=== D. POINT 6: EXACT 2026-12-05 CLONE CUTOFF (JUN 8, 2026) ===")
    c_dec5 = pd.Timestamp("2026-12-05 19:55:39", tz="UTC") - pd.Timedelta(days=180)
    m_dec5 = (ai_dt <= c_dec5) & (hu_dt <= c_dec5)
    sub_c = df.loc[m_dec5].copy()
    sub_c["c_diff"] = sub_c["ai_repo_commits_180d"] - sub_c["human_repo_commits_180d"]
    rho5, p5 = stats.spearmanr(sub_c["c_diff"], sub_c["date_gap_days"])
    nz5 = sub_c["c_diff"].to_numpy()
    nz5 = nz5[nz5 != 0]
    p6_dec5 = {
        "cutoff_from_2026_12_05": str(c_dec5),
        "n_complete_pairs": int(m_dec5.sum()),
        "n_truncated_pairs": int((~m_dec5).sum()),
        "complete_wilcoxon_p": round(float(stats.wilcoxon(nz5).pvalue), 5),
        "complete_spearman_rho": round(float(rho5), 4),
        "complete_spearman_p": float(p5),
    }
    out["point6_dec5_cutoff"] = p6_dec5
    print(json.dumps(p6_dec5, indent=2))

    # 5. Point 7: STREAMING Population Comment Prevalence (Low RAM!)
    print("\n=== E. POINT 7: POPULATION COMMENT PREVALENCE (STREAMING, LOW RAM) ===")
    p7 = {}
    cand_pq = PROC_DIR / "candidate_ai_prs.parquet"
    pr_pq = RAW_DIR / "pull_request.parquet"
    rc_pq = RAW_DIR / "pr_review_comments.parquet"
    user_pq = RAW_DIR / "all_user.parquet"

    # Load bots (tiny 13 MB file, selective cols)
    bot_logins = set()
    bot_ids = set()
    if user_pq.exists():
        u_cols = pq.ParquetFile(user_pq).schema_arrow.names
        keep_u = [c for c in ["id", "login", "type", "is_bot"] if c in u_cols]
        u = pd.read_parquet(user_pq, columns=keep_u)
        if "type" in u.columns and "login" in u.columns:
            bot_logins |= set(u.loc[u["type"].astype(str).str.lower() == "bot", "login"].dropna().astype(str).str.lower())
        if "is_bot" in u.columns and "id" in u.columns:
            bot_ids |= set(u.loc[u["is_bot"].fillna(False).astype(bool), "id"].dropna().tolist())
        del u
        gc.collect()

    # Stream pr_review_comments.parquet in batches
    nb_pr_ids, sub_pr_ids = set(), set()
    nb_keys, sub_keys = set(), set()
    total_rc, nonbot_rc, subst_rc = 0, 0, 0
    if rc_pq.exists():
        pf = pq.ParquetFile(rc_pq)
        rc_cols = pf.schema_arrow.names
        p7["rc_columns"] = rc_cols
        u_col = find_col(rc_cols, ["user", "user_login", "login", "author"])
        uid_col = find_col(rc_cols, ["user_id"])
        b_col = find_col(rc_cols, ["body", "comment_body", "text"])
        url_col = find_col(rc_cols, ["pull_request_url", "html_url", "pr_url"])
        pid_col = find_col(rc_cols, ["pr_id", "pull_request_id"])
        read_cols = list(dict.fromkeys([c for c in [u_col, uid_col, b_col, url_col, pid_col] if c]))
        url_re = re.compile(r"github\.com/(?:repos/)?([^/]+/[^/]+)/(?:pulls|pull)/(\d+)", re.I)

        for batch in pf.iter_batches(batch_size=50_000, columns=read_cols):
            bdf = batch.to_pandas()
            total_rc += len(bdf)
            keep = pd.Series(True, index=bdf.index)
            if uid_col and bot_ids:
                keep &= ~bdf[uid_col].isin(bot_ids)
            if u_col:
                ul = bdf[u_col].fillna("").astype(str).str.lower()
                keep &= ~(ul.isin(bot_logins) | ul.str.endswith("[bot]"))
            bdf = bdf.loc[keep]
            nonbot_rc += len(bdf)

            if b_col:
                txt = bdf[b_col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
                is_sub = txt.str.len() >= 20
            else:
                is_sub = pd.Series(True, index=bdf.index)
            subst_rc += int(is_sub.sum())

            if pid_col:
                nb_pr_ids.update(bdf[pid_col].dropna().tolist())
                sub_pr_ids.update(bdf.loc[is_sub, pid_col].dropna().tolist())
            if url_col:
                for u_val, sb in zip(bdf[url_col].fillna("").astype(str), is_sub.to_numpy()):
                    m = url_re.search(u_val)
                    if m:
                        k = (m.group(1).lower(), int(m.group(2)))
                        nb_keys.add(k)
                        if sb:
                            sub_keys.add(k)
            del bdf
        gc.collect()

    p7["total_raw_comments"] = total_rc
    p7["nonbot_comments"] = nonbot_rc
    p7["substantive_ge20_comments"] = subst_rc

    # Evaluate on BOTH candidate_ai_prs.parquet (231,214) and raw pull_request.parquet (246,777 merged)
    for tag, pq_path in [("candidate_ai_prs_231k", cand_pq), ("raw_merged_pull_request_246k", pr_pq)]:
        if not pq_path.exists():
            continue
        pf_p = pq.ParquetFile(pq_path)
        pcols = pf_p.schema_arrow.names
        keep_p = [c for c in ["id", "number", "agent", "merged_at", "repo_url", "repo_full_name"] if c in pcols]
        pdf = pd.read_parquet(pq_path, columns=keep_p)
        if "merged_at" in pdf.columns:
            pdf = pdf[pdf["merged_at"].notna()].copy()

        if nb_pr_ids and "id" in pdf.columns:
            has_nb = pdf["id"].isin(nb_pr_ids)
            has_sb = pdf["id"].isin(sub_pr_ids)
            mode = "pr_id_join"
        else:
            if "repo_full_name" in pdf.columns:
                rnames = pdf["repo_full_name"].fillna("").astype(str).str.lower().str.strip("/")
            else:
                rnames = pdf["repo_url"].fillna("").astype(str).str.replace("https://api.github.com/repos/", "", regex=False).str.replace("https://github.com/", "", regex=False).str.strip("/").str.lower()
            nums = pd.to_numeric(pdf["number"], errors="coerce")
            keys = [(r, int(n)) if (r and pd.notna(n)) else None for r, n in zip(rnames, nums)]
            has_nb = pd.Series([k in nb_keys for k in keys], index=pdf.index)
            has_sb = pd.Series([k in sub_keys for k in keys], index=pdf.index)
            mode = "repo_number_url_join"

        by_ag = {}
        if "agent" in pdf.columns:
            pdf["_sb"] = has_sb
            for ag, g in pdf.groupby("agent"):
                by_ag[str(ag)] = {
                    "n": int(len(g)),
                    "with_sub_ge20": int(g["_sb"].sum()),
                    "pct_sub_ge20": round(100.0 * g["_sb"].mean(), 2),
                }
        p7[tag] = {
            "join_mode": mode,
            "n_merged_PRs": int(len(pdf)),
            "n_with_nonbot": int(has_nb.sum()),
            "pct_nonbot": round(100.0 * has_nb.mean(), 2),
            "n_with_sub_ge20": int(has_sb.sum()),
            "pct_sub_ge20": round(100.0 * has_sb.mean(), 2),
            "by_agent": by_ag,
        }
        del pdf
        gc.collect()
    out["point7_population_comments"] = p7
    print(json.dumps(p7, indent=2))

    # 6. Point 8: Native CCN Units + TOST Equivalence
    print("\n=== F. POINT 8: NATIVE CCN UNITS & TOST EQUIVALENCE ===")
    p8 = [
        raw_ccn_and_tost(strict_df, "Strict PR-level Delta-CC (Lizard CCN)", "ai_delta_lizard_ccn", "hu_delta_lizard_ccn"),
        raw_ccn_and_tost(strict_df, "Strict PR-level Delta-CC (Radon CC)", "ai_delta_radon_cc", "hu_delta_radon_cc"),
        raw_ccn_and_tost(df, "Full PR-level Delta-CC (Lizard CCN)", "ai_delta_lizard_ccn", "hu_delta_lizard_ccn"),
        raw_ccn_and_tost(df, "Changed-file Level (Lizard CCN)", "ai_diff_lizard_avg_ccn", "human_diff_lizard_avg_ccn"),
        raw_ccn_and_tost(df, "Changed-file Level (Radon CC)", "ai_diff_radon_avg_cc", "human_diff_radon_avg_cc"),
    ]
    out["point8_native_ccn_tost"] = p8
    print(json.dumps(p8, indent=2))

    # 7. Point 10: Generate 62-Comment Blind Validation CSV
    print("\n=== G. POINT 10: BLIND VALIDATION SHEET (62 COMMENTS) ===")
    p10 = {"comment_files_checked": []}
    linked_df = None
    for f in sorted(list(PROC_DIR.glob("*comment*.csv")) + list(PROC_DIR.glob("*comment*.parquet")) + list(ROOT.glob("*comment*.csv"))):
        try:
            tmp = pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f)
            p10["comment_files_checked"].append({"file": str(f.relative_to(ROOT)), "rows": len(tmp), "cols": list(tmp.columns)})
            if len(tmp) == 206 and linked_df is None:
                linked_df = tmp
                p10["selected_206_file"] = str(f.relative_to(ROOT))
        except Exception:
            pass

    if linked_df is not None:
        theme_col = find_col(linked_df.columns, ["theme", "category", "label"])
        body_col = find_col(linked_df.columns, ["body", "comment", "text"])
        if theme_col and body_col:
            counts = linked_df[theme_col].value_counts()
            alloc = (counts / len(linked_df) * 62).round().astype(int).clip(lower=1)
            alloc.iloc[0] += 62 - int(alloc.sum())
            parts = []
            for th, k in alloc.items():
                sub_th = linked_df[linked_df[theme_col] == th]
                parts.append(sub_th.sample(n=min(int(k), len(sub_th)), random_state=SEED))
            samp = pd.concat(parts, ignore_index=False).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
            samp["sample_id"] = [f"V{i+1:02d}" for i in range(len(samp))]
            keep_meta = [c for c in ["sample_id", "repo_full_name", "pr_number", "path", body_col] if c in samp.columns]
            key_path = PROC_DIR / "blind_validation_62_KEY.csv"
            blind_path = PROC_DIR / "blind_validation_62_TO_LABEL.csv"
            samp[keep_meta + [theme_col]].to_csv(key_path, index=False)
            blind = samp[keep_meta].copy()
            blind["human_theme"] = ""
            blind.to_csv(blind_path, index=False)
            p10["blind_csv"] = str(blind_path)
            p10["key_csv"] = str(key_path)
            p10["allowed_themes"] = list(counts.index)
            p10["stratified_counts"] = alloc.to_dict()
    out["point10_blind_validation"] = p10
    print(json.dumps(p10, indent=2))

    # 8. Point 9: Pilot files check
    pilot_files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and any(k in p.name.lower() for k in ["pilot", "coded", "t01", "churn", "study1"])]
    out["point9_pilot_files"] = pilot_files[:25]
    print("\n=== H. POINT 9: PILOT FILES ===")
    print(pilot_files[:25])

    (PROC_DIR / "audit_points_7_to_10.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("\nDONE -> data/processed/audit_points_7_to_10.json")


if __name__ == "__main__":
    main()