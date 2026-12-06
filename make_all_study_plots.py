import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def main() -> None:
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    summary_path = PROC_DIR / "study_summary.json"
    dataset_path = PROC_DIR / "final_study_dataset.parquet"
    comments_path = PROC_DIR / "linked_review_comments.parquet"

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    df = pd.read_parquet(dataset_path) if dataset_path.exists() else pd.DataFrame()
    cdf = pd.read_parquet(comments_path) if comments_path.exists() else pd.DataFrame()

    paired_list = summary.get("paired_comparisons", [])
    paired_map = {item["metric"]: item for item in paired_list}

    # 1. Complexity Means + n, p, r
    comp_keys = [
        ("Snapshot Lizard Avg CCN", "Snapshot Lizard\n(CCN)"),
        ("PR-Changed Files Lizard Avg CCN", "PR-Diff Lizard\n(CCN)"),
        ("Snapshot Radon Avg CC", "Snapshot Radon\n(CC)"),
        ("PR-Changed Files Radon Avg CC", "PR-Diff Radon\n(CC)"),
    ]
    labels_1, ai_m1, hu_m1, ann_1 = [], [], [], []
    for k, lbl in comp_keys:
        it = paired_map.get(k, {})
        if it.get("n", 0) > 0:
            labels_1.append(lbl)
            ai_m1.append(it["ai_mean"])
            hu_m1.append(it["human_mean"])
            ann_1.append(
                f"n={it['n']}\np={it.get('wilcoxon_p', 'n/a')}\nr={it.get('rank_biserial_r', 'n/a')}"
            )

    if labels_1:
        x = np.arange(len(labels_1))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9.5, 5.0))
        ax.bar(x - w / 2, ai_m1, width=w, label="AI PRs (Mean)")
        ax.bar(x + w / 2, hu_m1, width=w, label="Human PRs (Mean)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels_1)
        ax.set_ylabel("Mean Complexity Score")
        ax.set_title("AI vs. Human Code Complexity (Mean, Sample Size, Wilcoxon p & Effect Size r)")
        ax.legend()
        top_max = max(ai_m1 + hu_m1 + [1.0])
        for i, txt in enumerate(ann_1):
            ax.text(i, max(ai_m1[i], hu_m1[i]) + top_max * 0.03, txt, ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, top_max * 1.32)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "01_complexity_means_and_stats.png")
        plt.close(fig)

    # 2. Medians & Hodges-Lehmann Shift across all paired metrics
    valid_items = [it for it in paired_list if it.get("n", 0) > 0]
    if valid_items:
        m_names = [it["metric"] for it in valid_items]
        ai_meds = [it["ai_median"] for it in valid_items]
        hu_meds = [it["human_median"] for it in valid_items]
        hl_vals = [it.get("hodges_lehmann_nonzero_diff", 0.0) for it in valid_items]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [1.5, 1.0]})
        y = np.arange(len(m_names))
        h = 0.36
        ax1.barh(y - h / 2, ai_meds, height=h, label="AI Median")
        ax1.barh(y + h / 2, hu_meds, height=h, label="Human Median")
        ax1.set_yticks(y)
        ax1.set_yticklabels(m_names, fontsize=8.5)
        ax1.invert_yaxis()
        ax1.set_xlabel("Median Value")
        ax1.set_title("AI vs. Human Medians")
        ax1.legend()

        ax2.barh(y, hl_vals, height=0.5)
        ax2.axvline(0, linewidth=1)
        ax2.set_yticks(y)
        ax2.set_yticklabels([""] * len(m_names))
        ax2.invert_yaxis()
        ax2.set_xlabel("Hodges-Lehmann Non-Zero Diff (AI - Human)")
        ax2.set_title("Non-Zero Median Shift")
        for i, v in enumerate(hl_vals):
            ax2.text(v + (0.5 if v >= 0 else -0.5), i, f"{v}", va="center", ha="left" if v >= 0 else "right", fontsize=8)

        fig.tight_layout()
        fig.savefig(FIG_DIR / "02_complexity_medians_and_hl.png")
        plt.close(fig)

    # 3. 180-Day Repo Commits Distribution
    if not df.empty:
        c_ai = find_col(df, ["ai_repo_commits_180d", "ai_commits_180d"])
        c_hu = find_col(df, ["human_repo_commits_180d", "human_commits_180d"])
        if c_ai and c_hu:
            sub_c = df[[c_ai, c_hu]].apply(pd.to_numeric, errors="coerce").dropna()
            if not sub_c.empty:
                ai_v = np.clip(sub_c[c_ai].to_numpy(dtype=float), 1.0, None)
                hu_v = np.clip(sub_c[c_hu].to_numpy(dtype=float), 1.0, None)
                fig, ax = plt.subplots(figsize=(8.0, 4.8))
                ax.boxplot([ai_v, hu_v], tick_labels=["AI PR Repos", "Human PR Repos"], patch_artist=True, showfliers=False)
                ax.set_yscale("log")
                ax.set_ylabel("180-Day Repo Commits (Log Scale, Outliers Hidden)")
                c_stat = paired_map.get("180-Day Repo Commits", {})
                ax.set_title(
                    f"180-Day Repo Commits (n={len(sub_c)}, "
                    f"AI Mean/Med={c_stat.get('ai_mean')}/{c_stat.get('ai_median')}, "
                    f"Hu Mean/Med={c_stat.get('human_mean')}/{c_stat.get('human_median')}, "
                    f"p={c_stat.get('wilcoxon_p')}, r={c_stat.get('rank_biserial_r')})"
                )
                fig.tight_layout()
                fig.savefig(FIG_DIR / "03_repo_commits_180d.png")
                plt.close(fig)

    # 4. Pairwise Win / Tie / Loss Breakdown
    if valid_items:
        m_lbls = [it["metric"] for it in valid_items]
        gt_arr = np.array([it.get("ai_gt_human", 0) for it in valid_items], dtype=float)
        eq_arr = np.array([it.get("ai_eq_human", 0) for it in valid_items], dtype=float)
        lt_arr = np.array([it.get("ai_lt_human", 0) for it in valid_items], dtype=float)

        y = np.arange(len(m_lbls))
        fig, ax = plt.subplots(figsize=(10.5, 5.0))
        ax.barh(y, gt_arr, label="AI > Human")
        ax.barh(y, eq_arr, left=gt_arr, label="AI == Human")
        ax.barh(y, lt_arr, left=gt_arr + eq_arr, label="AI < Human")
        ax.set_yticks(y)
        ax.set_yticklabels(m_lbls, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Number of Matched Pairs")
        ax.set_title("Paired Direction Breakdown (AI > Human vs. AI == Human vs. AI < Human)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "04_win_loss_tie_breakdown.png")
        plt.close(fig)

    # 5. Substantive Review Comments by Theme
    if not cdf.empty:
        t_col = find_col(cdf, ["theme", "comment_theme", "category"])
        s_col = find_col(cdf, ["pr_side", "side", "author_type"])
        if t_col:
            if s_col:
                piv = cdf.groupby([t_col, s_col]).size().unstack(fill_value=0)
                ai_s = piv["ai"] if "ai" in piv.columns else pd.Series(0, index=piv.index)
                hu_s = piv["human"] if "human" in piv.columns else pd.Series(0, index=piv.index)
                tot_s = ai_s + hu_s
                order = tot_s.sort_values(ascending=True).index
                ai_s, hu_s, tot_s = ai_s.loc[order], hu_s.loc[order], tot_s.loc[order]

                y = np.arange(len(order))
                fig, ax = plt.subplots(figsize=(9.0, 5.0))
                ax.barh(y, ai_s, label=f"AI PRs (n={int(ai_s.sum())})")
                ax.barh(y, hu_s, left=ai_s, label=f"Human PRs (n={int(hu_s.sum())})")
                ax.set_yticks(y)
                ax.set_yticklabels([str(i).replace("_", " ").title() for i in order])
                ax.invert_yaxis()
                ax.set_xlabel("Linked Substantive Comments")
                ax.set_title(f"Substantive Review Comments by Theme (Total={int(tot_s.sum())})")
                for idx_i, val in enumerate(tot_s):
                    ax.text(val + 2.0, idx_i, str(int(val)), va="center", fontsize=8.5)
                ax.legend(loc="lower right")
                fig.tight_layout()
                fig.savefig(FIG_DIR / "05_review_comments_by_theme.png")
                plt.close(fig)
            else:
                vc = cdf[t_col].value_counts().sort_values(ascending=True)
                y = np.arange(len(vc))
                fig, ax = plt.subplots(figsize=(8.8, 4.8))
                ax.barh(y, vc.values)
                ax.set_yticks(y)
                ax.set_yticklabels([str(i).replace("_", " ").title() for i in vc.index])
                ax.invert_yaxis()
                ax.set_xlabel("Linked Substantive Comments")
                ax.set_title(f"Substantive Review Comments by Theme (Total={int(vc.sum())})")
                fig.tight_layout()
                fig.savefig(FIG_DIR / "05_review_comments_by_theme.png")
                plt.close(fig)

    # 6. Sample Coverage Funnel
    funnel_stages = [
        ("Matched Pairs", summary.get("total_pairs", 400)),
        ("Cloned Pairs", summary.get("cloned_pairs", 328)),
        ("Snapshot Lizard (n)", paired_map.get("Snapshot Lizard Avg CCN", {}).get("n", 0)),
        ("PR-Diff Lizard (n)", paired_map.get("PR-Changed Files Lizard Avg CCN", {}).get("n", 0)),
        ("Snapshot Radon (n)", paired_map.get("Snapshot Radon Avg CC", {}).get("n", 0)),
        ("PR-Diff Radon (n)", paired_map.get("PR-Changed Files Radon Avg CC", {}).get("n", 0)),
        ("Active Comment Pairs", paired_map.get("Substantive Comments (Active Pairs)", {}).get("n", 0)),
    ]
    f_lbls = [s[0] for s in funnel_stages]
    f_vals = [s[1] for s in funnel_stages]
    y = np.arange(len(f_lbls))
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.barh(y, f_vals)
    ax.set_yticks(y)
    ax.set_yticklabels(f_lbls)
    ax.invert_yaxis()
    ax.set_xlabel("Number of PR Pairs")
    ax.set_title("Study Dataset Coverage Across Metrics & Analysis Stages")
    for idx_i, val in enumerate(f_vals):
        ax.text(val + 5.0, idx_i, str(int(val)), va="center", fontsize=8.5)
    ax.set_xlim(0, max(f_vals + [100]) * 1.15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_dataset_coverage_funnel.png")
    plt.close(fig)

    generated = sorted([p.name for p in FIG_DIR.glob("*.png")])
    print(f"Generated {len(generated)} charts in {FIG_DIR}: {generated}", flush=True)


if __name__ == "__main__":
    main()