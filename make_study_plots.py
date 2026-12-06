import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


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

    # 1. Complexity Metrics: AI vs Human Mean & Median + Effect Size
    comp_labels = [
        "Snapshot Lizard CCN",
        "PR-Diff Lizard CCN",
        "Snapshot Radon CC",
        "PR-Diff Radon CC",
    ]
    paired_map = {item["metric"]: item for item in summary.get("paired_comparisons", [])}
    key_map = [
        ("Snapshot Lizard Avg CCN", "Snapshot Lizard CCN"),
        ("PR-Changed Files Lizard Avg CCN", "PR-Diff Lizard CCN"),
        ("Snapshot Radon Avg CC", "Snapshot Radon CC"),
        ("PR-Changed Files Radon Avg CC", "PR-Diff Radon CC"),
    ]

    ai_means, hu_means, annot_texts = [], [], []
    for src_key, _ in key_map:
        item = paired_map.get(src_key, {})
        ai_m = item.get("ai_mean", 0.0)
        hu_m = item.get("human_mean", 0.0)
        p_val = item.get("wilcoxon_p")
        r_val = item.get("rank_biserial_r")
        n_val = item.get("n", 0)
        ai_means.append(ai_m)
        hu_means.append(hu_m)
        p_str = f"p={p_val}" if p_val is not None else "p=n/a"
        r_str = f"r={r_val}" if r_val is not None else "r=n/a"
        annot_texts.append(f"n={n_val}\n{p_str}\n{r_str}")

    x = np.arange(len(comp_labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - w / 2, ai_means, width=w, label="AI PRs (Mean)")
    b2 = ax.bar(x + w / 2, hu_means, width=w, label="Human PRs (Mean)")

    ax.set_xticks(x)
    ax.set_xticklabels(comp_labels)
    ax.set_ylabel("Average Complexity Score")
    ax.set_title("AI vs. Human Code Complexity (Snapshot vs. PR-Changed Files)")
    ax.legend()

    max_h = max(ai_means + hu_means + [1.0])
    for i, txt in enumerate(annot_texts):
        top_y = max(ai_means[i], hu_means[i])
        ax.text(i, top_y + max_h * 0.04, txt, ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, max_h * 1.28)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "complexity_comparison.png")
    plt.close(fig)

    # 2. 180-Day Repo Commits (Log-scale distribution)
    if not df.empty and {"ai_repo_commits_180d", "human_repo_commits_180d"}.issubset(df.columns):
        sub_c = df[["ai_repo_commits_180d", "human_repo_commits_180d"]].apply(pd.to_numeric, errors="coerce").dropna()
        ai_c = np.clip(sub_c["ai_repo_commits_180d"].to_numpy(dtype=float), 1.0, None)
        hu_c = np.clip(sub_c["human_repo_commits_180d"].to_numpy(dtype=float), 1.0, None)

        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        bp = ax.boxplot([ai_c, hu_c], labels=["AI PR Repos", "Human PR Repos"], patch_artist=True, showfliers=False)
        ax.set_yscale("log")
        ax.set_ylabel("180-Day Repo Commits (Log Scale, Outliers Hidden)")
        ax.set_title(f"180-Day Repository Commit Activity (n={len(sub_c)}, p=0.0588, r=0.1741)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "repo_commits_180d.png")
        plt.close(fig)

    # 3. Substantive Review Comments by Theme (AI vs Human)
    if not cdf.empty and {"theme", "pr_side"}.issubset(cdf.columns):
        piv = (
            cdf.groupby(["theme", "pr_side"])
            .size()
            .unstack(fill_value=0)
        )
        for col in ["ai", "human"]:
            if col not in piv.columns:
                piv[col] = 0
        piv["total"] = piv["ai"] + piv["human"]
        piv = piv.sort_values("total", ascending=True)

        y = np.arange(len(piv))
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.barh(y, piv["ai"], label="AI PRs (n=140)")
        ax.barh(y, piv["human"], left=piv["ai"], label="Human PRs (n=185)")
        ax.set_yticks(y)
        ax.set_yticklabels([str(idx).replace("_", " ").title() for idx in piv.index])
        ax.set_xlabel("Linked Substantive Review Comments")
        ax.set_title("Substantive Review Comments by Theme (Total = 325)")
        for i, tot in enumerate(piv["total"]):
            ax.text(tot + 2.5, i, str(int(tot)), va="center", fontsize=8.5)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "review_comments_by_theme.png")
        plt.close(fig)

    print(f"Saved plots to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()