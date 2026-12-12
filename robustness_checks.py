import numpy as np
import pandas as pd
from scipy import stats

CONFIG = {
    "csv": "data/processed/final_study_dataset.csv",
    "repo": "repo_full_name",
    "ai_date": "ai_merged_at",
    "hu_date": "human_merged_at",
    "outcomes": [
        ("180-day repository commits", "ai_repo_commits_180d", "human_repo_commits_180d"),
        ("Snapshot Lizard avg. CCN", "ai_lizard_avg_ccn", "human_lizard_avg_ccn"),
        ("PR-changed Lizard avg. CCN", "ai_diff_lizard_avg_ccn", "human_diff_lizard_avg_ccn"),
        ("Snapshot Radon avg. CC", "ai_radon_avg_cc", "human_radon_avg_cc"),
        ("PR-changed Radon avg. CC", "ai_diff_radon_avg_cc", "human_diff_radon_avg_cc"),
        ("Substantive comments per pair", "ai_substantive_comments", "human_substantive_comments"),
    ],
    "ai_size": None,
    "hu_size": None,
    "seed": 42,
    "boot": 5000,
}


def z_wilcoxon(d: pd.Series) -> tuple[float, float]:
    d_nz = d[d != 0]
    if len(d_nz) < 5:
        return np.nan, np.nan
    res = stats.wilcoxon(d_nz, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def main() -> None:
    c = CONFIG
    df = pd.read_csv(c["csv"])
    rng = np.random.default_rng(c["seed"])

    ai_dt = pd.to_datetime(df[c["ai_date"]], utc=True, errors="coerce")
    hu_dt = pd.to_datetime(df[c["hu_date"]], utc=True, errors="coerce")
    gap = (ai_dt - hu_dt).dt.days.abs()

    valid_gap = gap.dropna()
    q25, q75 = valid_gap.quantile([0.25, 0.75]).tolist()
    print(
        f"Date gap (days): n={len(valid_gap)}, median={valid_gap.median():.2f}, "
        f"IQR=[{q25:.2f}, {q75:.2f}], share <=90d={(valid_gap <= 90).mean():.4f}"
    )

    if c["ai_size"] and c["hu_size"]:
        rel = (df[c["ai_size"]] - df[c["hu_size"]]).abs() / df[[c["ai_size"], c["hu_size"]]].max(axis=1)
        print(f"Relative size gap: median={rel.median():.4f}, share <=0.25={(rel <= 0.25).mean():.4f}")

    repo_counts = df.groupby(c["repo"]).size()
    print("Pairs per repository:\n", repo_counts.describe())

    for label, a, h in c["outcomes"]:
        sub = df.dropna(subset=[a, h]).copy()
        sub["d"] = sub[a] - sub[h]
        print(f"\n== {label} (n={len(sub)}, repos={sub[c['repo']].nunique()}) ==")

        _, p_pair = z_wilcoxon(sub["d"])
        print(f"  Pair-level Wilcoxon p: {p_pair:.6f}")

        rep_means = sub.groupby(c["repo"])["d"].mean()
        _, p_repo = z_wilcoxon(rep_means)
        print(f"  Repository-level mean diff Wilcoxon p (n_repos={len(rep_means)}): {p_repo:.6f}")

        groups = {r: g["d"].to_numpy() for r, g in sub.groupby(c["repo"])}
        keys = list(groups.keys())
        boot_meds = [
            np.median(np.concatenate([groups[k] for k in rng.choice(keys, size=len(keys), replace=True)]))
            for _ in range(c["boot"])
        ]
        ci_low, ci_high = np.percentile(boot_meds, [2.5, 97.5])
        print(
            f"  Sample median diff={np.median(sub['d']):.4f}, "
            f"Cluster-bootstrap 95% CI=[{ci_low:.4f}, {ci_high:.4f}]"
        )

        one_per_repo = sub.groupby(c["repo"], group_keys=False).sample(1, random_state=c["seed"])
        _, p_one = z_wilcoxon(one_per_repo["d"])
        print(f"  One random pair per repo Wilcoxon p (n={len(one_per_repo)}): {p_one:.6f}")

        near = sub[gap.loc[sub.index] <= 90]
        _, p_near = z_wilcoxon(near["d"])
        print(f"  Date gap <=90 days Wilcoxon p (n={len(near)}): {p_near:.6f}")


if __name__ == "__main__":
    main()
