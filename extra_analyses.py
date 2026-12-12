"""Extra analyses for the AI-vs-human PR study.

Examples:
  python extra_analyses.py cluster --csv data/processed/final_study_dataset.csv \
      --repo repo_full_name --ai ai_repo_commits_180d --human human_repo_commits_180d --log1p

  python extra_analyses.py sample --csv data/processed/comments_linked.csv \
      --text comment_text --theme theme --n 100 --out validation_sheet.csv

  python extra_analyses.py kappa --csv validation_sheet_coded.csv --a coder1 --b coder2

Requires: pandas numpy scipy statsmodels scikit-learn
"""
import argparse
import numpy as np
import pandas as pd


def cluster_analysis(args):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    df = pd.read_csv(args.csv)
    df = df[[args.repo, args.ai, args.human]].dropna().copy()
    df.columns = ["repo", "ai", "human"]

    if args.log1p:
        if (df["ai"] < 0).any() or (df["human"] < 0).any():
            raise ValueError("log1p requires non-negative ai and human values.")
        df["diff"] = np.log1p(df["ai"]) - np.log1p(df["human"])
        metric_label = "log1p(ai) - log1p(human)"
    else:
        df["diff"] = df["ai"] - df["human"]
        metric_label = "ai - human"

    n_pairs = len(df)
    n_repos = df["repo"].nunique()
    print(f"metric={metric_label} | pairs={n_pairs} | repos={n_repos} | mean_diff={df['diff'].mean():.4f}")

    # 1) Cluster bootstrap over repositories
    rng = np.random.default_rng(args.seed)
    groups = [g["diff"].to_numpy() for _, g in df.groupby("repo")]
    n_groups = len(groups)
    boots = np.empty(args.boot, dtype=float)
    for i in range(args.boot):
        idx = rng.integers(0, n_groups, size=n_groups)
        boots[i] = np.concatenate([groups[j] for j in idx]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"Cluster bootstrap ({args.boot} resamples, seed={args.seed}) 95% CI: [{lo:.4f}, {hi:.4f}]")

    # 2) GEE with exchangeable correlation and robust SE
    gee = smf.gee(
        "diff ~ 1",
        groups="repo",
        data=df,
        cov_struct=sm.cov_struct.Exchangeable(),
        family=sm.families.Gaussian(),
    ).fit()
    print(
        f"GEE intercept={gee.params['Intercept']:.4f}, "
        f"robust_SE={gee.bse['Intercept']:.4f}, p={gee.pvalues['Intercept']:.4g}"
    )

    # 3) Random-intercept mixed model
    try:
        mm = smf.mixedlm("diff ~ 1", data=df, groups=df["repo"]).fit(reml=True)
        print(f"MixedLM intercept={mm.params['Intercept']:.4f}, p={mm.pvalues['Intercept']:.4g}")
    except Exception as exc:
        print(f"MixedLM failed: {exc}")


def make_sample(args):
    df = pd.read_csv(args.csv)
    if args.text not in df.columns or args.theme not in df.columns:
        raise KeyError(f"Columns not found. Available columns: {list(df.columns)}")

    sub = df.dropna(subset=[args.text, args.theme]).copy()
    themes = sub[args.theme].unique()
    per = max(1, args.n // max(1, len(themes)))

    parts = []
    for _, g in sub.groupby(args.theme):
        parts.append(g.sample(n=min(len(g), per), random_state=args.seed))

    sampled = pd.concat(parts, ignore_index=False)
    if len(sampled) > args.n:
        sampled = sampled.sample(n=args.n, random_state=args.seed)
    sampled = sampled.sample(frac=1.0, random_state=args.seed)

    sheet = sampled[[args.text]].copy()
    sheet["coder1"] = ""
    sheet["coder2"] = ""
    sheet.to_csv(args.out, index=True)

    key_path = args.out[:-4] + "_key.csv" if args.out.lower().endswith(".csv") else args.out + "_key.csv"
    sampled.to_csv(key_path, index=True)
    print(f"Wrote {len(sheet)} comments to {args.out} and blind key to {key_path}")


def kappa(args):
    from sklearn.metrics import cohen_kappa_score

    df = pd.read_csv(args.csv).dropna(subset=[args.a, args.b])
    if len(df) == 0:
        raise ValueError("No non-empty coded rows found.")
    k = cohen_kappa_score(df[args.a].astype(str), df[args.b].astype(str))
    agree = (df[args.a].astype(str) == df[args.b].astype(str)).mean()
    print(f"n={len(df)} | agreement={agree:.3f} | Cohen_kappa={k:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cluster")
    c.add_argument("--csv", required=True)
    c.add_argument("--repo", required=True)
    c.add_argument("--ai", required=True)
    c.add_argument("--human", required=True)
    c.add_argument("--log1p", action="store_true")
    c.add_argument("--boot", type=int, default=5000)
    c.add_argument("--seed", type=int, default=42)
    c.set_defaults(fn=cluster_analysis)

    s = sub.add_parser("sample")
    s.add_argument("--csv", required=True)
    s.add_argument("--text", required=True)
    s.add_argument("--theme", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", default="validation_sheet.csv")
    s.set_defaults(fn=make_sample)

    k = sub.add_parser("kappa")
    k.add_argument("--csv", required=True)
    k.add_argument("--a", required=True)
    k.add_argument("--b", required=True)
    k.set_defaults(fn=kappa)

    args = p.parse_args()
    args.fn(args)
