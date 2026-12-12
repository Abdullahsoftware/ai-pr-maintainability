import pandas as pd

df = pd.read_csv("data/processed/final_study_dataset.csv")
d = (df["ai_substantive_comments"] - df["human_substantive_comments"]).dropna()
nz = d[d != 0]
ranks = nz.abs().rank()
t_pos = ranks[nz > 0].sum()
t_neg = ranks[nz < 0].sum()
r_rb = (t_pos - t_neg) / (t_pos + t_neg) if (t_pos + t_neg) > 0 else float("nan")
print(f"n_nz={len(nz)}, T+={t_pos}, T-={t_neg}, r_rb={r_rb:.4f}")
