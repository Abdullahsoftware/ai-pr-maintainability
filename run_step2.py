import pandas as pd
from scipy import stats

df = pd.read_csv("data/processed/final_study_dataset.csv")
diff = df["ai_substantive_comments"] - df["human_substantive_comments"]
nz = diff[diff != 0]

wins = int((diff > 0).sum())
losses = int((diff < 0).sum())
ties = int((diff == 0).sum())

w_all_stat, w_all_p = stats.wilcoxon(diff, alternative="two-sided")
w_nz_stat, w_nz_p = stats.wilcoxon(nz, alternative="two-sided")
sign_p = stats.binomtest(max(wins, losses), n=wins + losses, p=0.5, alternative="two-sided").pvalue
r_rb = (wins - losses) / (wins + losses)

print(f"total={len(df)}, nz={len(nz)}, wins={wins}, losses={losses}, ties={ties}, r_rb={r_rb:.4f}")
print(f"wilcoxon(all, incl zero) stat={w_all_stat}, p={w_all_p:.6f}")
print(f"wilcoxon(nz only)       stat={w_nz_stat}, p={w_nz_p:.6f}")
print(f"two-sided sign test p   ={sign_p:.6f}")
