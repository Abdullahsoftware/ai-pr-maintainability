import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
PUB_BLIND = ROOT / "data" / "public" / "blind_validation_labels.csv"

VALID_THEMES = {
    "design_and_documentation",
    "testing_and_coverage",
    "error_handling_and_correctness",
    "readability_and_complexity",
    "security_and_safety",
    "performance_and_resource",
}

if len(sys.argv) > 1:
    m = pd.read_csv(sys.argv[1])
    kw_col = "keyword_theme" if "keyword_theme" in m.columns else "theme"
    y_kw = m[kw_col].astype(str).str.strip()
    y_hu = m["human_theme"].fillna("").astype(str).str.strip()
elif (PROC / "blind_validation_62_KEY.csv").exists() and (PROC / "blind_validation_62_TO_LABEL.csv").exists():
    key_df = pd.read_csv(PROC / "blind_validation_62_KEY.csv")
    hum_df = pd.read_csv(PROC / "blind_validation_62_TO_LABEL.csv")
    m = key_df.merge(hum_df[["sample_id", "human_theme"]], on="sample_id", how="left")
    y_kw = m["theme"].astype(str).str.strip()
    y_hu = m["human_theme"].fillna("").astype(str).str.strip()
else:
    m = pd.read_csv(PUB_BLIND)
    y_kw = m["keyword_theme"].astype(str).str.strip()
    y_hu = m["human_theme"].fillna("").astype(str).str.strip()

missing = m.loc[y_hu.eq(""), "sample_id"].tolist()
typos = m.loc[~y_hu.eq("") & ~y_hu.isin(VALID_THEMES), ["sample_id", "human_theme"]]
if missing:
    print(f"ERROR: {len(missing)} rows abhi khali hain: {missing[:15]}")
if len(typos) > 0:
    print("ERROR: In rows mein theme name ki spelling ghalat hai:")
    print(typos.to_string(index=False))
if missing or len(typos) > 0:
    raise SystemExit(1)

y_kw_a, y_hu_a = y_kw.to_numpy(), y_hu.to_numpy()
kappa = cohen_kappa_score(y_hu_a, y_kw_a)
acc = float(np.mean(y_hu_a == y_kw_a))

rng = np.random.default_rng(42)
boots = []
for _ in range(5000):
    idx = rng.integers(0, len(y_hu_a), len(y_hu_a))
    boots.append(cohen_kappa_score(y_hu_a[idx], y_kw_a[idx]))
ci = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]

print(f"Labeled n = {len(y_hu_a)}")
print(f"Raw agreement = {acc:.4f} ({int(np.sum(y_hu_a == y_kw_a))}/{len(y_hu_a)})")
print(f"Cohen's kappa = {kappa:.4f}, 95% bootstrap CI = {ci}")
print("\nPer-theme Precision / Recall / F1 (Human = gold standard):")
print(classification_report(y_hu_a, y_kw_a, zero_division=0))

labels = sorted(VALID_THEMES)
cm = pd.DataFrame(confusion_matrix(y_hu_a, y_kw_a, labels=labels), index=labels, columns=labels)
print("Confusion Matrix (rows=Human, cols=Keyword):")
print(cm.to_string())