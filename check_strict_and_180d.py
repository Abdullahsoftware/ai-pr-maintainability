from pathlib import Path
import pandas as pd

for p in ["scripts/step3f_link_common_repos.py", "scripts/step3g_overlap_match.py", "scripts/step4_clone_and_metrics.py"]:
    path = Path(p)
    if path.exists():
        print(f"=== {p} ===")
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        start = 80 if "step4" in p else 55
        end = 115 if "step4" in p else 135
        for idx in range(start, min(end, len(lines) + 1)):
            print(f"{idx}: {lines[idx-1]}")

for f in ["data/processed/matched_pairs.parquet", "data/processed/final_study_dataset.csv"]:
    p = Path(f)
    if p.exists():
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        print(f"\n=== {f} cols ===")
        print(list(df.columns))
        for col in df.columns:
            if any(k in col.lower() for k in ["strict", "match", "diff", "overlap", "repo"]):
                print(f"  {col}: nunique={df[col].nunique(dropna=True)}, sample={df[col].dropna().head(3).tolist()}")
