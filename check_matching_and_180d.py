from pathlib import Path
import pandas as pd

root = Path(".")
keywords = ["180", "strict", "match", "wilcoxon", "commit", "merged", "date_diff", "size_diff"]

for p in sorted(root.rglob("*.py")):
    if p.name.startswith("check_"):
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if any(k in txt.lower() for k in ["180", "strict", "match", "wilcoxon", "commit"]):
        print("=== SCRIPT:", p, "===")
        for i, line in enumerate(txt.splitlines(), 1):
            if any(k in line.lower() for k in keywords):
                print(f"  {i}: {line}")

for f in sorted(root.rglob("*.parquet")) + sorted(root.rglob("*.csv")):
    if any(k in f.name.lower() for k in ["study", "pair", "comment", "summary"]):
        try:
            df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
            print("\n=== FILE:", f, "shape=", df.shape, "===")
            print("  columns:", list(df.columns))
            for col in df.columns:
                cl = col.lower()
                if "repo" in cl:
                    print(f"  unique {col} -> {df[col].nunique(dropna=True)}")
                if "strict" in cl or "match" in cl:
                    if df[col].nunique(dropna=True) <= 20:
                        print(f"  {col} counts -> {df[col].value_counts(dropna=False).to_dict()}")
        except Exception as e:
            print("  ERR:", f, e)
