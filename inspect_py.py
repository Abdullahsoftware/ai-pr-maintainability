from pathlib import Path

keys = ["180", "strict", "match", "commit", "merged", "date_diff", "size_diff", "wilcoxon"]
for p in sorted(Path(".").rglob("*.py")):
    if p.name in {"check_matching_and_180d.py", "check_comments_wilcoxon.py", "run_step2.py"}:
        continue
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    hits = [(i, l) for i, l in enumerate(lines, 1) if any(k in l.lower() for k in keys)]
    if hits:
        print(f"=== {p} ===")
        for i, l in hits[:35]:
            print(f"  {i}: {l}")
