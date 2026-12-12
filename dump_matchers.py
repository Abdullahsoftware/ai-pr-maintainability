from pathlib import Path

for name in ["step3b_match_pairs_and_comments.py", "step3d_diverse_pairs_and_comments.py", "step3f_link_common_repos.py", "step3g_overlap_match.py"]:
    p = Path("scripts") / name
    if p.exists():
        print(f"================ {p} ================")
        for idx, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if idx <= 160:
                print(f"{idx:3d}: {line}")
