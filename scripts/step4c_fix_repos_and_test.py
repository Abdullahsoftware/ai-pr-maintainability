import os
import re
import subprocess
from pathlib import Path
import pandas as pd

PROC_DIR = Path("data/processed")
TEST_DIR = Path("repos/_test_one")
TEST_DIR.mkdir(parents=True, exist_ok=True)

ai_prs = pd.read_parquet(PROC_DIR / "candidate_ai_prs.parquet")
pairs_df = pd.read_parquet(PROC_DIR / "matched_pairs.parquet")


def parse_owner_repo(val: str) -> str:
    if not val or pd.isna(val):
        return ""
    s = str(val).strip()
    # Match .../repos/{owner}/{repo} or github.com/{owner}/{repo}
    m = re.search(r"(?:github\.com/|/repos/)([^/\s?#]+/[^/\s?#]+)", s)
    if not m:
        return ""
    repo = m.group(1).removesuffix(".git").strip("/")
    parts = repo.split("/")
    if len(parts) == 2 and all(parts):
        return f"{parts[0]}/{parts[1]}"
    return ""


# Rebuild repo_full_name from candidate_ai_prs using ai_pr_index
fixed_repos = []
for _, row in pairs_df.iterrows():
    idx = row.get("ai_pr_index")
    repo = ""
    if idx in ai_prs.index:
        pr_row = ai_prs.loc[idx]
        for col in ["html_url", "repo_url", "url"]:
            if col in ai_prs.columns:
                repo = parse_owner_repo(pr_row.get(col))
                if repo:
                    break
    if not repo:
        repo = parse_owner_repo(row.get("repo_full_name"))
    fixed_repos.append(repo)

pairs_df = pairs_df.copy()
pairs_df["repo_full_name"] = fixed_repos
pairs_df.to_parquet(PROC_DIR / "matched_pairs.parquet", index=False)

valid_repos = [r for r in pairs_df["repo_full_name"].dropna().unique() if "/" in r]
print(f"Valid owner/repo count in matched_pairs: {len(valid_repos)}")
print("Sample valid repos:", valid_repos[:5])

if not valid_repos:
    raise RuntimeError("Still no full owner/repo found. Paste the URL sample output above.")

first_repo = valid_repos[0]
url = f"https://github.com/{first_repo}.git"
dest = TEST_DIR / first_repo.replace("/", "__")

env = os.environ.copy()
env["GIT_TERMINAL_PROMPT"] = "0"
env["GCM_INTERACTIVE"] = "never"

print("Testing clone for:", first_repo)
res = subprocess.run(
    [
        "git",
        "-c",
        "credential.interactive=never",
        "clone",
        "--filter=blob:none",
        "--no-checkout",
        url,
        str(dest),
    ],
    env=env,
    capture_output=True,
    text=True,
    timeout=120,
)
print("Return code:", res.returncode)
if res.returncode != 0:
    print("STDERR:\n", res.stderr[:500])
else:
    print("Clone succeeded at:", dest)