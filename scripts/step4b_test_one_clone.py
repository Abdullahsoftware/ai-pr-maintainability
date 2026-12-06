import os
import subprocess
from pathlib import Path
import pandas as pd

PROC_DIR = Path("data/processed")
TEST_DIR = Path("repos/_test_one")
TEST_DIR.mkdir(parents=True, exist_ok=True)

pairs_df = pd.read_parquet(PROC_DIR / "matched_pairs.parquet")

# Keep clean 'owner/repo' entries (exclude 'repos/...' prefix artifacts)
valid_repos = []
for r in pairs_df["repo_full_name"].dropna().astype(str):
    clean = r.strip().strip("/")
    parts = clean.split("/")
    if len(parts) == 2 and parts[0] != "repos" and all(parts):
        valid_repos.append(clean)

if not valid_repos:
    raise RuntimeError("No valid owner/repo found in matched_pairs.parquet")

first_repo = valid_repos[0]
url = f"https://github.com/{first_repo}.git"
dest = TEST_DIR / first_repo.replace("/", "__")

env = os.environ.copy()
env["GIT_TERMINAL_PROMPT"] = "0"
env["GCM_INTERACTIVE"] = "never"

print("Testing repo:", first_repo)
print("URL:", url)

try:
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
    print("STDOUT:\n", res.stdout)
    print("STDERR:\n", res.stderr)
except subprocess.TimeoutExpired:
    print("Timed out after 120s.")