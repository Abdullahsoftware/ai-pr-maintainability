import importlib.util
import os
import re
import shutil
import subprocess
from datetime import timedelta
from pathlib import Path
import pandas as pd

PROC_DIR = Path("data/processed")
REPOS_DIR = Path("repos")
REPOS_DIR.mkdir(parents=True, exist_ok=True)

CLONE_TIMEOUT_SEC = 45
CHECKPOINT_EVERY = 10


def has_tool(name: str) -> bool:
    return shutil.which(name) is not None or importlib.util.find_spec(name) is not None


def git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    return env


def run_git(args: list[str], cwd: Path | None = None, timeout: int = 45) -> tuple[bool, str]:
    try:
        res = subprocess.run(
            ["git", "-c", "credential.interactive=never", *args],
            cwd=str(cwd) if cwd else None,
            env=git_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode == 0:
            return True, res.stdout.strip()
        return False, (res.stderr or res.stdout).strip()[:250]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as err:
        return False, str(err)[:250]


def normalize_repo(raw: str) -> str:
    if not raw or pd.isna(raw):
        return ""
    s = str(raw).strip().strip("/")
    s = re.sub(r"^(?:repos/)+", "", s)
    parts = s.split("/")
    if len(parts) == 2 and all(parts):
        return f"{parts[0]}/{parts[1]}"
    return ""


def clone_blobless(repo_full_name: str) -> tuple[bool, Path, str]:
    safe_name = repo_full_name.replace("/", "__")
    dest = REPOS_DIR / safe_name

    if (dest / ".git").exists():
        return True, dest, "already_cloned"

    # Clean up partial folder if a previous clone timed out or failed
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)

    url = f"https://github.com/{repo_full_name}.git"
    ok, msg = run_git(
        ["clone", "--filter=blob:none", "--no-checkout", url, str(dest)],
        timeout=CLONE_TIMEOUT_SEC,
    )
    if not ok:
        shutil.rmtree(dest, ignore_errors=True)
        return False, dest, msg or "clone_failed"
    return True, dest, "cloned"


def get_commit_before_time(repo_dir: Path, iso_ts: str | None) -> str | None:
    if not iso_ts or pd.isna(iso_ts):
        return None
    ts_str = str(iso_ts).strip()
    if not ts_str:
        return None
    ok, out = run_git(["rev-list", "-n", "1", f"--before={ts_str}", "--all"], cwd=repo_dir, timeout=20)
    if ok and out:
        return out.splitlines()[0].strip()
    return None


def compute_180d_commits(repo_dir: Path, iso_ts: str | None) -> int | None:
    if not iso_ts or pd.isna(iso_ts):
        return None
    dt = pd.to_datetime(iso_ts, errors="coerce", utc=True)
    if pd.isna(dt):
        return None
    start_str = dt.isoformat()
    end_str = (dt + timedelta(days=180)).isoformat()
    ok, out = run_git(
        ["rev-list", "--count", f"--since={start_str}", f"--until={end_str}", "--all"],
        cwd=repo_dir,
        timeout=20,
    )
    if ok and out.isdigit():
        return int(out)
    return None


def save_metrics(pairs_df: pd.DataFrame, clone_status: dict[str, tuple[bool, Path, str]]) -> pd.DataFrame:
    records = []
    for _, row in pairs_df.iterrows():
        repo = row["repo_clean"]
        if not repo or repo not in clone_status:
            records.append(
                {
                    "pair_id": row["pair_id"],
                    "repo_full_name": row["repo_full_name"],
                    "clone_ok": False,
                    "clone_status": "pending_or_invalid",
                    "ai_commit_before_merge": None,
                    "human_commit_before_merge": None,
                    "ai_repo_commits_180d": None,
                    "human_repo_commits_180d": None,
                }
            )
            continue

        ok, repo_dir, c_msg = clone_status[repo]
        ai_commit = get_commit_before_time(repo_dir, row.get("ai_merged_at")) if ok else None
        hu_commit = get_commit_before_time(repo_dir, row.get("human_merged_at")) if ok else None
        ai_180d = compute_180d_commits(repo_dir, row.get("ai_merged_at")) if ok else None
        hu_180d = compute_180d_commits(repo_dir, row.get("human_merged_at")) if ok else None

        records.append(
            {
                "pair_id": row["pair_id"],
                "repo_full_name": repo,
                "clone_ok": ok,
                "clone_status": c_msg,
                "ai_commit_before_merge": ai_commit,
                "human_commit_before_merge": hu_commit,
                "ai_repo_commits_180d": ai_180d,
                "human_repo_commits_180d": hu_180d,
            }
        )

    out_df = pd.DataFrame(records)
    out_df.to_parquet(PROC_DIR / "pair_metrics.parquet", index=False)
    out_df.to_csv(PROC_DIR / "pair_metrics.csv", index=False)
    return out_df


def main():
    pairs_path = PROC_DIR / "matched_pairs.parquet"
    if not pairs_path.exists():
        raise FileNotFoundError("matched_pairs.parquet not found.")

    pairs_df = pd.read_parquet(pairs_path).copy()
    pairs_df["repo_clean"] = pairs_df["repo_full_name"].apply(normalize_repo)

    has_radon = has_tool("radon")
    has_lizard = has_tool("lizard")
    has_pmd = has_tool("pmd")

    print(
        f"Loaded {len(pairs_df)} pairs | valid clean repos: "
        f"{pairs_df['repo_clean'].replace('', pd.NA).dropna().nunique()}"
    )
    print(f"Tools detected -> radon: {has_radon} | lizard: {has_lizard} | pmd: {has_pmd}")

    unique_repos = [r for r in pairs_df["repo_clean"].dropna().unique() if r]
    clone_status: dict[str, tuple[bool, Path, str]] = {}

    for i, repo in enumerate(unique_repos, start=1):
        ok, dest, msg = clone_blobless(repo)
        clone_status[repo] = (ok, dest, msg)

        if i % CHECKPOINT_EVERY == 0 or i == len(unique_repos):
            ready = sum(1 for v in clone_status.values() if v[0])
            save_metrics(pairs_df, clone_status)
            print(f"[Progress] {i}/{len(unique_repos)} repos | {ready} cloned | checkpoint saved")

    out_df = save_metrics(pairs_df, clone_status)
    valid_pairs = int(out_df["clone_ok"].sum())
    print(f"[DONE] Saved pair_metrics ({len(out_df)} rows, clone_ok={valid_pairs}/{len(out_df)})")


if __name__ == "__main__":
    main()