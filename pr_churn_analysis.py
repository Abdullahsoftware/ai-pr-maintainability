"""Compute line survival / churn on local clones between before-merge commits and post-merge window."""
import argparse
import os
import subprocess
from datetime import timedelta
import numpy as np
import pandas as pd


def find_repo_dir(clones_root: str, repo_full_name: str) -> str | None:
    if pd.isna(repo_full_name):
        return None
    s = str(repo_full_name).strip()
    candidates = [
        os.path.join(clones_root, s),
        os.path.join(clones_root, s.replace("/", "__")),
        os.path.join(clones_root, s.replace("/", "_")),
        os.path.join(clones_root, s.split("/")[-1]),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, ".git")):
            return c
    return None


def run_git(repo_dir: str, args_list: list[str], timeout: int = 30) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", repo_dir] + args_list,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if res.returncode != 0:
            return None
        return res.stdout
    except Exception:
        return None


def commit_exists(repo_dir: str, sha) -> str | None:
    if sha is None or pd.isna(sha) or not str(sha).strip():
        return None
    out = run_git(repo_dir, ["rev-parse", "--verify", f"{str(sha).strip()}^{{commit}}"])
    return out.strip().lower() if out else None


def resolve_target_rev(repo_dir: str, merged_at, days: int) -> str:
    if pd.notna(merged_at) and str(merged_at).strip():
        ts = pd.to_datetime(merged_at, utc=True, errors="coerce")
        if pd.notna(ts):
            target_dt = (ts + timedelta(days=days)).isoformat()
            rev = run_git(repo_dir, ["rev-list", "-n", "1", f"--before={target_dt}", "HEAD"])
            if rev and rev.strip():
                return rev.strip()
    return "HEAD"


def survival_between(repo_dir: str, base_sha: str, target_sha: str) -> tuple[int, int, float]:
    rev_out = run_git(repo_dir, ["rev-list", f"{base_sha}..{target_sha}"])
    if not rev_out:
        return (0, 0, np.nan)
    post_commits = {x.strip().lower() for x in rev_out.splitlines() if x.strip()}
    if not post_commits:
        return (0, 0, np.nan)

    diff_out = run_git(repo_dir, ["diff", "--unified=0", "--no-renames", f"{base_sha}..{target_sha}"])
    if not diff_out:
        return (0, 0, np.nan)

    current_file = None
    added_lines: dict[str, set[int]] = {}
    for line in diff_out.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
        elif line.startswith("@@ ") and current_file:
            parts = line.split(" ")
            plus_part = next((p for p in parts if p.startswith("+")), None)
            if plus_part:
                spec = plus_part[1:]
                if "," in spec:
                    s_str, c_str = spec.split(",", 1)
                    start, cnt = int(s_str), int(c_str)
                else:
                    start, cnt = int(spec), 1
                if cnt > 0:
                    added_lines.setdefault(current_file, set()).update(range(start, start + cnt))

    total_added = sum(len(v) for v in added_lines.values())
    if total_added == 0:
        return (0, 0, np.nan)

    survived = 0
    for rel_path, line_nums in added_lines.items():
        blame_out = run_git(repo_dir, ["blame", "--porcelain", "-M", target_sha, "--", rel_path], timeout=45)
        if not blame_out:
            continue
        cur_commit = None
        final_line = None
        blamed_map: dict[int, str] = {}
        for bline in blame_out.splitlines():
            toks = bline.split()
            if len(toks) >= 3 and len(toks[0]) in (40, 64) and all(c in "0123456789abcdef" for c in toks[0].lower()):
                cur_commit = toks[0].lower()
                final_line = int(toks[2])
            elif bline.startswith("\t") and final_line is not None and cur_commit is not None:
                blamed_map[final_line] = cur_commit
                cur_commit = None
                final_line = None

        for ln in line_nums:
            if blamed_map.get(ln) in post_commits:
                survived += 1

    return (total_added, survived, survived / total_added)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/processed/final_study_dataset.csv")
    ap.add_argument("--clones-dir", default="repos")
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--out", default="data/processed/pr_churn_180d.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    rows = []
    for idx, r in df.iterrows():
        repo_name = r.get("repo_full_name")
        repo_dir = find_repo_dir(args.clones_dir, repo_name)
        rec = {
            "row_idx": idx,
            "pair_id": r.get("pair_id", idx),
            "repo_full_name": repo_name,
            "clone_found": bool(repo_dir),
            "ai_base_found": False,
            "human_base_found": False,
            f"ai_survival_ratio_{args.days}d": np.nan,
            f"human_survival_ratio_{args.days}d": np.nan,
        }
        if repo_dir:
            for side in ["ai", "human"]:
                b_sha = commit_exists(repo_dir, r.get(f"{side}_commit_before_merge"))
                rec[f"{side}_base_found"] = bool(b_sha)
                if b_sha:
                    t_rev = resolve_target_rev(repo_dir, r.get(f"{side}_merged_at"), args.days)
                    _, _, ratio = survival_between(repo_dir, b_sha, t_rev)
                    rec[f"{side}_survival_ratio_{args.days}d"] = ratio
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False)
    ai_ok = out_df[f"ai_survival_ratio_{args.days}d"].notna().sum()
    hu_ok = out_df[f"human_survival_ratio_{args.days}d"].notna().sum()
    valid = out_df.dropna(subset=[f"ai_survival_ratio_{args.days}d", f"human_survival_ratio_{args.days}d"])
    print(
        f"Saved {len(out_df)} rows | clones={out_df['clone_found'].sum()} | "
        f"ai_valid={ai_ok} | human_valid={hu_ok} | both_valid={len(valid)}"
    )
    if len(valid) > 0:
        ai_s = valid[f"ai_survival_ratio_{args.days}d"]
        hu_s = valid[f"human_survival_ratio_{args.days}d"]
        print(f"AI survival median={ai_s.median():.4f}, mean={ai_s.mean():.4f} | Human survival median={hu_s.median():.4f}, mean={hu_s.mean():.4f}")


if __name__ == "__main__":
    main()
