import os
import subprocess
import tempfile
from pathlib import Path
import lizard
import pandas as pd
from radon.complexity import cc_visit

PROC_DIR = Path("data/processed")
REPOS_DIR = Path("repos")

MAX_FILES_PER_SNAPSHOT = 80
CMD_TIMEOUT_SEC = 15
CHECKPOINT_EVERY = 50


def git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    return env


def run_git_bytes(args: list[str], cwd: Path, timeout: int = CMD_TIMEOUT_SEC) -> tuple[bool, bytes]:
    try:
        res = subprocess.run(
            ["git", "-c", "credential.interactive=never", *args],
            cwd=str(cwd),
            env=git_env(),
            capture_output=True,
            timeout=timeout,
        )
        if res.returncode == 0:
            return True, res.stdout
        err_bytes = res.stderr or res.stdout or b""
        return False, err_bytes[:200]
    except Exception as err:
        return False, str(err).encode("utf-8", errors="replace")[:200]


def run_git_text(args: list[str], cwd: Path, timeout: int = CMD_TIMEOUT_SEC) -> tuple[bool, str]:
    ok, raw = run_git_bytes(args, cwd=cwd, timeout=timeout)
    return ok, raw.decode("utf-8", errors="replace")


def list_files_at_commit(repo_dir: Path, commit_sha: str, exts: tuple[str, ...]) -> list[str]:
    ok, out = run_git_text(["ls-tree", "-r", "--name-only", commit_sha], cwd=repo_dir, timeout=20)
    if not ok or not out:
        f_ok, _ = run_git_text(
            ["fetch", "--filter=blob:none", "--depth=1", "origin", commit_sha],
            cwd=repo_dir,
            timeout=25,
        )
        if f_ok:
            ok, out = run_git_text(["ls-tree", "-r", "--name-only", commit_sha], cwd=repo_dir, timeout=20)
    if not ok or not out:
        return []
    files = [line.strip() for line in out.splitlines() if line.strip().lower().endswith(exts)]
    return files[:MAX_FILES_PER_SNAPSHOT]


def read_blob_text_at_commit(repo_dir: Path, commit_sha: str, rel_path: str) -> str | None:
    ok, raw = run_git_bytes(["show", f"{commit_sha}:{rel_path}"], cwd=repo_dir, timeout=CMD_TIMEOUT_SEC)
    if not ok or not raw:
        run_git_bytes(["fetch", "--filter=blob:none", "origin", commit_sha], cwd=repo_dir, timeout=20)
        ok, raw = run_git_bytes(["show", f"{commit_sha}:{rel_path}"], cwd=repo_dir, timeout=CMD_TIMEOUT_SEC)
    if not ok or not raw or b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def compute_snapshot_complexity(repo_dir: Path, commit_sha: str | None) -> tuple[float | None, float | None]:
    if not commit_sha or not (repo_dir / ".git").exists():
        return None, None

    code_exts = (".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".cpp", ".c", ".cs")
    files = list_files_at_commit(repo_dir, commit_sha, code_exts)
    if not files:
        return None, None

    radon_scores: list[float] = []
    lizard_ccns: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i, rel_path in enumerate(files):
            text = read_blob_text_at_commit(repo_dir, commit_sha, rel_path)
            if not text:
                continue

            ext = Path(rel_path).suffix.lower() or ".txt"
            temp_file = tmp_path / f"f_{i}{ext}"
            temp_file.write_text(text, encoding="utf-8", errors="replace")

            try:
                analysis = lizard.analyze_file(str(temp_file))
                for fn in analysis.function_list:
                    if getattr(fn, "cyclomatic_complexity", None) is not None:
                        lizard_ccns.append(float(fn.cyclomatic_complexity))
            except Exception:
                pass

            if ext == ".py":
                try:
                    blocks = cc_visit(text)
                    for b in blocks:
                        if getattr(b, "complexity", None) is not None:
                            radon_scores.append(float(b.complexity))
                except Exception:
                    pass

    avg_radon = round(sum(radon_scores) / len(radon_scores), 3) if radon_scores else None
    avg_lizard = round(sum(lizard_ccns) / len(lizard_ccns), 3) if lizard_ccns else None
    return avg_radon, avg_lizard


def save_full(
    df: pd.DataFrame,
    ai_radon: list[float | None],
    hu_radon: list[float | None],
    ai_lizard: list[float | None],
    hu_lizard: list[float | None],
) -> None:
    n = len(df)
    out = df.copy()
    out["ai_radon_avg_cc"] = ai_radon + [None] * (n - len(ai_radon))
    out["human_radon_avg_cc"] = hu_radon + [None] * (n - len(hu_radon))
    out["delta_radon_cc"] = out["ai_radon_avg_cc"] - out["human_radon_avg_cc"]

    out["ai_lizard_avg_ccn"] = ai_lizard + [None] * (n - len(ai_lizard))
    out["human_lizard_avg_ccn"] = hu_lizard + [None] * (n - len(hu_lizard))
    out["delta_lizard_ccn"] = out["ai_lizard_avg_ccn"] - out["human_lizard_avg_ccn"]

    out.to_parquet(PROC_DIR / "pair_metrics_full.parquet", index=False)
    out.to_csv(PROC_DIR / "pair_metrics_full.csv", index=False)


def main():
    metrics_path = PROC_DIR / "pair_metrics.parquet"
    if not metrics_path.exists():
        raise FileNotFoundError("pair_metrics.parquet not found.")

    df = pd.read_parquet(metrics_path).copy()
    print(f"Loaded {len(df)} rows | clone_ok={int(df['clone_ok'].sum())}")

    ai_radon, hu_radon = [], []
    ai_lizard, hu_lizard = [], []

    for idx, row in df.iterrows():
        if not row.get("clone_ok"):
            ai_radon.append(None)
            hu_radon.append(None)
            ai_lizard.append(None)
            hu_lizard.append(None)
            continue

        repo_dir = REPOS_DIR / str(row["repo_full_name"]).replace("/", "__")
        ai_sha = row.get("ai_commit_before_merge")
        hu_sha = row.get("human_commit_before_merge")

        r_ai, l_ai = compute_snapshot_complexity(repo_dir, ai_sha)
        r_hu, l_hu = compute_snapshot_complexity(repo_dir, hu_sha)

        ai_radon.append(r_ai)
        hu_radon.append(r_hu)
        ai_lizard.append(l_ai)
        hu_lizard.append(l_hu)

        step_num = idx + 1
        if step_num % CHECKPOINT_EVERY == 0 or step_num == len(df):
            save_full(df, ai_radon, hu_radon, ai_lizard, hu_lizard)
            print(
                f"[Complexity progress] {step_num}/{len(df)} | "
                f"radon_ai={sum(x is not None for x in ai_radon)} | "
                f"lizard_ai={sum(x is not None for x in ai_lizard)} | checkpoint saved"
            )

    save_full(df, ai_radon, hu_radon, ai_lizard, hu_lizard)
    print("[DONE] Saved pair_metrics_full.parquet and pair_metrics_full.csv")


if __name__ == "__main__":
    main()