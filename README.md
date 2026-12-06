# AI vs. Human Pull Request Maintainability Study

An empirical study comparing maintainability indicators between AI-authored and human-authored pull requests using matched pairs from `hao-li/AIDev`.

## Key Highlights
- **Matched Pairs:** 400 total pairs (328 successfully cloned repositories)
- **Complexity Metrics:** Lizard CCN and Radon CC across repository snapshots and PR-modified files (`git diff`)
- **Repository Activity:** 180-day repository commit counts
- **Code Review Analysis:** 325 linked substantive review comments (AI: 140, Human: 185) across 57 active pairs
- **Statistical Tests:** Wilcoxon signed-rank test, rank-biserial correlation ($r$), and Hodges--Lehmann non-zero difference

## Project Structure
- `fix_comments_and_reports.py` — Parses PR URLs, filters substantive review comments, and syncs study outputs
- `refine_stats_and_comments.py` — Computes effect sizes, active-pair stats, and review comment summaries
- `run_pr_diff_complexity_and_sync.py` — Extracts PR-modified file complexity and updates reports
- `make_all_study_plots.py` — Generates study charts in `figures/`
- `study_report.tex` — Complete LaTeX report covering methodology, findings, limitations, and threats to validity