# AI vs. Human PR Maintainability Study Summary (Complete & Synced)

- **Total Matched Pairs:** 400
- **Cloned Pairs (`clone_ok`):** 328

## Paired Quantitative Comparisons & Effect Sizes

| Metric | N (Non-zero) | AI Mean / Median | Human Mean / Median | AI - Human Mean | HL Diff | Rank-Biserial r | AI > / == / < Human | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 180-Day Repo Commits | 328 (156) | 880.7104 / 279.5 | 942.4787 / 312.0 | -61.7683 | 29.5 | 0.1741 | 110 / 172 / 46 | 0.058796 |
| Snapshot Radon Avg CC | 124 (38) | 3.5455 / 2.956 | 3.5167 / 2.874 | 0.0288 | -0.0715 | -0.112 | 17 / 86 / 21 | 0.547178 |
| Snapshot Lizard Avg CCN | 301 (121) | 2.9659 / 2.572 | 3.02 / 2.598 | -0.0542 | -0.037 | -0.2015 | 49 / 180 / 72 | 0.054781 |
| PR-Changed Files Radon Avg CC | 67 (20) | 5.1926 / 3.933 | 5.4545 / 3.822 | -0.2619 | -0.2095 | -0.0857 | 9 / 47 / 11 | 0.736875 |
| PR-Changed Files Lizard Avg CCN | 194 (75) | 3.5803 / 2.914 | 3.8217 / 2.9275 | -0.2414 | 0.072 | -0.0772 | 38 / 119 / 37 | 0.561334 |
| Substantive Comments (All 400) | 400 (51) | 0.35 / 0.0 | 0.4625 / 0.0 | -0.1125 | 1.0 | 0.0211 | 30 / 349 / 21 | 1.0 |
| Substantive Comments (Active Pairs) | 57 (51) | 2.4561 / 1.0 | 3.2456 / 0.0 | -0.7895 | 1.0 | 0.0211 | 30 / 6 / 21 | 1.0 |

## Substantive Review Comments

- **Unique Substantive Comments Filtered:** 97622
- **Linked Substantive Comments:** 325 (AI: 140, Human: 185)
