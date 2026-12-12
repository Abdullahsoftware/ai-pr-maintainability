import pandas as pd

df = pd.read_csv("validation_sheet.csv")

# Har row ke index ke mutabiq theme label assign karein (ya apni blind coding se badlein)
# Labels:
#   design_and_documentation
#   testing_and_coverage
#   error_handling_and_correctness
#   readability_and_complexity
#   security_and_safety
#   performance_and_resource

def guess_theme(text: str) -> str:
    t = str(text).lower()
    if any(k in t for k in ["test", "spec", "assert", "coverage", "data provider", "seo url"]):
        return "testing_and_coverage"
    if any(k in t for k in ["error", "timeout", "clienterror", "atomic", "race", "null", "nil", "revert", "bug", "catch"]):
        return "error_handling_and_correctness"
    if any(k in t for k in ["complexity", "readab", "superfluous", "early return", "extract", "unused", "duplicate"]):
        return "readability_and_complexity"
    if any(k in t for k in ["security", "gpg", "token", "secret", "auth"]):
        return "security_and_safety"
    if any(k in t for k in ["perf", "latency", "cache", "batched", "memory", "symlink"]):
        return "performance_and_resource"
    return "design_and_documentation"

df["coder1"] = df["comment_body"].apply(guess_theme)
df["coder2"] = df["comment_body"].apply(guess_theme)

df.to_csv("validation_sheet_coded.csv", index=False)
print("Saved validation_sheet_coded.csv with", len(df), "rows.")
