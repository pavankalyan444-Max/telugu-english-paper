# validate_manual_verification.py
# Place in project root: C:\Users\gchat\OneDrive\Desktop\telugu-English research\
# Run from PowerShell:
#   cd "C:\Users\gchat\OneDrive\Desktop\telugu-English research"
#   python validate_manual_verification.py
#
# This script:
#   - Reads the v3 completed manual-verification CSV (read-only)
#   - Checks required columns, decision values, empty notes, duplicates,
#     pair-level consistency, and broken note references
#   - Writes a timestamped JSON validation report to experiments/reports/
#   - Does NOT modify the input CSV

import pandas as pd
import json
import re
from pathlib import Path
from datetime import datetime, timezone

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS = PROJECT_ROOT / "experiments" / "reports"

# Hard-coded to v3 (the acceptable final annotation file)
CSV_PATH = REPORTS / "EXP003_03_20261221_175950_UTC_manual_verification_completed-v3.csv"

# Fallback: if the exact name is missing, pick the last matching *_completed*.csv
if not CSV_PATH.exists():
    candidates = sorted(REPORTS.glob("EXP003_03_*_manual_verification_completed*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No manual verification CSV found in {REPORTS}. "
            f"Expected: {CSV_PATH.name}"
        )
    CSV_PATH = candidates[-1]
    print(f"[WARN] Exact v3 filename not found. Using: {CSV_PATH.name}")

print(f"[INFO] Reading: {CSV_PATH}")

# ----------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------
df = pd.read_csv(CSV_PATH, dtype=str).fillna("")
n_rows = len(df)
n_pairs = df["pair_id"].nunique() if "pair_id" in df.columns else 0

ALLOWED = {"Yes", "No", "Uncertain"}
REQUIRED_COLS = [
    "pair_id", "word_1", "word_2",
    "sentence", "sentiment_label",
    "equivalent_spelling", "review_notes",
]

issues = []

# ----------------------------------------------------------------------
# 1. Required columns present
# ----------------------------------------------------------------------
for c in REQUIRED_COLS:
    if c not in df.columns:
        issues.append(f"Missing required column: {c}")

# Stop early if critical columns are missing
if any(c not in df.columns for c in ["equivalent_spelling", "review_notes"]):
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "csv_path": str(CSV_PATH),
        "n_rows": n_rows,
        "n_pairs": n_pairs,
        "issues": issues,
        "passed": False,
    }
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
    out = REPORTS / f"EXP003_04_{ts}_manual_verification_validation.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {out}")
    raise SystemExit(1)

# ----------------------------------------------------------------------
# 2. Invalid decision values
# ----------------------------------------------------------------------
bad_vals = df[~df["equivalent_spelling"].isin(ALLOWED)]
if len(bad_vals):
    issues.append(
        f"Invalid equivalent_spelling values in {len(bad_vals)} rows: "
        f"{sorted(bad_vals['equivalent_spelling'].unique().tolist())}"
    )

# ----------------------------------------------------------------------
# 3. Empty decisions
# ----------------------------------------------------------------------
missing_decisions = df[df["equivalent_spelling"].str.strip() == ""]
if len(missing_decisions):
    issues.append(f"{len(missing_decisions)} rows have empty equivalent_spelling")

# ----------------------------------------------------------------------
# 4. Empty notes where a decision exists
# ----------------------------------------------------------------------
empty_notes = df[
    (df["equivalent_spelling"].isin(ALLOWED)) &
    (df["review_notes"].str.strip() == "")
]
if len(empty_notes):
    issues.append(
        f"{len(empty_notes)} rows have a valid decision but empty review_notes"
    )

# ----------------------------------------------------------------------
# 5. Duplicate (pair_id, sentence) rows
# ----------------------------------------------------------------------
dups = df[df.duplicated(subset=["pair_id", "sentence"], keep=False)]
if len(dups):
    issues.append(f"{len(dups)} duplicate (pair_id, sentence) rows")

# ----------------------------------------------------------------------
# 6. Pair-level consistency
#    Pairs with mixed decisions are allowed ONLY if notes indicate row-level
# ----------------------------------------------------------------------
pair_decisions = df.groupby("pair_id")["equivalent_spelling"].nunique()
mixed_pairs = pair_decisions[pair_decisions > 1].index.tolist()
if mixed_pairs:
    for pid in mixed_pairs:
        sub = df[df["pair_id"] == pid]
        has_row_level_note = sub["review_notes"].str.contains(
            "row-level", case=False, na=False
        ).any()
        if not has_row_level_note:
            issues.append(
                f"Pair {pid} has mixed decisions but no row-level explanation in notes"
            )

# ----------------------------------------------------------------------
# 7. Broken note heuristic: references to row numbers > file length
# ----------------------------------------------------------------------
for idx, r in df.iterrows():
    nums = re.findall(r"rows?\s+(\d+)", r["review_notes"], flags=re.IGNORECASE)
    if nums:
        bad = [int(x) for x in nums if int(x) > n_rows]
        if bad:
            issues.append(
                f"CSV row {idx + 2}: review_notes references row number(s) "
                f"{bad} greater than file length ({n_rows})"
            )

# ----------------------------------------------------------------------
# 8. Decision distributions
# ----------------------------------------------------------------------
row_dist = df["equivalent_spelling"].value_counts().to_dict()

# Accurate pair-level distribution:
# For pairs with a single decision, count that decision.
# For pairs with mixed decisions, count as "Mixed".
pair_level = {}
for pid, sub in df.groupby("pair_id"):
    uniq = set(sub["equivalent_spelling"].unique())
    if len(uniq) == 1:
        key = next(iter(uniq))
    else:
        key = "Mixed"
    pair_level[pid] = key

pair_dist = {}
for v in pair_level.values():
    pair_dist[v] = pair_dist.get(v, 0) + 1

# ----------------------------------------------------------------------
# 9. Sanity: expected 30 pairs, 180 rows for this dataset
# ----------------------------------------------------------------------
if n_pairs != 30:
    issues.append(f"Expected 30 unique pairs, found {n_pairs}")
if n_rows != 180:
    issues.append(f"Expected 180 rows, found {n_rows}")

# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
report = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "csv_path": str(CSV_PATH),
    "n_rows": n_rows,
    "n_pairs": n_pairs,
    "row_decision_distribution": row_dist,
    "pair_decision_distribution": pair_dist,
    "mixed_decision_pairs": mixed_pairs,
    "issues": issues,
    "passed": len(issues) == 0,
}

ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
out = REPORTS / f"EXP003_04_{ts}_manual_verification_validation.json"
out.write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
print(f"\nSaved: {out}")