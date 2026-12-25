# validate_batch2.py
# Validates EXP003_06 batch-2 DEDUP verification CSV.
# Run: python validate_batch2.py

import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS = PROJECT_ROOT / "experiments" / "reports"

CSV_PATH = REPORTS / "EXP003_06_20261221_183337_UTC_verification_batch2_completed-v2-dedup.csv"
if not CSV_PATH.exists():
    raise FileNotFoundError(f"Not found: {CSV_PATH}")
print(f"[INFO] Reading: {CSV_PATH}")

df = pd.read_csv(CSV_PATH, dtype=str).fillna("")
n_rows = len(df)
n_pairs = df["pair_id"].nunique()

ALLOWED = {"Yes", "No", "Uncertain"}
REQUIRED = ["pair_id", "word_1", "word_2", "sentence",
            "sentiment_label", "equivalent_spelling", "review_notes"]

issues = []
for c in REQUIRED:
    if c not in df.columns:
        issues.append(f"Missing column: {c}")

bad = df[~df["equivalent_spelling"].isin(ALLOWED)]
if len(bad):
    issues.append(f"Invalid values in {len(bad)} rows: "
                  f"{sorted(bad['equivalent_spelling'].unique().tolist())}")

missing = df[df["equivalent_spelling"].str.strip() == ""]
if len(missing):
    issues.append(f"{len(missing)} rows have empty equivalent_spelling")

empty_notes = df[(df["equivalent_spelling"].isin(ALLOWED)) &
                 (df["review_notes"].str.strip() == "")]
if len(empty_notes):
    issues.append(f"{len(empty_notes)} rows have decision but empty review_notes")

dups = df[df.duplicated(subset=["pair_id", "sentence"], keep=False)]
if len(dups):
    issues.append(f"{len(dups)} duplicate (pair_id, sentence) rows")

pair_n = df.groupby("pair_id")["equivalent_spelling"].nunique()
mixed = pair_n[pair_n > 1].index.tolist()
for pid in mixed:
    sub = df[df["pair_id"] == pid]
    if not sub["review_notes"].str.contains("row-level", case=False, na=False).any():
        issues.append(f"Pair {pid} has mixed decisions with no row-level explanation")

row_dist = df["equivalent_spelling"].value_counts().to_dict()
pair_dist = {}
for pid, sub in df.groupby("pair_id"):
    u = set(sub["equivalent_spelling"].unique())
    key = next(iter(u)) if len(u) == 1 else "Mixed"
    pair_dist[key] = pair_dist.get(key, 0) + 1

report = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "csv_path": str(CSV_PATH),
    "n_rows": n_rows,
    "n_pairs": n_pairs,
    "row_decision_distribution": row_dist,
    "pair_decision_distribution": pair_dist,
    "mixed_decision_pairs": mixed,
    "issues": issues,
    "passed": len(issues) == 0,
}
ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
out = REPORTS / f"EXP003_07_{ts}_batch2_validation.json"
out.write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
print(f"\nSaved: {out}")