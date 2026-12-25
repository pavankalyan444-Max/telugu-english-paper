
from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd

ROOT = Path(__file__).resolve().parent

PRED_DIR = ROOT / "experiments/predictions"
LOG_DIR = ROOT / "experiments/logs"
REPORT_DIR = ROOT / "experiments/reports"

LOG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Find the latest saved prediction file
files = sorted(
    PRED_DIR.glob("*_all_predictions.csv"),
    key=lambda p: p.stat().st_mtime
)

if not files:
    raise FileNotFoundError(
        "No saved prediction files found."
    )

source_file = files[-1]
df = pd.read_csv(source_file)

errors = df[df["correct"] == False].copy()

# Sample high-confidence errors
high_confidence = errors.nlargest(
    min(30, len(errors)), "confidence"
).copy()

# Random sample of errors
random_errors = errors.drop(
    high_confidence.index
).sample(
    n=min(30, len(errors) - len(high_confidence)),
    random_state=42
).copy()

# Add blank human-review fields
review_columns = [
    "error_category",
    "review_notes",
    "reviewer"
]

for column in review_columns:
    high_confidence[column] = ""

for column in review_columns:
    random_errors[column] = ""

timestamp = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_UTC"
)

run_id = f"EXP002_ERROR_AUDIT_{timestamp}"

high_file = REPORT_DIR / f"{run_id}_high_confidence.csv"
random_file = REPORT_DIR / f"{run_id}_random_errors.csv"

high_confidence.to_csv(
    high_file, index=False, encoding="utf-8-sig"
)

random_errors.to_csv(
    random_file, index=False, encoding="utf-8-sig"
)

# Save audit metadata
metadata = {
    "run_id": run_id,
    "timestamp_utc": timestamp,
    "source_prediction_file": source_file.name,
    "total_validation_errors": len(errors),
    "high_confidence_sample": len(high_confidence),
    "random_error_sample": len(random_errors),
    "random_state": 42,
    "test_set_used": False
}

with open(
    LOG_DIR / f"{run_id}_metadata.json", "w"
) as f:
    json.dump(metadata, f, indent=4)

# Save readable report
summary = f"""
# Error Audit

- Run ID: {run_id}
- Source: {source_file.name}
- Total validation errors: {len(errors)}
- High-confidence sample: {len(high_confidence)}
- Random sample: {len(random_errors)}

## Review categories

Use these categories when inspecting each sentence:

1. Transliteration / spelling variation
2. Code-mixing
3. Sarcasm or irony
4. Context-dependent sentiment
5. Ambiguous sentiment
6. Negation
7. Other / unclear

No category has been automatically assigned.
Human review is required.

The held-out test set was not used.
"""

with open(
    REPORT_DIR / f"{run_id}_summary.md",
    "w",
    encoding="utf-8"
) as f:
    f.write(summary)

print("ERROR AUDIT CREATED")
print("====================")
print("Run ID:", run_id)
print("Total errors:", len(errors))
print("High-confidence examples:", len(high_confidence))
print("Random examples:", len(random_errors))
print("\nFiles saved:")
print(high_file)
print(random_file)
