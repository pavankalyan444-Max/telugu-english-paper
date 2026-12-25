
import pandas as pd
import os
import json
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "datasets", "splits", "train.csv")

OUTPUT_DIR = os.path.join(BASE_DIR, "experiments", "reports")
os.makedirs(OUTPUT_DIR, exist_ok=True)

run_id = datetime.now(timezone.utc).strftime(
    "EXP003_00_%Y%m%d_%H%M%S_UTC"
)

df = pd.read_csv(TRAIN_PATH)

print("=" * 55)
print("EXP003 — DATASET INSPECTION")
print("=" * 55)

print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\nFirst 5 records:")
print(df.head().to_string())

print("\nColumn data types:")
print(df.dtypes.to_string())

if "tags" in df.columns:
    print("\nFirst 10 tag values:")
    for value in df["tags"].head(10):
        print(repr(value))

report = {
    "run_id": run_id,
    "dataset": "train.csv",
    "rows": int(len(df)),
    "columns": df.columns.tolist(),
    "data_types": {
        col: str(dtype)
        for col, dtype in df.dtypes.items()
    },
    "sample_tags": (
        [str(x) for x in df["tags"].head(10)]
        if "tags" in df.columns else None
    )
}

output_path = os.path.join(
    OUTPUT_DIR,
    f"{run_id}_dataset_inspection.json"
)

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4, ensure_ascii=False)

print("\nInspection log saved:")
print(output_path)
