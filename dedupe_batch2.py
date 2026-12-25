# dedupe_batch2.py
import pandas as pd
from pathlib import Path

REPORTS = Path(__file__).resolve().parent / "experiments" / "reports"
SRC = REPORTS / "EXP003_06_20261221_183337_UTC_verification_batch2_completed-v2.csv"

df = pd.read_csv(SRC, dtype=str).fillna("")
before = len(df)

# Identify duplicates
dups = df[df.duplicated(subset=["pair_id", "sentence"], keep=False)]
print(f"[INFO] Duplicate rows (all occurrences): {len(dups)}")
print(dups[["pair_id", "word_1", "word_2", "sentence"]].to_string(index=False))

# Remove duplicates, keep first
df_dedup = df.drop_duplicates(subset=["pair_id", "sentence"], keep="first").reset_index(drop=True)
after = len(df_dedup)
print(f"\n[INFO] Before: {before} rows, After: {after} rows, Removed: {before - after}")

OUT = REPORTS / "EXP003_06_20261221_183337_UTC_verification_batch2_completed-v2-dedup.csv"
df_dedup.to_csv(OUT, index=False)
print(f"[INFO] Saved: {OUT}")