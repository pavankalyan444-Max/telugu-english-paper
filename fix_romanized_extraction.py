# fix_romanized_extraction.py
# Place in project root. Run from PowerShell:
#   cd "C:\Users\gchat\OneDrive\Desktop\telugu-English research"
#   python fix_romanized_extraction.py
#
# The EXP003_01 CSV has columns: rank, telugu_token, frequency.
# There is no tag column - the file was already extracted from te-tagged
# tokens. The only remaining filter is Latin-script only (Romanized Telugu).

import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS = PROJECT_ROOT / "experiments" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# Find the token-frequency CSV anywhere under the project root
candidates = sorted(
    PROJECT_ROOT.rglob("*telugu_token_frequencies*.csv"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if not candidates:
    raise FileNotFoundError(
        f"No *telugu_token_frequencies*.csv found under {PROJECT_ROOT}"
    )
SRC = candidates[0]
print(f"[INFO] Reading: {SRC}")

df = pd.read_csv(SRC)
print(f"[INFO] Shape: {df.shape}")
print(f"[INFO] Columns: {df.columns.tolist()}")

# Infer token and frequency columns
tok_col = next(
    (c for c in df.columns
     if "token" in c.lower() or "word" in c.lower()), None
)
freq_col = next(
    (c for c in df.columns
     if "freq" in c.lower() or "count" in c.lower()), None
)

if not all([tok_col, freq_col]):
    raise ValueError(
        f"Could not infer columns. token={tok_col}, freq={freq_col}. "
        f"Columns present: {df.columns.tolist()}"
    )

print(f"[INFO] Using: token_col={tok_col}, freq_col={freq_col}")

# Latin-script filter: only tokens matching ^[a-z]+$ (case-insensitive)
latin_mask = df[tok_col].astype(str).str.match(r"^[a-z]+$")
latin = df[latin_mask].copy().reset_index(drop=True)

print(f"[INFO] Total tokens (te-tagged, all scripts): {len(df)}")
print(f"[INFO] Latin-script tokens: {len(latin)}")
print(f"[INFO] Telugu-script / other tokens excluded: {len(df) - len(latin)}")

print(f"[INFO] Total occurrences (all te-tagged): {int(df[freq_col].sum())}")
print(f"[INFO] Total occurrences (Latin-script only): {int(latin[freq_col].sum())}")

# Save
ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
out_csv = REPORTS / f"EXP003_05_{ts}_romanized_telugu_token_frequencies.csv"
latin.to_csv(out_csv, index=False)

meta = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "source": str(SRC),
    "regex": "^[a-z]+$",
    "token_column": tok_col,
    "frequency_column": freq_col,
    "te_tagged_unique_total": int(len(df)),
    "te_tagged_occurrences_total": int(df[freq_col].sum()),
    "romanized_unique": int(len(latin)),
    "romanized_occurrences": int(latin[freq_col].sum()),
    "excluded_non_latin_unique": int(len(df) - len(latin)),
    "output_csv": str(out_csv),
    "note": (
        "EXP003_01 CSV has no tag column - it was already extracted from "
        "te-tagged tokens. This script applies only the Latin-script filter "
        "(^[a-z]+$) to isolate Romanized Telugu. Heuristic, not a linguistic "
        "classifier."
    ),
}
out_json = REPORTS / f"EXP003_05_{ts}_romanized_extraction_metadata.json"
out_json.write_text(json.dumps(meta, indent=2))

print("\n" + json.dumps(meta, indent=2))
print(f"\nSaved CSV:  {out_csv}")
print(f"Saved JSON: {out_json}")