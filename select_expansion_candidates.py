# select_expansion_candidates.py
# Place in project root: C:\Users\gchat\OneDrive\Desktop\telugu-English research\
# Run from PowerShell:
#   cd "C:\Users\gchat\OneDrive\Desktop\telugu-English research"
#   python select_expansion_candidates.py
#
# Purpose:
#   Select 60 candidate pairs for a second manual-verification batch,
#   excluding known false-positive clusters and the 30 pairs already verified.
#   Stratified by similarity band, edit_distance == 1, combined_frequency >= 50.

import pandas as pd
import json
import random
from pathlib import Path
from datetime import datetime, timezone

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
RANDOM_SEED = 42
PAIRS_PER_BAND = 15          # 4 bands x 15 = 60 pairs
CONTEXTS_PER_WORD = 3        # 3 sentences per word -> 6 rows per pair
MIN_COMBINED_FREQ = 50
EDIT_DISTANCE_FILTER = 1
SIMILARITY_BANDS = [
    (0.75, 0.80),
    (0.80, 0.85),
    (0.85, 0.90),
    (0.90, 1.01),   # 1.01 to include similarity == 1.0
]

# Known false-positive words from the 30-pair verification (v3)
# Any pair involving one of these words is excluded from the expansion sample.
KNOWN_FALSE_POSITIVE_WORDS = {
    "anna", "anta", "anni", "unna", "aina", "ayna", "kanna", "annav", "nanna",
    "kuda", "kada", "kula",
    "pani", "kani", "nani", "gani", "dani", "padi", "rani", "poni",
    "ante", "unte", "anthe", "kante",
    "chala", "chalu",
}

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS = PROJECT_ROOT / "experiments" / "reports"
TRAIN_CSV = PROJECT_ROOT / "datasets" / "splits" / "train.csv"

# Find candidate CSV
cand_candidates = sorted(REPORTS.glob("EXP003_02_*_spelling_candidates.csv"))
if not cand_candidates:
    raise FileNotFoundError(f"No EXP003_02 candidate CSV in {REPORTS}")
CAND_CSV = cand_candidates[-1]
print(f"[INFO] Candidates: {CAND_CSV}")

# Find v3 verification CSV (to exclude already-verified pairs)
v3_candidates = sorted(REPORTS.glob("EXP003_03_*_manual_verification_completed-v3.csv"))
if not v3_candidates:
    v3_candidates = sorted(REPORTS.glob("EXP003_03_*_manual_verification_completed*.csv"))
if not v3_candidates:
    raise FileNotFoundError(f"No v3 verification CSV in {REPORTS}")
V3_CSV = v3_candidates[-1]
print(f"[INFO] Already verified (v3): {V3_CSV}")

# ----------------------------------------------------------------------
# Load candidates and v3 verified pairs
# ----------------------------------------------------------------------
cand = pd.read_csv(CAND_CSV)
print(f"[INFO] Candidate rows: {len(cand)}")
print(f"[INFO] Candidate columns: {cand.columns.tolist()}")

v3 = pd.read_csv(V3_CSV, dtype=str).fillna("")
verified_pairs = set(
    tuple(sorted([str(r["word_1"]).strip().lower(),
                  str(r["word_2"]).strip().lower()]))
    for _, r in v3.iterrows()
)
print(f"[INFO] Already-verified unique pairs: {len(verified_pairs)}")

# ----------------------------------------------------------------------
# Normalize pair keys for comparison
# ----------------------------------------------------------------------
def pair_key(a, b):
    return tuple(sorted([str(a).strip().lower(), str(b).strip().lower()]))

cand["_pair_key"] = cand.apply(
    lambda r: pair_key(r["word_1"], r["word_2"]), axis=1
)

# ----------------------------------------------------------------------
# Filter
# ----------------------------------------------------------------------
before = len(cand)

# 1. Exclude pairs involving known false-positive words
mask_fp = ~(
    cand["word_1"].str.lower().isin(KNOWN_FALSE_POSITIVE_WORDS) |
    cand["word_2"].str.lower().isin(KNOWN_FALSE_POSITIVE_WORDS)
)
cand = cand[mask_fp].copy()
print(f"[INFO] After excluding known false-positive words: {len(cand)} (removed {before - len(cand)})")

# 2. Exclude pairs already verified in v3
mask_dup = ~cand["_pair_key"].isin(verified_pairs)
cand = cand[mask_dup].copy()
print(f"[INFO] After excluding already-verified pairs: {len(cand)}")

# 3. Edit distance == 1
cand = cand[cand["edit_distance"] == EDIT_DISTANCE_FILTER].copy()
print(f"[INFO] After edit_distance == {EDIT_DISTANCE_FILTER}: {len(cand)}")

# 4. Combined frequency >= 50
cand = cand[cand["combined_frequency"] >= MIN_COMBINED_FREQ].copy()
print(f"[INFO] After combined_frequency >= {MIN_COMBINED_FREQ}: {len(cand)}")

if len(cand) == 0:
    raise RuntimeError("No candidates left after filtering. Relax thresholds.")

# ----------------------------------------------------------------------
# Stratify by similarity band
# ----------------------------------------------------------------------
def assign_band(sim):
    for lo, hi in SIMILARITY_BANDS:
        if lo <= sim < hi:
            return f"{lo:.2f}-{min(hi, 1.0):.2f}"
    return "other"

cand["_sim_band"] = cand["similarity"].apply(assign_band)
print("[INFO] Candidates per similarity band:")
print(cand["_sim_band"].value_counts().to_string())

# ----------------------------------------------------------------------
# Sample PAIRS_PER_BAND from each band
# ----------------------------------------------------------------------
random.seed(RANDOM_SEED)
selected = []

for band, (lo, hi) in zip(
    [f"{l:.2f}-{min(h, 1.0):.2f}" for l, h in SIMILARITY_BANDS],
    SIMILARITY_BANDS,
):
    sub = cand[cand["_sim_band"] == band]
    if len(sub) == 0:
        print(f"[WARN] Band {band}: 0 candidates, skipping")
        continue
    take = min(PAIRS_PER_BAND, len(sub))
    sampled = sub.sample(n=take, random_state=RANDOM_SEED)
    selected.append(sampled)
    print(f"[INFO] Band {band}: sampled {take} of {len(sub)}")

selected_df = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()

if len(selected_df) == 0:
    raise RuntimeError("No pairs selected. Check filters.")

print(f"\n[INFO] Total selected pairs: {len(selected_df)}")

# ----------------------------------------------------------------------
# Pull example sentences for each word from train.csv
# ----------------------------------------------------------------------
train = pd.read_csv(TRAIN_CSV)
print(f"[INFO] Train rows: {len(train)}, columns: {train.columns.tolist()}")

# Find the sentence column
sent_col = next(
    (c for c in train.columns
     if "sentence" in c.lower() or "text" in c.lower()), None
)
label_col = next(
    (c for c in train.columns
     if "label" in c.lower() or "sentiment" in c.lower()), None
)
if not all([sent_col, label_col]):
    raise ValueError(
        f"Could not infer sentence/label columns. "
        f"Columns: {train.columns.tolist()}"
    )
print(f"[INFO] Using: sentence_col={sent_col}, label_col={label_col}")

# Build token -> list of (sentence, label) index for fast lookup
# Simple approach: lowercase, split on whitespace, match exact token
# (same operational definition as the token extractor)

# Precompute token-to-sentence index for all target words
target_words = set()
for _, r in selected_df.iterrows():
    target_words.add(str(r["word_1"]).strip().lower())
    target_words.add(str(r["word_2"]).strip().lower())
print(f"[INFO] Unique target words: {len(target_words)}")

token_to_examples = {w: [] for w in target_words}
for idx, row in train.iterrows():
    sent = str(row[sent_col])
    label = str(row[label_col])
    toks = sent.lower().split()
    for t in toks:
        if t in token_to_examples and len(token_to_examples[t]) < CONTEXTS_PER_WORD:
            token_to_examples[t].append((sent, label))

# ----------------------------------------------------------------------
# Build output rows: 6 rows per pair (3 for word_1, 3 for word_2)
# ----------------------------------------------------------------------
out_rows = []
pair_id_counter = 1

for _, r in selected_df.iterrows():
    w1 = str(r["word_1"]).strip()
    w2 = str(r["word_2"]).strip()
    w1_l = w1.lower()
    w2_l = w2.lower()

    ex1 = token_to_examples.get(w1_l, [])
    ex2 = token_to_examples.get(w2_l, [])

    # If fewer than 3 contexts, pad with what we have
    # (do not fabricate contexts)
    for (sent, label) in ex1:
        out_rows.append({
            "pair_id": pair_id_counter,
            "word_1": w1,
            "word_2": w2,
            "frequency_1": int(r["frequency_1"]),
            "frequency_2": int(r["frequency_2"]),
            "word_shown": w1,
            "other_candidate": w2,
            "sentence": sent,
            "sentiment_label": label,
            "equivalent_spelling": "",
            "review_notes": "",
        })
    for (sent, label) in ex2:
        out_rows.append({
            "pair_id": pair_id_counter,
            "word_1": w1,
            "word_2": w2,
            "frequency_1": int(r["frequency_1"]),
            "frequency_2": int(r["frequency_2"]),
            "word_shown": w2,
            "other_candidate": w1,
            "sentence": sent,
            "sentiment_label": label,
            "equivalent_spelling": "",
            "review_notes": "",
        })
    pair_id_counter += 1

out_df = pd.DataFrame(out_rows)
print(f"\n[INFO] Output rows: {len(out_df)}")
print(f"[INFO] Output pairs: {out_df['pair_id'].nunique()}")

# Warn about pairs with fewer than 6 rows (missing contexts)
pair_row_counts = out_df.groupby("pair_id").size()
short_pairs = pair_row_counts[pair_row_counts < 6]
if len(short_pairs):
    print(f"[WARN] {len(short_pairs)} pairs have fewer than 6 context rows:")
    for pid, cnt in short_pairs.items():
        p = out_df[out_df["pair_id"] == pid].iloc[0]
        print(f"       pair_id={pid}: {p['word_1']}/{p['word_2']} -> {cnt} rows")

# ----------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------
ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
out_csv = REPORTS / f"EXP003_06_{ts}_verification_batch2.csv"
out_df.to_csv(out_csv, index=False)

meta = {
    "experiment": "EXP003_06",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "candidate_input": str(CAND_CSV),
    "verified_v3_input": str(V3_CSV),
    "train_input": str(TRAIN_CSV),
    "random_seed": RANDOM_SEED,
    "pairs_per_band": PAIRS_PER_BAND,
    "contexts_per_word": CONTEXTS_PER_WORD,
    "min_combined_freq": MIN_COMBINED_FREQ,
    "edit_distance_filter": EDIT_DISTANCE_FILTER,
    "similarity_bands": SIMILARITY_BANDS,
    "known_false_positive_words": sorted(KNOWN_FALSE_POSITIVE_WORDS),
    "candidate_rows_after_filter": int(len(cand)),
    "pairs_selected": int(len(selected_df)),
    "output_rows": int(len(out_df)),
    "output_csv": str(out_csv),
    "status": "Awaiting human verification (batch 2)",
}
out_json = REPORTS / f"EXP003_06_{ts}_metadata.json"
out_json.write_text(json.dumps(meta, indent=2))

print("\n" + json.dumps(meta, indent=2))
print(f"\nSaved CSV:  {out_csv}")
print(f"Saved JSON: {out_json}")