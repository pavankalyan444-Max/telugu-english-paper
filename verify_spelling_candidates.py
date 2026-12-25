
import pandas as pd
import json
import random
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parent

TRAIN_FILE = PROJECT / "datasets" / "splits" / "train.csv"
REPORT_DIR = PROJECT / "experiments" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TOP_PAIRS = 30
CONTEXTS_PER_WORD = 3
RANDOM_SEED = 42

timestamp = datetime.now(timezone.utc)
stamp = timestamp.strftime("%Y%m%d_%H%M%S_UTC")

# Find latest candidate file
candidate_files = sorted(
    REPORT_DIR.glob("EXP003_02_*_spelling_candidates.csv"),
    key=lambda p: p.stat().st_mtime
)

if not candidate_files:
    raise FileNotFoundError("No EXP003_02 candidate CSV found.")

candidate_file = candidate_files[-1]

candidates = pd.read_csv(candidate_file)
train = pd.read_csv(TRAIN_FILE)

# Select pairs with highest combined frequency
candidates = candidates.sort_values(
    "combined_frequency",
    ascending=False
).head(TOP_PAIRS)

# Collect sentences for each word
contexts = {}

for _, row in train.iterrows():

    words = str(row["sentence"]).split()
    tags = str(row["tags"]).split()

    if len(words) != len(tags):
        continue

    for word, tag in zip(words, tags):

        token = word.lower().strip()

        if tag.lower() != "te":
            continue

        if token not in contexts:
            contexts[token] = []

        contexts[token].append({
            "sentence": row["sentence"],
            "label": row["label"]
        })

rng = random.Random(RANDOM_SEED)

records = []

for pair_id, (_, pair) in enumerate(
    candidates.iterrows(), start=1
):

    word1 = pair["word_1"]
    word2 = pair["word_2"]

    for word, other_word in [
        (word1, word2),
        (word2, word1)
    ]:

        examples = contexts.get(word, []).copy()
        rng.shuffle(examples)

        selected = examples[:CONTEXTS_PER_WORD]

        for example in selected:

            records.append({
                "pair_id": pair_id,
                "word_1": word1,
                "word_2": word2,
                "frequency_1": pair["frequency_1"],
                "frequency_2": pair["frequency_2"],
                "word_shown": word,
                "other_candidate": other_word,
                "sentence": example["sentence"],
                "sentiment_label": example["label"],
                "equivalent_spelling": "pending",
                "review_notes": ""
            })

output_file = (
    REPORT_DIR /
    f"EXP003_03_{stamp}_manual_verification.csv"
)

metadata_file = (
    REPORT_DIR /
    f"EXP003_03_{stamp}_metadata.json"
)

result = pd.DataFrame(records)
result.to_csv(output_file, index=False)

metadata = {
    "experiment": "EXP003_03",
    "timestamp_utc": timestamp.isoformat(),
    "candidate_input": str(candidate_file),
    "training_input": str(TRAIN_FILE),
    "pairs_selected": len(candidates),
    "contexts_per_word": CONTEXTS_PER_WORD,
    "context_rows": len(result),
    "random_seed": RANDOM_SEED,
    "purpose": "Manual verification of natural spelling candidates",
    "status": "Awaiting human review"
}

with open(metadata_file, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print("\nEXP003 — MANUAL VERIFICATION PREPARATION")
print("=" * 55)

print("Candidate pairs selected:", len(candidates))
print("Context examples collected:", len(result))

print("\nFILES SAVED")
print(output_file)
print(metadata_file)
