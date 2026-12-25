
import pandas as pd
import os
import json
from collections import Counter
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_PATH = os.path.join(
    BASE_DIR, "datasets", "splits", "train.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR, "experiments", "reports"
)

DATA_DIR = os.path.join(
    BASE_DIR, "experiments", "predictions"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

run_id = datetime.now(timezone.utc).strftime(
    "EXP003_01_%Y%m%d_%H%M%S_UTC"
)

df = pd.read_csv(TRAIN_PATH)

token_counts = Counter()
alignment_errors = []

for index, row in df.iterrows():

    words = str(row["sentence"]).split()
    tags = str(row["tags"]).split()

    if len(words) != len(tags):
        alignment_errors.append({
            "row": int(index),
            "word_count": len(words),
            "tag_count": len(tags),
            "sentence": row["sentence"]
        })
        continue

    for word, tag in zip(words, tags):

        if tag.lower() == "te":
            token = word.strip().lower()

            if token:
                token_counts[token] += 1


# Create frequency table
frequency_df = pd.DataFrame(
    token_counts.most_common(),
    columns=["telugu_token", "frequency"]
)

frequency_df.insert(
    0, "rank", range(1, len(frequency_df) + 1)
)

# Save all Telugu token frequencies
frequency_path = os.path.join(
    DATA_DIR,
    f"{run_id}_telugu_token_frequencies.csv"
)

frequency_df.to_csv(
    frequency_path,
    index=False,
    encoding="utf-8-sig"
)

# Top 100 tokens
top_100 = frequency_df.head(100)

top_path = os.path.join(
    REPORT_DIR,
    f"{run_id}_top_100_telugu_tokens.csv"
)

top_100.to_csv(
    top_path,
    index=False,
    encoding="utf-8-sig"
)

# Save metadata
metadata = {
    "run_id": run_id,
    "dataset": "train.csv",
    "total_sentences": int(len(df)),
    "total_telugu_token_occurrences": int(sum(token_counts.values())),
    "unique_telugu_tokens": int(len(token_counts)),
    "alignment_errors": len(alignment_errors),
    "top_20_tokens": frequency_df.head(20).to_dict(
        orient="records"
    )
}

metadata_path = os.path.join(
    REPORT_DIR,
    f"{run_id}_metadata.json"
)

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4, ensure_ascii=False)

if alignment_errors:
    error_path = os.path.join(
        REPORT_DIR,
        f"{run_id}_alignment_errors.csv"
    )

    pd.DataFrame(alignment_errors).to_csv(
        error_path,
        index=False,
        encoding="utf-8-sig"
    )

print("=" * 55)
print("EXP003 — TELUGU TOKEN EXTRACTION")
print("=" * 55)

print("Total sentences:", len(df))
print("Telugu token occurrences:", sum(token_counts.values()))
print("Unique Telugu tokens:", len(token_counts))
print("Alignment errors:", len(alignment_errors))

print("\nTOP 30 TELUGU TOKENS")
print(frequency_df.head(30).to_string(index=False))

print("\nFILES SAVED")
print(frequency_path)
print(top_path)
print(metadata_path)

