
from pathlib import Path
from collections import defaultdict
import pandas as pd

input_file = Path("datasets/codemix_sentiment_data.txt")
output_file = Path("datasets/clean_dataset.csv")

with open(input_file, encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

grouped = defaultdict(list)

for i in range(0, len(lines) - 1, 2):
    label, sentence = lines[i].split(":", 1)

    label = label.strip()
    sentence = sentence.strip()
    tags = " ".join(lines[i + 1].split())

    grouped[sentence].append({
        "label": label,
        "sentence": sentence,
        "tags": tags
    })

clean_records = []
conflict_count = 0

for sentence, entries in grouped.items():

    labels = {entry["label"] for entry in entries}

    # Exclude sentences with conflicting sentiment labels
    if len(labels) > 1:
        conflict_count += 1
        continue

    # Keep one copy of each identical record
    unique_entries = {
        (entry["label"], entry["sentence"], entry["tags"])
        for entry in entries
    }

    for label, text, tags in unique_entries:
        clean_records.append({
            "label": label,
            "sentence": text,
            "tags": tags
        })

df = pd.DataFrame(clean_records)

df.to_csv(output_file, index=False, encoding="utf-8-sig")

print("Original records:", len(lines) // 2)
print("Conflicting sentences excluded:", conflict_count)
print("Clean records:", len(df))
print("\nSentiment distribution:")
print(df["label"].value_counts())
print("\nSaved:", output_file.resolve())
