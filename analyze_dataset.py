
from pathlib import Path
from collections import Counter

file_path = Path("datasets/codemix_sentiment_data.txt")

with open(file_path, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

print("Non-empty lines:", len(lines))

# Each example should have two lines:
# 1. Sentiment label + sentence
# 2. Word-level language tags

if len(lines) % 2 != 0:
    print("WARNING: Odd number of non-empty lines.")

records = []
invalid_records = []

for i in range(0, len(lines) - 1, 2):
    text_line = lines[i]
    tag_line = lines[i + 1]

    if ":" not in text_line:
        invalid_records.append((i, text_line))
        continue

    label, sentence = text_line.split(":", 1)
    label = label.strip()
    sentence = sentence.strip()
    tags = tag_line.split()

    if label not in {"POS", "NEG", "NTL"}:
        invalid_records.append((i, text_line))
        continue

    records.append({
        "label": label,
        "sentence": sentence,
        "tags": tags
    })

print("\nValid records:", len(records))
print("Invalid records:", len(invalid_records))

# Sentiment distribution
sentiment_counts = Counter(r["label"] for r in records)

print("\nSentiment distribution:")
for label, count in sentiment_counts.items():
    print(label, ":", count)

# Check word-tag alignment
alignment_errors = []

for index, record in enumerate(records):
    word_count = len(record["sentence"].split())
    tag_count = len(record["tags"])

    if word_count != tag_count:
        alignment_errors.append(index)

print("\nWord-tag alignment errors:", len(alignment_errors))

# Display examples
print("\nFirst 5 parsed records:")

for record in records[:5]:
    print("\nLabel:", record["label"])
    print("Sentence:", record["sentence"])
    print("Tags:", record["tags"])
