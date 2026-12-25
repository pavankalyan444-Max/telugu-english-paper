
from collections import Counter
from pathlib import Path

file_path = Path("datasets/codemix_sentiment_data.txt")

with open(file_path, encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

records = []

for i in range(0, len(lines) - 1, 2):
    label, sentence = lines[i].split(":", 1)
    tags = lines[i + 1].split()

    records.append((
        label.strip(),
        sentence.strip(),
        tuple(tags)
    ))

# Exact duplicate records
record_counts = Counter(records)
duplicates = {
    record: count
    for record, count in record_counts.items()
    if count > 1
}

# Duplicate sentences, regardless of sentiment or tags
sentence_counts = Counter(r[1] for r in records)
duplicate_sentences = {
    sentence: count
    for sentence, count in sentence_counts.items()
    if count > 1
}

print("Total records:", len(records))
print("Unique records:", len(record_counts))
print("Repeated exact records:", sum(c - 1 for c in record_counts.values()))
print("Unique sentences:", len(sentence_counts))
print("Repeated sentences:", sum(c - 1 for c in sentence_counts.values()))

print("\nFirst 10 repeated sentences:")
for sentence, count in list(duplicate_sentences.items())[:10]:
    print(count, "times:", sentence)
