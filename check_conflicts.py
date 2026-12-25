
from pathlib import Path
from collections import defaultdict, Counter

file_path = Path("datasets/codemix_sentiment_data.txt")

with open(file_path, encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

sentence_data = defaultdict(list)

for i in range(0, len(lines) - 1, 2):
    label, sentence = lines[i].split(":", 1)
    tags = tuple(lines[i + 1].split())

    sentence = sentence.strip()
    label = label.strip()

    sentence_data[sentence].append({
        "label": label,
        "tags": tags
    })

conflicting_labels = {}
different_tags = {}

for sentence, entries in sentence_data.items():
    labels = set(e["label"] for e in entries)
    tag_sequences = set(e["tags"] for e in entries)

    if len(labels) > 1:
        conflicting_labels[sentence] = entries

    if len(tag_sequences) > 1:
        different_tags[sentence] = entries

print("Sentences with conflicting sentiment labels:",
      len(conflicting_labels))

print("Sentences with different language annotations:",
      len(different_tags))

print("\nExamples of conflicting labels:")

for sentence, entries in list(conflicting_labels.items())[:10]:
    print("\nSentence:", sentence)
    for entry in entries:
        print("Label:", entry["label"])

print("\nExamples with different language annotations:")

for sentence, entries in list(different_tags.items())[:5]:
    print("\nSentence:", sentence)
    for entry in entries:
        print("Tags:", entry["tags"])
