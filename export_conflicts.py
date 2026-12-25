
from pathlib import Path
from collections import defaultdict
import pandas as pd

file_path = Path("datasets/codemix_sentiment_data.txt")

with open(file_path, encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

sentence_data = defaultdict(list)

for i in range(0, len(lines) - 1, 2):
    label, sentence = lines[i].split(":", 1)

    sentence_data[sentence.strip()].append({
        "label": label.strip(),
        "tags": " ".join(lines[i + 1].split())
    })

rows = []

for sentence, entries in sentence_data.items():
    labels = sorted(set(e["label"] for e in entries))

    if len(labels) > 1:
        rows.append({
            "sentence": sentence,
            "labels_found": ", ".join(labels),
            "number_of_occurrences": len(entries),
            "annotations": " | ".join(
                e["label"] for e in entries
            ),
            "reviewed_label": "",
            "review_notes": ""
        })

df = pd.DataFrame(rows)

output = Path("conflict_review.csv")
df.to_csv(output, index=False, encoding="utf-8-sig")

print("Conflicting sentences exported:", len(df))
print("Saved to:", output.resolve())
