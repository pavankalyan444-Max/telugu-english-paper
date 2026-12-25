
from pathlib import Path

file_path = Path("datasets/codemix_sentiment_data.txt")

print("File exists:", file_path.exists())

if file_path.exists():
    print("File size:", file_path.stat().st_size, "bytes")

    with open(file_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    print("Total lines:", len(lines))

    print("\nFirst 20 lines:\n")

    for line in lines[:20]:
        print(repr(line))
